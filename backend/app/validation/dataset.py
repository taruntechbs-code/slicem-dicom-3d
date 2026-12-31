"""Discovery and temporary case initialization for paired NIfTI benchmarks."""

from dataclasses import dataclass
from datetime import datetime
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
import SimpleITK as sitk

from app.core.geometry import SUPPORTED_DICOM_STORAGE, canonical_dicom_modality
from app.core.label_alignment import align_nifti_labels, read_nifti_grid, validate_reference_grid
from app.core.segmentation_policy import SegmentationResultError
from app.models.schemas import CaseReport, GeometryReport, IntensityUnit, MotionReport, ScanReport, SegmentationReport
from app.validation.metrics import validate_class_map

IMAGE_NAMES = ("image", "volume", "img")
TRUTH_NAMES = ("gt", "label", "labels", "seg")
NIFTI_EXTENSIONS = (".nii.gz", ".nii")


class DatasetIssue(ValueError):
    """An unsupported or incomplete dataset entry, safe to include in a summary."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DatasetOptions:
    """Operator-supplied acquisition and annotation declarations for the dataset.

    HU is an assertion that the stored CT intensities already represent
    calibrated HU. Resampling asserts that paired affines share one patient
    coordinate frame; NIfTI cannot prove a shared acquisition identity by itself.
    """

    modality: str = "UNKNOWN"
    intensity_unit: IntensityUnit = "generic"
    label_map: dict[int, str] | None = None
    allow_gt_resampling: bool = False

    def __post_init__(self):
        modality = canonical_dicom_modality(self.modality)
        if modality != "UNKNOWN" and modality not in SUPPORTED_DICOM_STORAGE:
            raise ValueError("Unsupported dataset modality declaration.")
        if self.intensity_unit not in ("generic", "HU") or (self.intensity_unit == "HU" and modality != "CT"):
            raise ValueError("HU requires an explicit CT modality and verified stored calibration.")
        if self.label_map is not None:
            validate_class_map(self.label_map)
        object.__setattr__(self, "modality", modality)


@dataclass(frozen=True)
class DatasetCase:
    case_id: str
    image: Path | None = None
    truth: Path | None = None
    issue: DatasetIssue | None = None


def _candidate_name(name: str) -> tuple[str, str | None]:
    lower = name.lower()
    for extension in NIFTI_EXTENSIONS:
        if lower.endswith(extension):
            return name[:-len(extension)], extension
    return name, None


def _roles(stem: str) -> str | None:
    if stem in IMAGE_NAMES:
        return "image"
    if stem in TRUTH_NAMES:
        return "truth"
    return None


def discover_dataset(dataset_dir: Path) -> tuple[list[DatasetCase], DatasetIssue | None]:
    """Return one deterministically ordered entry per discovered pairing identifier."""
    if not dataset_dir.is_dir():
        return [], DatasetIssue("dataset_missing", "The dataset directory is missing or is not a directory.")
    folders: dict[str, list[Path]] = {}
    flat: dict[str, dict[str, list[Path]]] = {}
    try:
        for entry in sorted(dataset_dir.iterdir(), key=lambda path: (path.name.casefold(), path.name)):
            if entry.name.startswith("."):
                continue
            stem, extension = _candidate_name(entry.name)
            prefix, separator, suffix = stem.rpartition("_")
            role = _roles(suffix.lower())
            if extension and prefix and separator and role is not None:
                flat.setdefault(prefix.casefold(), {"image": [], "truth": []})[role].append(entry)
            elif not extension and (entry.is_dir() or entry.is_symlink()):
                folders.setdefault(entry.name.casefold(), []).append(entry)
    except OSError:
        return [], DatasetIssue("dataset_unreadable", "The dataset directory could not be read.")

    cases = []
    for index, key in enumerate(sorted(folders.keys() | flat.keys()), 1):
        # Pairing keys can contain private filenames; only the ordinal is public.
        case_id = f"DATASET-{index:04d}"
        folder_candidates = folders.get(key, [])
        candidates = flat.get(key)
        try:
            if len(folder_candidates) > 1 or (folder_candidates and candidates is not None):
                raise DatasetIssue("duplicate_case_identifier", "Multiple layouts or folders share one case identifier.")
            if folder_candidates:
                folder = folder_candidates[0]
                if folder.is_symlink():
                    raise DatasetIssue("unsupported_source", "Linked case folders are unsupported.")
                candidates = {"image": [], "truth": []}
                for entry in folder.iterdir():
                    stem, extension = _candidate_name(entry.name)
                    role = _roles(stem.lower())
                    if extension and role is not None:
                        candidates[role].append(entry)
            images, truths = candidates["image"], candidates["truth"]
            if not images and not truths:
                raise DatasetIssue("missing_pair", "The case lacks both an image and ground truth.")
            if not images:
                raise DatasetIssue("missing_image", "The case lacks an image.")
            if not truths:
                raise DatasetIssue("missing_ground_truth", "The case lacks ground truth.")
            if len(images) != 1:
                raise DatasetIssue("ambiguous_image", "Multiple image candidates were discovered.")
            if len(truths) != 1:
                raise DatasetIssue("ambiguous_ground_truth", "Multiple ground-truth candidates were discovered.")
            image, truth = images[0], truths[0]
            if any(path.is_symlink() or not path.is_file() for path in (image, truth)):
                raise DatasetIssue("unsupported_source", "The pair must contain regular, unlinked NIfTI files.")
            cases.append(DatasetCase(case_id, image, truth))
        except DatasetIssue as exc:
            cases.append(DatasetCase(case_id, issue=exc))
        except OSError:
            cases.append(DatasetCase(case_id, issue=DatasetIssue("case_unreadable", "The case could not be read.")))

    issue = None if cases else DatasetIssue("dataset_empty", "No supported case candidates were discovered.")
    return cases, issue


def initialize_case(
    case: DatasetCase, case_dir: Path, options: DatasetOptions, created_at: datetime
) -> tuple[sitk.Image, bool, list[float]]:
    """Validate source and truth, then create a temporary Phase 2C case."""
    try:
        source, _ = read_nifti_grid(case.image)
        intensities = np.asanyarray(source.dataobj)
        if intensities.dtype.kind not in "iuf" or not np.isfinite(intensities).all():
            raise DatasetIssue("invalid_image", "The image must contain real, finite intensities.")
        reference = sitk.ReadImage(str(case.image))
        reference_grid = validate_reference_grid(case.image, reference)
    except SegmentationResultError as exc:
        raise DatasetIssue("invalid_image", f"Invalid input image. {exc}") from exc
    except DatasetIssue:
        raise
    except (OSError, RuntimeError, ValueError):
        raise DatasetIssue("invalid_image", "The input NIfTI image could not be decoded.") from None

    try:
        truth, resampled = align_nifti_labels(
            case.truth, reference, reference_grid,
            class_map=options.label_map, allow_resampling=options.allow_gt_resampling, require_common_space=True,
        )
    except SegmentationResultError as exc:
        raise DatasetIssue("invalid_ground_truth", f"Invalid ground truth. {exc}") from exc

    # Preserve the original header and pixels, including NIfTI affine codes.
    destination = case_dir / "volume_corrected.nii.gz"
    if case.image.name.lower().endswith(".gz"):
        shutil.copyfile(case.image, destination)
    else:
        with case.image.open("rb") as original, gzip.open(destination, "wb") as compressed:
            shutil.copyfileobj(original, compressed)

    x, y, z = reference.GetSize()
    sx, sy, sz = reference.GetSpacing()
    report = CaseReport(
        case_id=case.case_id, created_at=created_at.isoformat(), status="pending",
        scan=ScanReport(
            modality=options.modality, intensity_unit=options.intensity_unit,
            slice_count=z, rows=y, cols=x, pixel_spacing_mm=[sy, sx],
        ),
        geometry=GeometryReport(status="PASS", slices_reordered=False),
        motion=MotionReport(status="PENDING", applied=False, flagged=False),
        segmentation=SegmentationReport(status="PENDING"),
    )
    (case_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    metadata = {
        "source": "benchmark_nifti",
        "modality": options.modality,
        "intensity_unit": options.intensity_unit,
        "shape": [z, y, x],
        "spacing_mm_xyz": [sx, sy, sz],
        "origin_lps_mm": list(reference.GetOrigin()),
        "direction_lps": list(reference.GetDirection()),
    }
    (case_dir / "geometry_meta.json").write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
    return truth, resampled, [sx, sy, sz]
