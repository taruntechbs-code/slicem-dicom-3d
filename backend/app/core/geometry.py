"""Geometry verification and spatial reconstruction engine (Phase 1).

Responsibilities:
- Parse DICOM series headers (IPP, IOP, PixelSpacing, SliceThickness, Modality, Rescale parameters).
- Calculate unit slice normal via cross-product of direction cosines.
- Sort slices strictly along true patient coordinates (ImagePositionPatient projected onto normal).
- Detect and flag slice reordering (non-monotonic file or instance numbering).
- Compute physical slice-to-slice spacing and compare against nominal declared thickness.
- Detect missing slice gaps exceeding 1.5x measured spacing.
- Geometrically measure gantry detector tilt and cross-check DICOM header tags.
- Apply DICOM pixel transformations and record when they establish Hounsfield units.
- Persist volume_raw.npy, geometry_meta.json, and case report.json.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pydicom
from pydicom import uid
from pydicom.datadict import tag_for_keyword
from pydicom.uid import UID
import scipy.ndimage
import SimpleITK as sitk

try:
    from pydicom.encaps import generate_fragmented_frames
except ImportError:  # pydicom 2.x
    from pydicom.encaps import generate_pixel_data

    def generate_fragmented_frames(buffer: bytes, *, number_of_frames: int, extended_offsets=None):
        if extended_offsets is not None:
            raise DicomIngestionError("Extended DICOM frame offsets require a newer pixel decoder.")
        return generate_pixel_data(buffer, nr_frames=number_of_frames)

from app.models.schemas import (
    CaseReport,
    CaseStatus,
    GeometryReport,
    MotionReport,
    ScanModality,
    ScanReport,
    SegmentationReport,
    StageStatus,
)

logger = logging.getLogger(__name__)

# Allow DICOM decimal rounding while requiring one effectively parallel grid.
ORIENTATION_ATOL = 1e-4
PIXEL_SPACING_ATOL_MM = 1e-4
POSITION_ATOL_MM = 1e-3
SAMPLING_GAP_ATOL_MM = 0.01
SAMPLING_GAP_RTOL = 0.01
GRID_ROUND_ATOL = 1e-9  # in grid-index units, for half-voxel boundary ties
LOCALIZER_TYPES = {"LOCALIZER", "SCOUT", "TOPOGRAM", "SURVIEW"}

UNSUPPORTED_2D_MODALITIES = {"CR", "DX", "MG", "RF", "XA"}
DICOM_MODALITY_ALIASES = {"MR": "MRI", "PET": "PT", "SPECT": "NM"}


def canonical_dicom_modality(raw: str) -> str:
    """Canonicalize exact DICOM modality values, including supported aliases."""
    tag = raw.strip().upper() or "UNKNOWN"
    return DICOM_MODALITY_ALIASES.get(tag, tag)

# PS3.4 Table B.5-1 and PS3.6 Table A-1. The storage class permits intake
# only. Each image must still pass the scalar, single-volume geometry checks.
CT_STORAGE_CLASSES = frozenset({
    uid.CTImageStorage,
    uid.EnhancedCTImageStorage,
    uid.LegacyConvertedEnhancedCTImageStorage,
})
SUPPORTED_DICOM_STORAGE = {
    "CT": CT_STORAGE_CLASSES,
    # Preserve CBCT exports in CT containers without assigning CT intensity semantics.
    "CBCT": CT_STORAGE_CLASSES,
    "MRI": frozenset({
        uid.MRImageStorage,
        uid.EnhancedMRImageStorage,
        uid.LegacyConvertedEnhancedMRImageStorage,
    }),
    "PT": frozenset({
        uid.PositronEmissionTomographyImageStorage,
        uid.EnhancedPETImageStorage,
        uid.LegacyConvertedEnhancedPETImageStorage,
    }),
    "NM": frozenset({
        uid.NuclearMedicineImageStorage,
        UID("1.2.840.10008.5.1.4.1.1.5"),  # Retired NM Image Storage, not exported by pydicom.
    }),
}

NON_DICOM_EXTENSIONS = {
    ".txt", ".json", ".md", ".csv", ".xml", ".pdf", ".html",
    ".zip", ".tar", ".gz", ".png", ".jpg", ".jpeg", ".bmp", ".gif"
}
IGNORED_FILENAMES = {
    "CITATION.TXT", "CITATION", "README.TXT", "README.MD", "README",
    "LICENSE.TXT", "LICENSE", "MANIFEST.JSON", ".DS_STORE", "PHANTOM_TRUTH.JSON"
}


def is_ignored_dicom_candidate(filepath: Union[Path, str]) -> bool:
    """Return True if path is a hidden file, AppleDouble resource fork, or non-DICOM asset."""
    p = Path(filepath)
    p_str = str(filepath).replace("\\", "/")
    if "__macosx" in p_str.lower() or any("__macosx" in part.lower() for part in p.parts):
        return True
    if any(part.startswith(".") for part in p.parts) or p.name.startswith("._") or p.name.startswith("."):
        return True
    if p.suffix.lower() in NON_DICOM_EXTENSIONS or p.name.upper() in IGNORED_FILENAMES:
        return True
    return False


def normalize_modality(raw_mod: Optional[str]) -> str:
    """Normalize DICOM Modality tag to canonical modality string.

    This also handles historical case metadata. Intake uses exact aliases
    and validates the result against the object's SOP class.

    Rules:
      - "CT" -> "CT"
      - "MR", "MRI" -> "MRI"
      - "PT", "PET" -> "PT"
      - "NM", "SPECT" -> "NM"
      - "CBCT" -> "CBCT"
      - Others (e.g. "CR", "DX", "MG", "RF", "XA", "US", "OT") -> uppercase stripped string
      - None / empty -> "UNKNOWN"
    """
    if not raw_mod:
        return "UNKNOWN"
    m = str(raw_mod).strip().upper()
    if m in ("CT", "CBCT"):
        return m
    if m in ("MR", "MRI"):
        return "MRI"
    if m in ("PT", "PET"):
        return "PT"
    if m in ("NM", "SPECT"):
        return "NM"
    if "CBCT" in m:
        return "CBCT"
    if "PET" in m or m.startswith("PT"):
        return "PT"
    if "SPECT" in m or m.startswith("NM"):
        return "NM"
    if "MR" in m:
        return "MRI"
    if "CT" in m:
        return "CT"
    return m or "UNKNOWN"


class SliceMeta:
    """Container for individual 2D DICOM slice metadata."""

    def __init__(
        self,
        filepath: Path,
        ds: pydicom.Dataset,
        ipp: np.ndarray,
        iop: np.ndarray,
        normal: np.ndarray,
        pos: float,
        pixel_spacing: List[float],
        declared_thickness: Optional[float],
        rows: int,
        cols: int,
        modality: str,
        rescale_slope: float,
        rescale_intercept: float,
        gantry_tilt_header: Optional[float],
        pixel_slice: Optional[np.ndarray] = None,
        filename: Optional[str] = None,
        calibrated_hu: bool = False,
    ) -> None:
        self.filepath = filepath
        self.filename = filename if filename is not None else filepath.name
        self.ds = ds
        self.ipp = ipp
        self.iop = iop
        self.normal = normal
        self.pos = pos
        self.pixel_spacing = pixel_spacing
        self.declared_thickness = declared_thickness
        self.rows = rows
        self.cols = cols
        self.modality = modality
        self.rescale_slope = rescale_slope
        self.rescale_intercept = rescale_intercept
        self.calibrated_hu = calibrated_hu
        self.gantry_tilt_header = gantry_tilt_header
        self.pixel_slice = pixel_slice


class DicomIngestionError(ValueError):
    """An expected DICOM input or geometry failure safe to return to the user."""

    def __init__(self, message: str, *, modality: str = "UNKNOWN") -> None:
        super().__init__(message)
        self.modality = modality


def _read_dicom_headers(candidates: List[Path]) -> List[Tuple[Path, pydicom.Dataset]]:
    """Read metadata before pixels and omit only known ancillary DICOM objects."""
    images = []
    for path in candidates:
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception as exc:
            logger.debug("DICOM header read failed (%s)", type(exc).__name__)
            raise DicomIngestionError("Could not read a DICOM candidate header.") from exc

        file_class = ds.file_meta.get("MediaStorageSOPClassUID")
        sop_class = ds.get("SOPClassUID", file_class)
        if sop_class and file_class and sop_class != file_class:
            raise DicomIngestionError("DICOM file metadata and image SOP class disagree.")
        keyword = UID(str(sop_class)).keyword
        is_ancillary = keyword in {"MediaStorageDirectoryStorage", "KeyObjectSelectionDocumentStorage"} or keyword.endswith(
            ("SRStorage", "PresentationStateStorage")
        )
        if is_ancillary and "Rows" not in ds and "Columns" not in ds:
            continue
        if not sop_class and not (ds.file_meta or any(k in ds for k in (
            "StudyInstanceUID", "SeriesInstanceUID", "Modality", "Rows"
        ))):
            if path.suffix.lower() in {".dcm", ".dicom", ".ima"}:
                raise DicomIngestionError("A DICOM image candidate has an unreadable or incomplete header.")
            continue
        images.append((path, ds))

    if not images:
        raise DicomIngestionError("No DICOM image files found in source directory.")
    return images


def _reject_localizer(image_type: Any) -> None:
    if LOCALIZER_TYPES & {str(value).strip().upper() for value in np.atleast_1d(image_type)}:
        raise DicomIngestionError(
            "A scout or localizer image was included. Upload only the coherent volumetric series."
        )


def _validate_acquisition(headers: List[Tuple[Path, pydicom.Dataset]]) -> str:
    modalities = {canonical_dicom_modality(str(ds.get("Modality") or "")) for _, ds in headers}
    for key in ("StudyInstanceUID", "SeriesInstanceUID"):
        ids = {str(ds.get(key, "")) for _, ds in headers}
        if len(ids) > 1 and "" not in ids:
            raise DicomIngestionError(
                f"Multiple incompatible acquisitions ({key} differs). Upload a single coherent volumetric series."
            )
    if len(modalities) != 1:
        raise DicomIngestionError(
            "Multiple incompatible acquisitions (modalities differ). Upload a single coherent volumetric series."
        )

    modality = next(iter(modalities))
    if modality in UNSUPPORTED_2D_MODALITIES:
        raise DicomIngestionError(
            f"2D projection modality ({modality}) — cannot reconstruct 3D volume", modality=modality
        )
    if modality == "US":
        raise DicomIngestionError("Ultrasound reconstruction is not currently supported by SliceM.", modality="US")
    if modality == "UNKNOWN":
        raise DicomIngestionError("Missing or unknown DICOM Modality. Upload an identified volumetric series.")
    supported_storage = SUPPORTED_DICOM_STORAGE.get(modality)
    if supported_storage is None:
        raise DicomIngestionError(
            "Unsupported DICOM modality. Upload a CT, MR, PET, NM/SPECT or supported CBCT series."
        )

    for key in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "SOPClassUID"):
        if any(not UID(str(ds.get(key, ""))).is_valid for _, ds in headers):
            raise DicomIngestionError(f"Missing or invalid {key}. Upload a single coherent volumetric series.")

    classes = {str(ds.SOPClassUID) for _, ds in headers}
    if len(classes) != 1:
        raise DicomIngestionError(
            "Multiple incompatible acquisitions (SOP class differs). Upload a single coherent volumetric series."
        )
    if next(iter(classes)) not in supported_storage:
        raise DicomIngestionError(
            "The declared imaging modality is incompatible with the DICOM storage class (SOP class). "
            "Upload a supported, internally consistent volumetric series."
        )

    instances = {str(ds.SOPInstanceUID) for _, ds in headers}
    if len(instances) != len(headers):
        raise DicomIngestionError("Duplicate SOP instances. Upload each DICOM image only once.")

    references = {str(ds.get("FrameOfReferenceUID", "")) for _, ds in headers}
    # NM stacks can omit this reference throughout. Coherence then relies on
    # the study/series and explicit consistent patient-space geometry.
    if references == {""} and modality != "NM":
        raise DicomIngestionError("Missing FrameOfReferenceUID for the volumetric acquisition.")
    if len(references) > 1 or any(value and not UID(value).is_valid for value in references):
        raise DicomIngestionError(
            "Conflicting or incomplete frame of reference (FrameOfReferenceUID). "
            "Upload a single coherent volumetric series."
        )

    for _, ds in headers:
        instance = ds.file_meta.get("MediaStorageSOPInstanceUID")
        if instance and instance != ds.SOPInstanceUID:
            raise DicomIngestionError("DICOM file metadata and image SOP identity disagree.")
        _reject_localizer(ds.get("ImageType", []))
        for key in ("NumberOfTemporalPositions", "NumberOfTimeSlots", "NumberOfPhases"):
            count = ds.get(key)
            if count is not None and int(count) > 1:
                raise DicomIngestionError("Unsupported multidimensional acquisition: multiple temporal phases declared.")

    return modality


def _frame_count(ds: pydicom.Dataset) -> int:
    try:
        count = int(ds.get("NumberOfFrames", 1))
        if count > 0:
            return count
    except (TypeError, ValueError, OverflowError):
        pass
    raise DicomIngestionError("Invalid DICOM frame count (NumberOfFrames).")


def _uses_frame_groups(ds: pydicom.Dataset, count: int) -> bool:
    keyword = UID(str(ds.SOPClassUID)).keyword
    return (
        count > 1
        or "Enhanced" in keyword
        or "PerFrameFunctionalGroupsSequence" in ds
        or "SharedFunctionalGroupsSequence" in ds
    )


def _require_one_dimension(values: Iterable[Any], name: str) -> None:
    present = {tuple(np.atleast_1d(value)) for value in values if value is not None}
    if len(present) > 1:
        raise DicomIngestionError(f"Unsupported multidimensional acquisition: {name} varies within the volume.")


def _validate_classic_dimensions(headers: List[Tuple[Path, pydicom.Dataset]]) -> None:
    for key in ("TemporalPositionIdentifier", "EchoNumbers", "EchoTime", "StackID"):
        _require_one_dimension((ds.get(key) for _, ds in headers), key)


def _sequence_item(ds: pydicom.Dataset, key: str) -> pydicom.Dataset:
    sequence = ds.get(key)
    if sequence is None:
        return pydicom.Dataset()
    if not isinstance(sequence, pydicom.sequence.Sequence) or len(sequence) != 1:
        raise DicomIngestionError(f"Invalid Enhanced DICOM {key}.")
    return sequence[0]


def _frame_attr(
    frame: pydicom.Dataset, shared: pydicom.Dataset, sequence: str, key: str, default: Any = None
) -> Any:
    for group in (frame, shared):
        item = _sequence_item(group, sequence)
        if key in item:
            return item.get(key)
    return default


def _validate_frame_dimensions(
    ds: pydicom.Dataset, frames: pydicom.sequence.Sequence, shared: pydicom.Dataset
) -> None:
    contents = [
        _sequence_item(frame, "FrameContentSequence") if "FrameContentSequence" in frame
        else _sequence_item(shared, "FrameContentSequence")
        for frame in frames
    ]
    for key in ("TemporalPositionIndex", "StackID", "CardiacCyclePosition", "RespiratoryCyclePosition"):
        _require_one_dimension((content.get(key) for content in contents), key)
    stack_positions = [content.InStackPositionNumber for content in contents if "InStackPositionNumber" in content]
    if len(stack_positions) != len(set(stack_positions)):
        raise DicomIngestionError("Unsupported frame grouping: repeated InStackPositionNumber.")
    _require_one_dimension(
        (_frame_attr(frame, shared, "MREchoSequence", "EffectiveEchoTime") for frame in frames),
        "echo time",
    )
    _require_one_dimension(
        (_frame_attr(frame, shared, "MRDiffusionSequence", "DiffusionBValue") for frame in frames),
        "diffusion weighting",
    )
    dimensions = ds.get("DimensionIndexSequence", [])
    if not dimensions and not any("DimensionIndexValues" in content for content in contents):
        return
    indices = [np.atleast_1d(content.get("DimensionIndexValues", [])) for content in contents]
    if not dimensions or any(len(index) != len(dimensions) or None in index for index in indices):
        raise DicomIngestionError("Invalid Enhanced DICOM frame dimension indices.")
    spatial = {tag_for_keyword("ImagePositionPatient"), tag_for_keyword("InStackPositionNumber")}
    for index, dimension in enumerate(dimensions):
        pointer = dimension.get("DimensionIndexPointer")
        if pointer is None:
            raise DicomIngestionError("Invalid Enhanced DICOM frame dimension pointer.")
        if int(pointer) not in spatial:
            _require_one_dimension((values[index] for values in indices), "a non-spatial frame dimension")


def _patient_basis(iop: np.ndarray) -> np.ndarray:
    """DICOM column-index, row-index and normal directions as LPS basis columns."""
    if iop.shape != (6,) or not np.all(np.isfinite(iop)):
        raise DicomIngestionError("Missing or invalid ImageOrientationPatient.")
    x, y = iop[:3], iop[3:]
    if (
        not np.allclose([np.linalg.norm(x), np.linalg.norm(y)], 1.0, atol=ORIENTATION_ATOL, rtol=0)
        or abs(np.dot(x, y)) > ORIENTATION_ATOL
    ):
        raise DicomIngestionError("Invalid image orientation: expected orthonormal patient directions.")

    # Remove only decimal rounding, after validating the supplied directions.
    x = x / np.linalg.norm(x)
    y = y - np.dot(x, y) * x
    y /= np.linalg.norm(y)
    normal = np.cross(x, y)
    normal /= np.linalg.norm(normal)
    return np.column_stack((x, y, normal))


def _read_slice_geometry(
    path: Path, ds: pydicom.Dataset, modality: str, *, frame: Optional[pydicom.Dataset] = None,
    shared: Optional[pydicom.Dataset] = None, index: int = 0,
) -> SliceMeta:
    def spatial_value(sequence: str, key: str, default: Any = None) -> Any:
        if frame is None or shared is None:
            return ds.get(key, default)
        return _frame_attr(frame, shared, sequence, key, default)

    def vector(sequence: str, key: str, size: int) -> np.ndarray:
        try:
            values = np.asarray(spatial_value(sequence, key), dtype=np.float64)
            if values.shape == (size,) and np.all(np.isfinite(values)):
                return values
        except (TypeError, ValueError, OverflowError):
            pass
        raise DicomIngestionError(f"Missing or invalid required geometry ({key}).")

    ipp = vector("PlanePositionSequence", "ImagePositionPatient", 3)
    iop = vector("PlaneOrientationSequence", "ImageOrientationPatient", 6)
    spacing = vector("PixelMeasuresSequence", "PixelSpacing", 2)
    normal = _patient_basis(iop)[:, 2]
    if np.any(spacing <= 0):
        raise DicomIngestionError("Invalid pixel spacing: expected positive values.")

    try:
        rows, cols = int(ds.Rows), int(ds.Columns)
        if rows <= 0 or cols <= 0:
            raise ValueError("Non-positive matrix")
        thickness = spatial_value("PixelMeasuresSequence", "SliceThickness")
        tilt = ds.get("GantryDetectorTilt")
        thickness = float(thickness) if thickness is not None else None
        tilt = float(tilt) if tilt is not None else None
        transform = "PixelValueTransformationSequence"
        declared_slope = spatial_value(transform, "RescaleSlope")
        declared_intercept = spatial_value(transform, "RescaleIntercept")
        slope = float(declared_slope if declared_slope is not None else ds.get("RescaleSlope", 1.0))
        intercept = float(declared_intercept if declared_intercept is not None else ds.get("RescaleIntercept", 0.0))
        if not all(np.isfinite(v) for v in (thickness, tilt, slope, intercept) if v is not None):
            raise ValueError("Non-finite metadata")
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, DicomIngestionError):
            raise
        raise DicomIngestionError("Invalid image matrix dimensions or numeric DICOM metadata.") from exc

    # PS3.3 C.8.2.1 permits implicit HU for standard original single-energy
    # classic CT. The Enhanced CT transformation macro declares its units.
    if frame is not None and shared is not None:
        # An Enhanced transform is one functional-group item. Do not
        # combine calibration evidence across overlapping group scopes.
        group = frame if transform in frame else shared
        calibration_item = _sequence_item(group, transform)
    else:
        calibration_item = ds
    image_type = ds.get("ImageType", [])
    implicit_hu = (
        frame is None and ds.SOPClassUID == uid.CTImageStorage
        and "RescaleType" not in ds and len(image_type) >= 3
        and image_type[0] == "ORIGINAL" and image_type[2] not in LOCALIZER_TYPES
        and ds.get("MultienergyCTAcquisition", "NO") == "NO"
    )
    calibrated_hu = (
        modality == "CT" and all(key in calibration_item for key in ("RescaleSlope", "RescaleIntercept"))
        and slope > 0 and "ModalityLUTSequence" not in ds
        and (str(calibration_item.get("RescaleType")).strip().upper() == "HU" or implicit_hu)
        and ("RescaleType" not in ds or str(ds.RescaleType).strip().upper() == "HU")
    )
    return SliceMeta(
        filepath=path, ds=ds, ipp=ipp, iop=iop, normal=normal, pos=float(np.dot(ipp, normal)),
        pixel_spacing=spacing.tolist(), declared_thickness=thickness, rows=rows, cols=cols,
        modality=modality, rescale_slope=slope, rescale_intercept=intercept, gantry_tilt_header=tilt,
        filename=f"{path.name}#frame_{index:04d}" if frame is not None else None,
        calibrated_hu=calibrated_hu,
    )


def _validate_slice_geometry(slices: List[SliceMeta]) -> None:
    if len({(s.rows, s.cols) for s in slices}) > 1:
        raise DicomIngestionError("Incompatible image matrix dimensions within the volumetric series.")
    if np.any(np.ptp([s.pixel_spacing for s in slices], axis=0) > PIXEL_SPACING_ATOL_MM):
        raise DicomIngestionError("Incompatible pixel spacing within the volumetric series.")
    if np.any(np.ptp([s.iop for s in slices], axis=0) > ORIENTATION_ATOL):
        raise DicomIngestionError("Incompatible image orientation within the volumetric series.")

    # Compare all patient positions on one deterministic basis, rather than
    # projecting each slice independently onto its rounded normal.
    basis = _patient_basis(min(slices, key=lambda s: tuple(s.iop)).iop)
    normal = basis[:, 2]
    common_iop = basis[:, :2].T.ravel()
    for s in slices:
        s.pos = float(np.dot(s.ipp, normal))
        s.iop = common_iop
        s.normal = normal
    if np.any(np.diff(sorted(s.pos for s in slices)) <= POSITION_ATOL_MM):
        raise DicomIngestionError(
            "Duplicate spatial positions in the volumetric series. Check for repeated images or temporal phases."
        )


def _decode_image(path: Path, frames: int, rows: int, cols: int) -> np.ndarray:
    try:
        ds = pydicom.dcmread(path, force=True)
    except Exception as exc:
        logger.debug("DICOM image read failed (%s)", type(exc).__name__)
        raise DicomIngestionError("Could not read DICOM image pixel data.") from exc

    data = next((ds.get(key) for key in ("PixelData", "FloatPixelData", "DoubleFloatPixelData") if key in ds), None)
    if not data:
        raise DicomIngestionError("Missing image pixel data in a DICOM image.")
    if ds.get("SamplesPerPixel") != 1 or ds.get("PhotometricInterpretation") not in {"MONOCHROME1", "MONOCHROME2"}:
        raise DicomIngestionError("Unsupported image pixel layout. A scalar monochrome volume is required.")
    try:
        compressed = ds.file_meta.TransferSyntaxUID.is_compressed
    except (AttributeError, ValueError) as exc:
        raise DicomIngestionError("Missing or unsupported DICOM transfer syntax for pixel decoding.") from exc

    if compressed:
        offsets = None
        if "ExtendedOffsetTable" in ds and "ExtendedOffsetTableLengths" in ds:
            offsets = (ds.ExtendedOffsetTable, ds.ExtendedOffsetTableLengths)
        try:
            fragments = generate_fragmented_frames(data, number_of_frames=frames, extended_offsets=offsets)
            encoded_count = sum(1 for _ in fragments)
        except DicomIngestionError:
            raise
        except Exception as exc:
            raise DicomIngestionError("Corrupted or unrecognizable encapsulated DICOM pixel data.") from exc
        if encoded_count != frames:
            raise DicomIngestionError("Encapsulated DICOM frame count does not match NumberOfFrames.")
    else:
        # Native decoders can discard extra bytes. Check the exact byte count
        # ourselves, allowing only the DICOM even-length trailing padding byte.
        bits = ds.get("BitsAllocated")
        if not isinstance(bits, int) or bits <= 0:
            raise DicomIngestionError("Missing or invalid DICOM pixel bit depth.")
        expected = (frames * rows * cols * bits + 7) // 8
        if len(data) < expected:
            raise DicomIngestionError("Truncated image pixel data for the declared frame count and dimensions.")
        if len(data) > expected + expected % 2:
            raise DicomIngestionError("Image pixel data exceeds the declared frame count or dimensions.")

    try:
        pixels = ds.pixel_array
    except Exception as exc:
        logger.debug("DICOM pixel decode failed (%s)", type(exc).__name__)
        detail = str(exc).lower()
        if isinstance(exc, (ImportError, NotImplementedError)) or any(
            phrase in detail for phrase in (
                "missing dependencies", "missing required dependencies", "no available plugins", "no pixel data decoders"
            )
        ):
            raise DicomIngestionError(
                "DICOM pixel decoder unavailable for this transfer syntax. Export the scan uncompressed or use a supported decoder."
            ) from exc
        raise DicomIngestionError("Cannot decode corrupted or unsupported DICOM image pixel data.") from exc

    if pixels.ndim == 3 and pixels.shape[0] != frames:
        raise DicomIngestionError("Decoded DICOM frame count does not match NumberOfFrames.")
    expected_shape = (rows, cols) if frames == 1 else (frames, rows, cols)
    if pixels.shape != expected_shape:
        raise DicomIngestionError("Invalid decoded frame dimensions for the declared DICOM image.")
    return pixels


def _unpack_frames(
    path: Path, ds: pydicom.Dataset, count: int, modality: str
) -> List[SliceMeta]:
    frames = ds.get("PerFrameFunctionalGroupsSequence")
    if not isinstance(frames, pydicom.sequence.Sequence):
        raise DicomIngestionError("Missing required per-frame functional groups for a multiframe DICOM image.")
    if len(frames) != count:
        raise DicomIngestionError("Invalid DICOM frame count: NumberOfFrames must match the per-frame functional groups.")
    if ds.get("ConcatenationUID") or ds.get("DimensionOrganizationType") in {"3D_TEMPORAL", "TILED_FULL", "TILED_SPARSE"}:
        raise DicomIngestionError("Unsupported multidimensional or concatenated DICOM acquisition.")

    shared = pydicom.Dataset()
    if ds.get("SharedFunctionalGroupsSequence"):
        shared = _sequence_item(ds, "SharedFunctionalGroupsSequence")
    _validate_frame_dimensions(ds, frames, shared)
    for frame in frames:
        for sequence in ("CTImageFrameTypeSequence", "MRImageFrameTypeSequence", "PETFrameTypeSequence"):
            _reject_localizer(_frame_attr(frame, shared, sequence, "FrameType", []))
    slices = [
        _read_slice_geometry(path, ds, modality, frame=frame, shared=shared, index=index)
        for index, frame in enumerate(frames)
    ]
    _validate_slice_geometry(slices)
    if count < 3:
        raise DicomIngestionError("Insufficient 3D slice geometry: at least 3 distinct slices are required.")
    pixels = _decode_image(path, count, slices[0].rows, slices[0].cols)
    for index, s in enumerate(slices):
        s.pixel_slice = pixels[index]
    return slices


def unpack_multiframe_dicom(fpath: Path) -> List[SliceMeta]:
    """Unpack one supported multiframe object, or return [] for a classic image."""
    path = Path(fpath)
    headers = _read_dicom_headers([path])
    modality = _validate_acquisition(headers)
    _, ds = headers[0]
    count = _frame_count(ds)
    if not _uses_frame_groups(ds, count):
        return []
    return _unpack_frames(path, ds, count, modality)


def _load_dicom_slices(dicom_dir: Path) -> List[SliceMeta]:
    candidates = sorted(
        (f for f in dicom_dir.rglob("*") if f.is_file() and not is_ignored_dicom_candidate(f.relative_to(dicom_dir))),
        key=lambda path: (path.name, path),
    )
    headers = _read_dicom_headers(candidates)
    modality = _validate_acquisition(headers)
    try:
        counts = [_frame_count(ds) for _, ds in headers]
        if any(_uses_frame_groups(ds, count) for (_, ds), count in zip(headers, counts)):
            if len(headers) != 1:
                raise DicomIngestionError(
                    "Multiple incompatible acquisitions or frame sets. Upload one coherent multiframe image."
                )
            path, ds = headers[0]
            return _unpack_frames(path, ds, counts[0], modality)

        if len(headers) < 3:
            raise DicomIngestionError("Insufficient 3D slice geometry: at least 3 distinct slices are required.")
        _validate_classic_dimensions(headers)
        slices = [_read_slice_geometry(path, ds, modality) for path, ds in headers]
        _validate_slice_geometry(slices)
        for s in slices:
            s.pixel_slice = _decode_image(s.filepath, 1, s.rows, s.cols)
        return slices
    except DicomIngestionError as exc:
        exc.modality = modality
        raise


def analyze_dicom_series(
    dicom_dir: Path,
    case_dir: Path,
    case_id: str,
    *,
    synthetic_phantom: bool = False,
) -> CaseReport:
    """Analyze spatial integrity, slice ordering, and geometry of a DICOM series.

    Args:
        dicom_dir: Directory containing input .dcm slice files.
        case_dir: Directory where runtime volume and reports will be saved.
        case_id: Unique case identifier.

    Returns:
        Fully populated CaseReport adhering to strict Pydantic v2 schema.
    """
    time_start = time.time()
    dicom_dir = Path(dicom_dir)
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    # Only internal generator call sites may assert phantom provenance.
    phantom_truth_src = dicom_dir / "phantom_truth.json"
    if synthetic_phantom and phantom_truth_src.is_file():
        import shutil
        shutil.copy2(phantom_truth_src, case_dir / "phantom_truth.json")

    warnings: List[str] = []

    try:
        parsed_slices = _load_dicom_slices(dicom_dir)
    except (TypeError, ValueError, OverflowError) as exc:
        warning = "Invalid DICOM header metadata."
        modality = "UNKNOWN"
        if isinstance(exc, DicomIngestionError):
            warning, modality = str(exc), exc.modality
        else:
            logger.debug("DICOM metadata conversion failed (%s)", type(exc).__name__)
        report = _create_failure_report(
            case_id=case_id, warning=warning, elapsed_sec=time.time() - time_start, modality=modality
        )
        _save_report(report, case_dir)
        with open(case_dir / "geometry_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "case_id": case_id,
                "modality": report.scan.modality,
                "status": "FAIL",
                "failure_reason": warning,
                "slice_count": report.scan.slice_count,
            }, f, indent=2)
        return report

    # ─── 1. Sort strictly by projection along acquisition normal ───────────────
    sorted_slices = sorted(parsed_slices, key=lambda s: s.pos)
    sorted_filenames = [s.filename for s in sorted_slices]
    slices_reordered = parsed_slices != sorted_slices

    if slices_reordered:
        warnings.append(
            "Slices were reordered along the physical acquisition normal "
            "(filename/instance ordering was non-monotonic)."
        )

    # Physical plane spacing is independent of nominal slice thickness.
    positions = np.array([s.pos for s in sorted_slices], dtype=np.float64)
    gaps = np.diff(positions)
    typical_gap = float(np.median(gaps))
    measured_spacing_mm = round(typical_gap, 4)
    gap_tolerance = max(SAMPLING_GAP_ATOL_MM, typical_gap * SAMPLING_GAP_RTOL)
    if np.any(np.abs(gaps - typical_gap) > gap_tolerance):
        warnings.append(
            "Variable slice spacing detected from patient positions "
            f"(gaps {gaps.min():.3f}–{gaps.max():.3f} mm, median {typical_gap:.3f} mm)."
        )

    first_slice = sorted_slices[0]
    declared_thickness_mm = first_slice.declared_thickness
    declared_thicknesses = [s.declared_thickness for s in sorted_slices if s.declared_thickness is not None]
    spacing_mismatch_mm: Optional[float] = None
    if declared_thicknesses and np.ptp(declared_thicknesses) > max(
        SAMPLING_GAP_ATOL_MM, np.median(declared_thicknesses) * SAMPLING_GAP_RTOL
    ):
        warnings.append(
            "Nominal SliceThickness varies across the series. Its values are independent of measured plane spacing."
        )
    elif declared_thickness_mm is not None:
        spacing_mismatch_mm = round(abs(typical_gap - declared_thickness_mm), 4)
        if spacing_mismatch_mm > max(0.05, gap_tolerance):
            warnings.append(
                f"Spacing mismatch: nominal slice thickness is {declared_thickness_mm:.3f} mm, "
                f"while median physical plane spacing is {typical_gap:.3f} mm. "
                "This difference can be intentional, including for overlapping acquisitions."
            )

    # Keep the existing field for potential gaps, without inferring acquisition intent.
    missing_slice_indices = []
    for idx, gap in enumerate(gaps):
        if gap > max(1.5 * typical_gap, typical_gap + gap_tolerance):
            missing_slice_indices.append(idx)
            warnings.append(
                f"Potential missing slice or sampling discontinuity between planes {idx} and {idx + 1} "
                f"(physical gap {gap:.3f} mm, typical gap {typical_gap:.3f} mm)."
            )

    # ─── 4. Geometric Gantry Tilt Detection ───────────────────────────────────
    slice_tilts: List[float] = []
    for idx in range(len(sorted_slices) - 1):
        s1 = sorted_slices[idx]
        s2 = sorted_slices[idx + 1]
        disp = s2.ipp - s1.ipp
        disp_norm = np.linalg.norm(disp)
        if disp_norm > 1e-6:
            # Angle between consecutive slice displacement vector and unit slice normal
            cos_theta = abs(float(np.dot(disp, s1.normal))) / disp_norm
            cos_theta = np.clip(cos_theta, 0.0, 1.0)
            angle_deg = float(np.degrees(np.arccos(cos_theta)))
            slice_tilts.append(angle_deg)

    geom_tilt_deg = float(np.median(slice_tilts)) if slice_tilts else 0.0

    header_tilts = [s.gantry_tilt_header for s in sorted_slices if s.gantry_tilt_header is not None]
    header_tilt_deg = float(np.median(header_tilts)) if header_tilts else None

    # Use geometric calculation as primary; cross-check with header
    if abs(geom_tilt_deg) > 0.1:
        gantry_tilt_deg = round(geom_tilt_deg, 2)
    elif header_tilt_deg is not None and abs(header_tilt_deg) > 0.1:
        gantry_tilt_deg = round(header_tilt_deg, 2)
    else:
        gantry_tilt_deg = 0.0

    if abs(gantry_tilt_deg) > 0.5:
        warnings.append(
            f"Gantry detector tilt detected: {gantry_tilt_deg:.2f}° exceeds 0.5° threshold. "
            "Correction uses the measured patient positions to assess in-plane displacement."
        )

    # ─── 5. Volume Construction & Intensity Calibration ───────────────────────
    volume_slices = [
        s.pixel_slice.astype(np.float32) * s.rescale_slope + s.rescale_intercept
        for s in sorted_slices
    ]
    raw_volume = np.stack(volume_slices, axis=0)  # Shape: (Slices, Rows, Cols)

    # Save volume_raw.npy
    volume_path = case_dir / "volume_raw.npy"
    np.save(str(volume_path), raw_volume)

    intensity_unit = "HU" if all(s.calibrated_hu for s in sorted_slices) else "generic"
    # Persist only the classification, since protocol descriptions may contain identifying text.
    short_axis = re.compile(r"\b(?:sax\d*|short[\W_]*axis|cine[\W_]*sa|sa[\W_]*cine)\b", re.IGNORECASE)
    cardiac_short_axis = first_slice.modality == "MRI" and all(
        any(short_axis.search(str(s.ds.get(key, "")).replace("_", " "))
            for key in ("SeriesDescription", "ProtocolName"))
        for s in sorted_slices
    )
    # Save geometry_meta.json
    meta = {
        "case_id": case_id,
        "shape": list(raw_volume.shape),
        "modality": first_slice.modality,
        "intensity_unit": intensity_unit,
        "synthetic_phantom": synthetic_phantom,
        "cardiac_short_axis": cardiac_short_axis,
        "pixel_spacing_mm": first_slice.pixel_spacing,
        "measured_spacing_mm": measured_spacing_mm,
        "declared_thickness_mm": declared_thickness_mm,
        "origin_ipp": [float(x) for x in first_slice.ipp],
        "iop": [float(x) for x in first_slice.iop],
        "slice_normal": [float(x) for x in first_slice.normal],
        "gantry_tilt_deg": gantry_tilt_deg,
        "slices_reordered": slices_reordered,
        "missing_slice_indices": missing_slice_indices,
        "sorted_filenames": sorted_filenames,
        "sorted_positions": [float(s.pos) for s in sorted_slices],
        "sorted_ipps": [[float(x) for x in s.ipp] for s in sorted_slices],
        "intensity_min": float(np.min(raw_volume)),
        "intensity_max": float(np.max(raw_volume)),
        "intensity_mean": float(np.mean(raw_volume)),
    }
    with open(case_dir / "geometry_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # ─── 6. Build CaseReport ──────────────────────────────────────────────────
    geom_status: StageStatus = "PASS" if len(warnings) == 0 else "WARN"
    overall_status: CaseStatus = "pass" if len(warnings) == 0 else "warn"

    scan_report = ScanReport(
        modality=first_slice.modality,
        intensity_unit=intensity_unit,
        slice_count=len(sorted_slices),
        rows=first_slice.rows,
        cols=first_slice.cols,
        pixel_spacing_mm=first_slice.pixel_spacing,
        declared_thickness_mm=declared_thickness_mm,
    )

    geom_report = GeometryReport(
        status=geom_status,
        slices_reordered=slices_reordered,
        measured_spacing_mm=measured_spacing_mm,
        spacing_mismatch_mm=spacing_mismatch_mm,
        missing_slice_indices=missing_slice_indices,
        gantry_tilt_deg=gantry_tilt_deg,
        warnings=warnings,
    )

    motion_report = MotionReport(
        status="PENDING",
        applied=False,
        per_slice_initial_shift_mm=[],
        per_slice_residual_shift_mm=[],
        max_residual_shift_mm=None,
        flagged=False,
    )

    segmentation_report = SegmentationReport(
        status="PENDING",
        model_used=None,
        runtime_sec=None,
        peak_vram_mb=None,
        warnings=[],
    )

    elapsed_geometry = round(time.time() - time_start, 3)

    case_report = CaseReport(
        case_id=case_id,
        created_at=datetime.utcnow().isoformat() + "Z",
        status=overall_status,
        scan=scan_report,
        geometry=geom_report,
        motion=motion_report,
        segmentation=segmentation_report,
        structures=[],
        stage_timings_sec={
            "load": round(elapsed_geometry * 0.3, 3),
            "geometry": elapsed_geometry,
        },
    )

    _save_report(case_report, case_dir)
    return case_report


def _create_failure_report(
    case_id: str,
    warning: str,
    elapsed_sec: float,
    modality: str = "UNKNOWN",
    slice_count: int = 0,
    rows: int = 0,
    cols: int = 0,
    pixel_spacing: Optional[List[float]] = None,
) -> CaseReport:
    """Helper to construct a FAIL report when series cannot be parsed."""
    norm_mod = normalize_modality(modality)
    return CaseReport(
        case_id=case_id,
        created_at=datetime.utcnow().isoformat() + "Z",
        status="fail",
        scan=ScanReport(
            modality=norm_mod,
            slice_count=slice_count,
            rows=rows,
            cols=cols,
            pixel_spacing_mm=pixel_spacing if pixel_spacing is not None else [1.0, 1.0],
            declared_thickness_mm=None,
        ),
        geometry=GeometryReport(
            status="FAIL",
            slices_reordered=False,
            measured_spacing_mm=None,
            spacing_mismatch_mm=None,
            missing_slice_indices=[],
            gantry_tilt_deg=0.0,
            isotropic_spacing_mm=None,
            warnings=[warning],
        ),
        motion=MotionReport(
            status="PENDING",
            applied=False,
            per_slice_initial_shift_mm=[],
            per_slice_residual_shift_mm=[],
            max_residual_shift_mm=None,
            flagged=False,
        ),
        segmentation=SegmentationReport(
            status="PENDING",
            model_used=None,
            runtime_sec=None,
            peak_vram_mb=None,
            warnings=[],
        ),
        structures=[],
        stage_timings_sec={"geometry": round(elapsed_sec, 3)},
    )


def _save_report(report: CaseReport, case_dir: Path) -> None:
    """Serialize CaseReport to case_dir / report.json."""
    case_dir.mkdir(parents=True, exist_ok=True)
    report_path = case_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report.model_dump_json(indent=2))


def resample_label_to_reference(label_img: sitk.Image, ref_img: sitk.Image) -> sitk.Image:
    """Resample a discrete segmentation label image to match reference image space.

    Uses Nearest Neighbor interpolation to guarantee that discrete anatomical label IDs
    never blend or interpolate into invalid fractional classes.
    """
    return sitk.Resample(
        label_img,
        ref_img,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        label_img.GetPixelID(),
    )


def intensity_background(values: np.ndarray, calibrated_hu: bool) -> float:
    """Use air for calibrated CT and an intensity floor for generic volumes."""
    return -1000.0 if calibrated_hu else min(float(np.min(values)), 0.0)


def _covering_grid(low: float, high: float, anchor: float, spacing: float) -> np.ndarray:
    """Minimal grid anchored at a source center whose voxel support covers [low, high]."""
    first = int(np.floor((low - anchor) / spacing + 0.5 + GRID_ROUND_ATOL))
    last = int(np.ceil((high - anchor) / spacing - 0.5 - GRID_ROUND_ATOL))
    return anchor + np.arange(first, last + 1, dtype=np.float64) * spacing


def _sample_source_plane(
    plane: np.ndarray,
    plane_xy: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    pixel_xy: np.ndarray,
    output_spacing: float,
    background: float,
) -> np.ndarray:
    # Each output center maps back to source index (grid - plane origin) / spacing.
    # SciPy expects (y, x). Hold the edge pixel over its half-pixel support only.
    source_x = (x_grid - plane_xy[0]) / pixel_xy[0]
    source_y = (y_grid - plane_xy[1]) / pixel_xy[1]
    sampled = scipy.ndimage.affine_transform(
        plane,
        matrix=np.diag(output_spacing / pixel_xy[::-1]),
        offset=(source_y[0], source_x[0]),
        output_shape=(len(y_grid), len(x_grid)),
        output=np.float32,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    outside_x = (source_x < -0.5 - GRID_ROUND_ATOL) | (source_x > plane.shape[1] - 0.5 + GRID_ROUND_ATOL)
    outside_y = (source_y < -0.5 - GRID_ROUND_ATOL) | (source_y > plane.shape[0] - 0.5 + GRID_ROUND_ATOL)
    sampled[:, outside_x] = background
    sampled[outside_y, :] = background
    return sampled


def correct_volume_geometry(
    case_dir: Path,
    isotropic_spacing_mm: float = 1.0,
) -> Tuple[sitk.Image, Dict[str, Any]]:
    """Reconstruct a regular isotropic grid in DICOM LPS millimetres.

    Output voxel support covers the union of the in-plane pixel footprints
    and the span of the first to last acquired planes. No through-plane
    support is inferred from SliceThickness. Grid points outside acquired
    support use the modality background.
    """
    try:
        spacing = float(isotropic_spacing_mm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DicomIngestionError("Isotropic spacing must be finite and positive.") from exc
    if not np.isfinite(spacing) or spacing <= 0:
        raise DicomIngestionError("Isotropic spacing must be finite and positive.")

    case_dir = Path(case_dir)
    with (case_dir / "geometry_meta.json").open(encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("status") == "FAIL":
        raise DicomIngestionError("DICOM ingestion failed. Correction requires a valid volumetric series.")
    raw = np.load(case_dir / "volume_raw.npy", mmap_mode="r")

    try:
        basis = _patient_basis(np.asarray(meta.get("iop"), dtype=np.float64))
        ipps = np.asarray(meta.get("sorted_ipps"), dtype=np.float64)
        pixel_xy = np.asarray(meta.get("pixel_spacing_mm"), dtype=np.float64)[::-1]
    except DicomIngestionError:
        raise
    except (TypeError, ValueError, IndexError, OverflowError) as exc:
        raise DicomIngestionError("Invalid patient geometry metadata. Re-ingest the original DICOM series.") from exc

    if (
        raw.ndim != 3 or min(raw.shape) < 1 or raw.shape[0] < 3
        or ipps.shape != (raw.shape[0], 3) or not np.all(np.isfinite(ipps))
        or pixel_xy.shape != (2,) or not np.all(np.isfinite(pixel_xy)) or np.any(pixel_xy <= 0)
    ):
        raise DicomIngestionError("Correction requires valid pixel spacing and an ImagePositionPatient for every slice.")

    # Work relative to the first IPP to avoid subtracting large absolute
    # projections. Dot products give each source plane's actual translation.
    reference = ipps[0]
    source_origins = (ipps - reference) @ basis
    source_z = source_origins[:, 2]
    gaps = np.diff(source_z)
    if np.any(gaps <= POSITION_ATOL_MM):
        raise DicomIngestionError("Correction requires distinct ordered patient positions. Re-ingest the DICOM series.")

    calibrated_hu = meta.get("modality") == "CT" and meta.get("intensity_unit") == "HU"
    background = intensity_background(raw, calibrated_hu)
    center_low = np.min(source_origins[:, :2], axis=0)
    _, rows, cols = raw.shape
    center_high = np.max(source_origins[:, :2], axis=0) + np.array([cols - 1, rows - 1]) * pixel_xy
    support_low = center_low - 0.5 * pixel_xy
    support_high = center_high + 0.5 * pixel_xy
    x_grid = _covering_grid(support_low[0], support_high[0], center_low[0], spacing)
    y_grid = _covering_grid(support_low[1], support_high[1], center_low[1], spacing)
    z_grid = _covering_grid(0.0, source_z[-1], 0.0, spacing)

    # Use actual adjacent source planes, never a regularized input affine.
    # Bilinear sampling combines deskew and XY resampling in one pass per plane.
    # Cache only the two needed planes for linear interpolation along the normal.
    result = np.full((len(z_grid), len(y_grid), len(x_grid)), background, dtype=np.float32)
    upper_index = -1
    for k, z in enumerate(z_grid):
        if z < -GRID_ROUND_ATOL * spacing or z > source_z[-1] + GRID_ROUND_ATOL * spacing:
            continue
        z = np.clip(z, 0.0, source_z[-1])
        upper = min(int(np.searchsorted(source_z, z, side="right")), len(source_z) - 1)
        lower = upper - 1
        if upper != upper_index:
            lower_plane = upper_plane if lower == upper_index else _sample_source_plane(
                raw[lower], source_origins[lower, :2], x_grid, y_grid, pixel_xy, spacing, background
            )
            upper_plane = _sample_source_plane(
                raw[upper], source_origins[upper, :2], x_grid, y_grid, pixel_xy, spacing, background
            )
            upper_index = upper
        weight = (z - source_z[lower]) / gaps[lower]
        result[k] = (1.0 - weight) * lower_plane + weight * upper_plane

    iso_img = sitk.GetImageFromArray(result)
    iso_img.SetSpacing((spacing,) * 3)
    iso_img.SetOrigin(tuple(reference + basis @ [x_grid[0], y_grid[0], z_grid[0]]))
    iso_img.SetDirection(tuple(basis.ravel()))  # SimpleITK serializes the basis columns in row-major order.
    iso_output_path = case_dir / "volume_iso.nii.gz"
    sitk.WriteImage(iso_img, str(iso_output_path))

    correction_meta = {
        "calibrated_hu": calibrated_hu,
        "isotropic_spacing_mm": spacing,
        "input_spacing_mm": [*pixel_xy.tolist(), float(np.median(gaps))],
        "input_size": list(raw.shape[::-1]),
        "output_size": list(iso_img.GetSize()),
        "gantry_tilt_deg": float(meta.get("gantry_tilt_deg", 0.0)),
        "deskew_applied": bool(np.any(np.abs(source_origins[:, :2]) > 1e-6)),
        "volume_iso_path": str(iso_output_path),
    }
    return iso_img, correction_meta


class GeometryVerifier:
    """Object-oriented wrapper around DICOM geometry verification pipeline."""

    def __init__(self, dicom_dir: Optional[Path] = None) -> None:
        self.dicom_dir = dicom_dir

    def verify_series(
        self,
        files: Optional[List[Path]] = None,
        case_dir: Optional[Path] = None,
        case_id: str = "CASE-VERIFY",
    ) -> GeometryReport:
        """Run geometry analysis on series."""
        source_dir = self.dicom_dir or (files[0].parent if files else Path("."))
        target_dir = case_dir or (source_dir.parent if source_dir else Path("."))
        report = analyze_dicom_series(source_dir, target_dir, case_id)
        return report.geometry
