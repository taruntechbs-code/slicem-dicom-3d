"""Compatibility rules for corrected volumes and TotalSegmentator requests."""

from dataclasses import dataclass
import json
from pathlib import Path

from app.core.geometry import SUPPORTED_DICOM_STORAGE, canonical_dicom_modality
from app.models.schemas import CaseReport, IntensityUnit

MODEL_ENGINES = {"totalsegmentator_fast", "totalsegmentator_full"}
THRESHOLD_ENGINES = {"intensity_otsu", "phantom_threshold", "ct_bone_threshold"}
VOLUMETRIC_FALLBACK = {"PT", "NM", "CBCT"}
DEFAULT_TASKS = {"CT": "total", "MRI": "total_mr"}
TASK_MODALITIES = {"total": "CT", "total_mr": "MRI", "breasts": "CT", "heartchambers_highres": "CT"}

THRESHOLD_NAMES = {
    "high_uptake_region": "High-intensity region (threshold-based)",
    "volumetric_anatomy": "Threshold-segmented region",
    "tissue_volume": "Threshold-segmented region",
    "skull_bone": "High-density region (>300 HU)",
}


def threshold_display_name(identifier: str, calibrated_hu: bool) -> str | None:
    if identifier == "skull_bone" and not calibrated_hu:
        return THRESHOLD_NAMES["high_uptake_region"]
    return THRESHOLD_NAMES.get(identifier)


class SegmentationRequestError(ValueError):
    """Controlled preflight error safe to surface through the API."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


class SegmentationResultError(RuntimeError):
    """Controlled inference or label-integrity failure."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class Acquisition:
    modality: str
    intensity_unit: IntensityUnit
    synthetic_phantom: bool
    cardiac_short_axis: bool = False

    @property
    def calibrated_hu(self) -> bool:
        return self.intensity_unit == "HU"


def resolve_acquisition(case_dir: Path, report: CaseReport) -> Acquisition:
    """Read server-owned metadata. Legacy omissions are allowed, disagreements fail."""
    if report.geometry.status == "FAIL":
        raise SegmentationRequestError("Segmentation requires an accepted volumetric acquisition.")
    try:
        meta = json.loads((case_dir / "geometry_meta.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        meta = {}
    except (OSError, ValueError):
        raise SegmentationRequestError("Persisted acquisition metadata could not be read.") from None
    if not isinstance(meta, dict) or meta.get("status") == "FAIL":
        raise SegmentationRequestError("Segmentation requires valid persisted acquisition metadata.")

    known_modalities = set()
    for value in (report.scan.modality, meta.get("modality")):
        if value is None:
            continue
        if not isinstance(value, str):
            raise SegmentationRequestError("Invalid persisted scan modality.")
        canonical = canonical_dicom_modality(value)
        if canonical == "UNKNOWN":
            continue
        if canonical not in SUPPORTED_DICOM_STORAGE:
            raise SegmentationRequestError("Unsupported persisted scan modality.")
        known_modalities.add(canonical)
    if len(known_modalities) > 1:
        raise SegmentationRequestError("Conflicting persisted scan modality. Re-ingest the original series.")
    modality = next(iter(known_modalities), "UNKNOWN")

    units = set()
    for value in (report.scan.intensity_unit, meta.get("intensity_unit")):
        if value is not None:
            if value not in ("HU", "generic"):
                raise SegmentationRequestError("Invalid persisted intensity calibration.")
            units.add(value)
    if len(units) > 1 or ("HU" in units and modality != "CT"):
        raise SegmentationRequestError("Conflicting persisted intensity calibration. Re-ingest the original series.")
    return Acquisition(
        modality, "HU" if "HU" in units else "generic",
        meta.get("synthetic_phantom") is True, meta.get("cardiac_short_axis") is True,
    )


def has_hu_units(case_dir: Path, report: CaseReport) -> bool:
    """Report readers use generic units when persisted acquisition evidence is unusable."""
    try:
        return resolve_acquisition(case_dir, report).calibrated_hu
    except SegmentationRequestError:
        return False


def _license_configured() -> bool:
    # Reading the upstream config does not validate a credential over the network.
    from totalsegmentator.config import get_license_number

    try:
        key = get_license_number()
        return isinstance(key, str) and bool(key.strip())
    except (OSError, ValueError, TypeError):
        return False


def select_model_task(
    modality: str, fast: bool, task: str | None, roi_subset: list[str] | None
) -> tuple[str, dict[int, str]]:
    """Check SliceM's allowlist against the installed CLI registry and class maps."""
    if modality not in DEFAULT_TASKS:
        raise SegmentationRequestError("TotalSegmentator requires an identified CT or MRI modality.")
    chosen = DEFAULT_TASKS[modality] if task is None else task
    if not isinstance(chosen, str) or chosen not in TASK_MODALITIES:
        raise SegmentationRequestError("Unsupported TotalSegmentator task.")
    if TASK_MODALITIES[chosen] != modality:
        raise SegmentationRequestError("The selected TotalSegmentator task is incompatible with the scan modality.")

    try:
        from totalsegmentator.map_tasks_config import TASK_CONFIGS
        from totalsegmentator.registry import TASKS, get_task_classes, requires_license, task_modality
    except ImportError:
        raise SegmentationRequestError("The TotalSegmentator runtime is unavailable.", 503) from None
    if chosen not in TASKS or chosen not in TASK_CONFIGS:
        raise SegmentationRequestError("The selected TotalSegmentator task is unavailable in the installed runtime.", 503)
    if canonical_dicom_modality(task_modality(chosen)) != modality:
        raise SegmentationRequestError("The installed TotalSegmentator task modality could not be verified.", 503)
    modes = TASK_CONFIGS[chosen]
    if fast and (modes.get("disallow_fast") or "fast" not in modes.get("sub_modes", {})):
        raise SegmentationRequestError("The selected TotalSegmentator task does not support fast mode.")

    try:
        labels = get_task_classes(chosen)
    except KeyError:
        raise SegmentationRequestError("The selected TotalSegmentator task has no available class map.", 503) from None
    if not labels or any(not isinstance(i, int) or not 0 < i <= 65535 for i in labels):
        raise SegmentationRequestError("The selected TotalSegmentator task has an invalid class map.", 503)
    if roi_subset:
        if chosen not in DEFAULT_TASKS.values():
            raise SegmentationRequestError("ROI subsets are supported only for total and total_mr.")
        if any(not isinstance(name, str) or name not in labels.values() for name in roi_subset):
            raise SegmentationRequestError("The ROI subset contains a class unavailable for the selected task.")
    if requires_license(chosen) and not _license_configured():
        raise SegmentationRequestError("The selected TotalSegmentator task requires a license in the upstream configuration.", 503)
    return chosen, labels
