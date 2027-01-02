"""Segmentation execution and topology cleanup.

Supported engines:
- phantom_threshold: Deterministic HU/intensity thresholding for phantoms and unit testing.
- totalsegmentator_fast: Fast multi-organ deep CNN inference (TotalSegmentator).
- totalsegmentator_full: Full-resolution multi-organ deep CNN inference.
- nnunet_custom: Single-phase short-axis cardiac MRI with a local nnU-Net checkpoint.

Topology Cleanup:
- Connected-component analysis on discrete multi-label masks via SimpleITK.
- Removal of stray disconnected islands (< 1% of structure volume or < 20 voxels)
  while preserving thin walls and primary anatomical components.
- Flagging empty or fragmented structures (> 1 major component).
"""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk

from app import config
from app.core.cardiac import CARDIAC_ENGINE, CARDIAC_LABELS, PRETRAINED_MODEL, require_cardiac_model
from app.core.geometry import canonical_dicom_modality
from app.core.label_alignment import Grid, align_external_labels, align_nifti_labels, read_nifti_grid, validate_reference_grid
from app.core.segmentation_policy import (
    Acquisition,
    MODEL_ENGINES,
    THRESHOLD_ENGINES,
    VOLUMETRIC_FALLBACK,
    SegmentationRequestError,
    SegmentationResultError,
    resolve_acquisition,
    select_model_task,
    threshold_display_name,
)
from app.core.totalseg_worker import MISSING_WEIGHTS
from app.models.schemas import CaseReport, StageStatus, StructureReport

logger = logging.getLogger("slicem.segment")
_model_worker_lock = Lock()

CANONICAL_STRUCTURE_COLORS: List[str] = [
    "#38BDF8",  # 1. Sky blue
    "#34D399",  # 2. Emerald green
    "#F43F5E",  # 3. Rose red
    "#FBBF24",  # 4. Amber yellow
    "#A855F7",  # 5. Purple / violet
    "#EC4899",  # 6. Pink
    "#06B6D4",  # 7. Cyan
    "#F97316",  # 8. Orange
    "#84CC16",  # 9. Lime green
    "#6366F1",  # 10. Indigo
    "#14B8A6",  # 11. Teal
    "#E11D48",  # 12. Crimson
    "#3B82F6",  # 13. Blue
    "#10B981",  # 14. Mint green
    "#EAB308",  # 15. Warm yellow
    "#8B5CF6",  # 16. Violet
]

DEFAULT_STRUCTURE_COLORS: List[str] = CANONICAL_STRUCTURE_COLORS


def get_canonical_structure_color(label_id: int) -> str:
    """Return deterministic canonical hex color for an anatomical structure keyed by label_id."""
    lid = int(label_id)
    if lid <= 0:
        return CANONICAL_STRUCTURE_COLORS[0]
    return CANONICAL_STRUCTURE_COLORS[(lid - 1) % len(CANONICAL_STRUCTURE_COLORS)]



def cleanup_and_check_topology(
    label_img: sitk.Image,
    label_names: Dict[int, str],
    keep_single_largest: bool = False,
) -> Tuple[sitk.Image, Dict[int, Dict[str, Any]], List[str]]:
    """Clean up discrete label masks and audit topological connectivity.

    For each non-zero label:
    - Analyzes connected components.
    - Removes tiny stray noise islands (< 1% of total structure volume or < 20 voxels)
      while preserving the primary component and non-stray components.
    - When keep_single_largest=True (or for bone/skull structures), strictly preserves
      only the single largest connected component, eliminating detached fixtures like
      CT scanner headrests or table holders.
    - Flags empty structures or fragmented structures with > 1 disconnected component.

    Args:
        label_img: Discrete integer multi-label 3D SimpleITK image.
        label_names: Mapping of integer label ID to structure name.
        keep_single_largest: If True, keep only the largest connected component.

    Returns:
        Tuple of (cleaned_label_image, per_label_topology_meta, warnings_list).
    """
    arr = sitk.GetArrayViewFromImage(label_img)
    cleaned_arr = np.zeros(arr.shape, dtype=np.uint16)

    topology_meta: Dict[int, Dict[str, Any]] = {}
    warnings: List[str] = []

    for label_id, name in label_names.items():
        if label_id == 0:
            continue

        # Extract binary mask for this structure
        bin_img = sitk.Equal(label_img, int(label_id))

        # Initial component count
        cc_filter = sitk.ConnectedComponentImageFilter()
        cc_img = cc_filter.Execute(bin_img)
        init_components = int(cc_filter.GetObjectCount())

        if init_components == 0:
            warnings.append(f"Structure '{name}' (ID {label_id}) is empty.")
            topology_meta[label_id] = {
                "init_components": 0,
                "final_components": 0,
                "voxel_count": 0,
            }
            continue

        # Relabel sorted by object size (object 1 is largest)
        relabel = sitk.RelabelComponentImageFilter()
        relabel.SetSortByObjectSize(True)
        rel_img = relabel.Execute(cc_img)
        sizes = relabel.GetSizeOfObjectsInPixels()  # tuple of sizes

        total_voxels = sum(sizes)
        # Stray threshold: remove islands < 1% of structure volume or < 20 voxels
        stray_threshold = max(20, int(0.01 * total_voxels))

        # For ct_bone_threshold / skull segmentation or when keep_single_largest is True,
        # keep ONLY the single largest connected component (the skull/skeleton),
        # completely removing detached CT table/headrest fixtures.
        is_bone_mode = keep_single_largest or name.lower() in ("skull_bone", "ct_bone")

        # Keep primary component (index 1) always, and secondary components >= threshold (unless bone mode)
        kept_mask = sitk.Image(bin_img.GetSize(), sitk.sitkUInt8)
        kept_mask.CopyInformation(bin_img)
        for idx, sz in enumerate(sizes, 1):
            if idx == 1 or (not is_bone_mode and sz >= stray_threshold):
                comp = sitk.Equal(rel_img, idx)
                comp.CopyInformation(bin_img)
                kept_mask.CopyInformation(bin_img)
                kept_mask = sitk.Or(kept_mask, comp)

        # Re-verify component count after cleanup
        cc_after = sitk.ConnectedComponentImageFilter()
        kept_mask.CopyInformation(bin_img)
        cc_after.Execute(kept_mask)
        final_components = int(cc_after.GetObjectCount())

        if final_components > 1:
            warnings.append(
                f"Structure '{name}' (ID {label_id}) is fragmented "
                f"({final_components} disconnected components remaining after cleanup)."
            )

        kept_arr = sitk.GetArrayViewFromImage(kept_mask)
        cleaned_arr[kept_arr > 0] = label_id

        topology_meta[label_id] = {
            "init_components": init_components,
            "final_components": final_components,
            "voxel_count": int(np.sum(kept_arr > 0)),
        }

    cleaned_label_img = sitk.GetImageFromArray(cleaned_arr)
    cleaned_label_img.CopyInformation(label_img)

    return cleaned_label_img, topology_meta, warnings


def _segment_phantom_threshold(
    volume_img: sitk.Image,
    acquisition: Acquisition,
) -> Tuple[sitk.Image, Dict[int, str]]:
    """Segment synthetic phantom or clinical foreground structures via deterministic HU/intensity thresholding."""
    vol_arr = sitk.GetArrayViewFromImage(volume_img)

    if acquisition.calibrated_hu:
        # Phantom sphere / soft tissue foreground is > -200 HU, background air is -1000 HU
        mask = vol_arr > -200.0
    else:
        v_min, v_max = float(np.min(vol_arr)), float(np.max(vol_arr))
        mask = vol_arr > (v_min + 0.25 * (v_max - v_min))

    label_arr = np.zeros(vol_arr.shape, dtype=np.uint16)
    label_arr[mask] = 1

    label_img = sitk.GetImageFromArray(label_arr)
    label_img.CopyInformation(volume_img)
    label_name = "phantom_sphere" if acquisition.synthetic_phantom else "tissue_volume"
    label_names = {1: label_name}

    return label_img, label_names


def _segment_ct_bone_threshold(
    volume_img: sitk.Image,
) -> Tuple[sitk.Image, Dict[int, str]]:
    """Select voxels above 300 HU for subsequent largest-component cleanup."""
    vol_arr = sitk.GetArrayViewFromImage(volume_img)
    mask = vol_arr > 300.0

    label_arr = np.zeros(vol_arr.shape, dtype=np.uint16)
    label_arr[mask] = 1

    label_img = sitk.GetImageFromArray(label_arr)
    label_img.CopyInformation(volume_img)
    label_names = {1: "skull_bone"}

    return label_img, label_names


def _segment_intensity_otsu(
    volume_img: sitk.Image,
    modality: str,
) -> Tuple[sitk.Image, Dict[int, str]]:
    """Select a high-intensity region using Otsu or a relative threshold."""
    vol_arr = sitk.GetArrayViewFromImage(volume_img)
    mask_arr = None

    try:
        otsu_filter = sitk.OtsuThresholdImageFilter()
        otsu_filter.SetInsideValue(0)
        otsu_filter.SetOutsideValue(1)
        mask_img = otsu_filter.Execute(volume_img)
        candidate_arr = sitk.GetArrayViewFromImage(mask_img)
        fg_count = int(np.sum(candidate_arr > 0))
        total_count = candidate_arr.size
        if 20 <= fg_count <= 0.95 * total_count:
            mask_arr = candidate_arr
    except Exception as exc:
        logger.warning("SimpleITK Otsu threshold failed (%s); using relative threshold.", type(exc).__name__)

    if mask_arr is None:
        p85 = float(np.percentile(vol_arr, 85.0))
        p99 = float(np.percentile(vol_arr, 99.0))
        if p99 > p85:
            mask_arr = (vol_arr >= p85).astype(np.uint8)
        else:
            v_min, v_max = float(np.min(vol_arr)), float(np.max(vol_arr))
            if v_max > v_min:
                mask_arr = (vol_arr > (v_min + 0.5 * (v_max - v_min))).astype(np.uint8)
            else:
                mask_arr = np.zeros(vol_arr.shape, dtype=np.uint8)

    label_arr = np.zeros(vol_arr.shape, dtype=np.uint16)
    label_arr[mask_arr > 0] = 1

    label_img = sitk.GetImageFromArray(label_arr)
    label_img.CopyInformation(volume_img)

    if modality in ("PT", "NM"):
        struct_name = "high_uptake_region"
    else:
        struct_name = "volumetric_anatomy"

    label_names = {1: struct_name}
    return label_img, label_names


def _select_model_device() -> str:
    if os.getenv("SPACE_ID"):
        return "cpu"
    try:
        import torch

        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "gpu"
    except ImportError:
        pass
    return "cpu"


def _segment_totalsegmentator(
    volume_path: Path,
    modality: str,
    fast: bool,
    roi_subset: Optional[List[str]] = None,
    job_callback: Optional[Callable[[int, str], None]] = None,
    task: Optional[str] = None,
    *,
    model_task: Optional[Tuple[str, Dict[int, str]]] = None,
    reference: Optional[sitk.Image] = None,
    reference_grid: Optional[Grid] = None,
    device_warnings: list[str] | None = None,
) -> Tuple[sitk.Image, Dict[int, str], str]:
    """Execute the validated task and accept only aligned, discrete model output."""
    chosen_task, task_map = model_task or select_model_task(
        canonical_dicom_modality(modality), fast, task, roi_subset
    )
    base_cmd = [sys.executable, "-B", str(Path(__file__).with_name("totalseg_worker.py"))]

    env = os.environ.copy()
    env.update({
        "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "TOTALSEG_DISABLE_STATS": "1",
    })
    device = _select_model_device()
    mode = "fast" if fast else "full"

    # A second model process can exhaust unified memory even when one fits.
    with _model_worker_lock, TemporaryDirectory(prefix=".totalseg-", dir=volume_path.parent) as output_dir:
        out_path = Path(output_dir) / "labels.nii.gz"

        def predict(dev: str) -> subprocess.CompletedProcess:
            cmd = base_cmd + [
                "-i", str(volume_path), "-o", str(out_path), "--ml", "-ta", chosen_task,
                "--device", dev, "--nr_thr_resamp", "1", "--nr_thr_saving", "1",
            ]
            if fast:
                cmd.append("--fast")
            if roi_subset:
                cmd.extend(["-rs", *roi_subset])
            try:
                return subprocess.run(cmd, capture_output=True, text=True, env=env)
            except OSError:
                raise SegmentationResultError("The TotalSegmentator runtime could not be started.", 503) from None

        if job_callback:
            job_callback(35, f"Running TotalSegmentator ({mode}, device={device})...")
        proc = predict(device)
        if proc.returncode not in (0, MISSING_WEIGHTS) and device == "mps":
            logger.warning("TotalSegmentator MPS execution failed (code %d); retrying on CPU.", proc.returncode)
            if device_warnings is not None:
                device_warnings.append("MPS inference failed. This result was computed on CPU.")
            device = "cpu"
            out_path.unlink(missing_ok=True)
            if job_callback:
                job_callback(40, f"Retrying TotalSegmentator on CPU ({mode})...")
            proc = predict(device)
        if proc.returncode == MISSING_WEIGHTS:
            raise SegmentationResultError("The requested TotalSegmentator weights are not installed. Downloads are disabled.", 503)
        if proc.returncode != 0:
            raise SegmentationResultError(f"TotalSegmentator failed (code {proc.returncode}).")
        if not out_path.is_file():
            raise SegmentationResultError("Invalid external output: TotalSegmentator returned no label file.")

        if reference is None:
            reference = sitk.ReadImage(str(volume_path))
        if reference_grid is None:
            reference_grid = validate_reference_grid(volume_path, reference)
        labels = align_external_labels(out_path, reference, reference_grid, task_map)

    present = np.unique(sitk.GetArrayViewFromImage(labels))
    selected = set(roi_subset) if roi_subset else set(task_map.values())
    names = {int(i): task_map[i] for i in present if i and task_map[i] in selected}
    return labels, names, device


def _segment_cardiac(
    volume_path: Path, model_path: Path, reference: sitk.Image, reference_grid: Grid,
    job_callback: Optional[Callable[[int, str], None]], device_warnings: list[str],
) -> tuple[sitk.Image, str, float | None]:
    device = "mps" if _select_model_device() == "mps" else "cpu"
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    with _model_worker_lock, TemporaryDirectory(prefix=".cardiac-", dir=volume_path.parent) as output_dir:
        out_path = Path(output_dir) / "labels.nii.gz"
        command = [
            sys.executable, "-B", "-m", "app.core.cardiac_worker", "--model", str(model_path),
            "--input", str(volume_path), "--output", str(Path(output_dir) / "labels"),
        ]

        def predict(selected_device: str) -> subprocess.CompletedProcess:
            try:
                return subprocess.run(
                    [*command, "--device", selected_device], cwd=config.BACKEND_DIR,
                    capture_output=True, text=True, env=env,
                )
            except OSError:
                raise SegmentationResultError("The cardiac nnU-Net worker could not be started.", 503) from None

        if job_callback:
            job_callback(35, f"Running cardiac nnU-Net ({device})...")
        proc = predict(device)
        if proc.returncode != 0 and device == "mps":
            logger.warning("Cardiac nnU-Net MPS inference failed (code %d), retrying on CPU.", proc.returncode)
            device = "cpu"
            out_path.unlink(missing_ok=True)
            if job_callback:
                job_callback(40, "Retrying cardiac nnU-Net on CPU...")
            proc = predict(device)
            device_warnings.append("MPS inference failed. This result was computed on CPU.")
        if proc.returncode != 0:
            raise SegmentationResultError(f"Cardiac nnU-Net inference failed (code {proc.returncode}).")
        try:
            telemetry = json.loads(proc.stdout.splitlines()[-1])
            if telemetry["device"] != device:
                raise ValueError("Device mismatch")
            peak_mps = telemetry["sampled_mps_driver_mib"]
        except (ValueError, IndexError, KeyError, TypeError):
            raise SegmentationResultError("The cardiac nnU-Net inference device could not be verified.") from None
        labels, _ = align_nifti_labels(
            out_path, reference, reference_grid, class_map=CARDIAC_LABELS, allow_resampling=False,
        )
    return labels, device, peak_mps


@dataclass(frozen=True)
class SegmentationPlan:
    volume_path: Path
    report: CaseReport
    acquisition: Acquisition
    requested_engine: str
    engine: str
    roi_subset: Optional[List[str]]
    model_task: Optional[Tuple[str, Dict[int, str]]]
    fallback_reason: Optional[str]
    cardiac_model_path: Path | None = None


def prepare_segmentation(
    case_dir: Path,
    engine: str,
    roi_subset: Optional[List[str]] = None,
    task: Optional[str] = None,
    *,
    report: Optional[CaseReport] = None,
    cardiac_model: str | None = None,
) -> SegmentationPlan:
    """Resolve server-owned acquisition metadata and validate the request once."""
    if report is None:
        try:
            report = CaseReport.model_validate_json((case_dir / "report.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SegmentationRequestError("Case report is unavailable.", 404) from None
        except (OSError, ValueError):
            raise SegmentationRequestError("Persisted case report is invalid.") from None

    acquisition = resolve_acquisition(case_dir, report)
    requested_engine = engine
    model_task = None
    fallback_reason = None
    model_path = None
    if cardiac_model is not None and engine != CARDIAC_ENGINE:
        raise SegmentationRequestError("A cardiac model can only be selected with the cardiac nnU-Net engine.")
    if engine == CARDIAC_ENGINE:
        if task is not None or roi_subset:
            raise SegmentationRequestError("The cardiac model segments all three cardiac structures together.")
        model_id = PRETRAINED_MODEL if cardiac_model is None else cardiac_model
        model_path = require_cardiac_model(acquisition, model_id)
        model_task = (model_id, CARDIAC_LABELS)
    elif engine in MODEL_ENGINES:
        if acquisition.modality in VOLUMETRIC_FALLBACK and task is None and not roi_subset:
            engine = "intensity_otsu"
            fallback_reason = (
                f"TotalSegmentator supports CT/MRI only (detected {acquisition.modality}); "
                "routed to adaptive Otsu volumetric fallback"
            )
        else:
            if acquisition.modality == "CT" and not acquisition.calibrated_hu:
                raise SegmentationRequestError("CT anatomical segmentation requires verified HU calibration.")
            model_task = select_model_task(
                acquisition.modality, engine == "totalsegmentator_fast", task, roi_subset
            )
    elif engine in THRESHOLD_ENGINES:
        if task is not None or roi_subset:
            raise SegmentationRequestError("TotalSegmentator task and ROI overrides require a compatible model engine.")
        if engine == "ct_bone_threshold" and not acquisition.calibrated_hu:
            raise SegmentationRequestError("The density threshold requires CT with verified HU calibration.")
    else:
        raise SegmentationRequestError("Unsupported segmentation engine.")

    vol_path = case_dir / "volume_corrected.nii.gz"
    if not vol_path.is_file():
        vol_path = case_dir / "volume_iso.nii.gz"
    if not vol_path.is_file():
        raise SegmentationRequestError("Segmentation requires a corrected or isotropic volume. Run Correct first.")
    if engine == CARDIAC_ENGINE:
        try:
            read_nifti_grid(vol_path)
        except SegmentationResultError:
            raise SegmentationRequestError("Cardiac segmentation requires a valid 3D patient-space volume.") from None
    return SegmentationPlan(
        vol_path, report, acquisition, requested_engine, engine, roi_subset, model_task, fallback_reason, model_path,
    )


def run_segmentation(
    case_dir: Path,
    engine: str = "phantom_threshold",
    roi_subset: Optional[List[str]] = None,
    job_callback: Optional[Callable[[int, str], None]] = None,
    task: Optional[str] = None,
) -> CaseReport:
    """Validate and run segmentation for a persisted case."""
    return execute_segmentation(prepare_segmentation(case_dir, engine, roi_subset, task), job_callback)


def execute_segmentation(
    plan: SegmentationPlan, job_callback: Optional[Callable[[int, str], None]] = None
) -> CaseReport:
    """Produce and verify segmentation results before publishing artifacts."""
    acquisition = plan.acquisition
    report = plan.report
    engine = plan.engine
    vol_path = plan.volume_path
    case_dir = vol_path.parent
    t0 = time.time()
    if job_callback:
        job_callback(10, "Loading corrected volume...")
    try:
        volume_img = sitk.ReadImage(str(vol_path))
    except RuntimeError:
        raise SegmentationRequestError("The corrected volume could not be read.") from None
    if volume_img.GetDimension() != 3 or volume_img.GetNumberOfComponentsPerPixel() != 1:
        raise SegmentationRequestError("Segmentation requires a scalar 3D corrected volume.")
    try:
        reference_grid = validate_reference_grid(vol_path, volume_img)
    except SegmentationResultError:
        raise SegmentationRequestError("The corrected volume lacks a valid patient-space grid. Run Correct again.") from None
    vol_arr = sitk.GetArrayViewFromImage(volume_img)
    if vol_arr.dtype.kind not in "iuf" or not np.isfinite(vol_arr).all():
        raise SegmentationRequestError("The corrected volume must contain real, finite intensities.")

    if job_callback:
        job_callback(30, f"Executing segmentation engine '{engine}'...")
    actual_device = "cpu"
    peak_mps = None
    device_warnings = []
    if engine == "phantom_threshold":
        raw_label_img, label_names = _segment_phantom_threshold(volume_img, acquisition)
    elif engine == "ct_bone_threshold":
        raw_label_img, label_names = _segment_ct_bone_threshold(volume_img)
    elif engine == "intensity_otsu":
        raw_label_img, label_names = _segment_intensity_otsu(volume_img, acquisition.modality)
    elif engine == CARDIAC_ENGINE:
        if config.public_demo() or plan.cardiac_model_path is None:
            raise SegmentationRequestError("Cardiac segmentation requires an installed model in a private workspace.", 403)
        raw_label_img, actual_device, peak_mps = _segment_cardiac(
            vol_path, plan.cardiac_model_path, volume_img, reference_grid, job_callback, device_warnings,
        )
        label_names = CARDIAC_LABELS
    else:
        raw_label_img, label_names, actual_device = _segment_totalsegmentator(
            volume_path=vol_path,
            modality=acquisition.modality,
            fast=engine == "totalsegmentator_fast",
            roi_subset=plan.roi_subset,
            job_callback=job_callback,
            model_task=plan.model_task,
            reference=volume_img,
            reference_grid=reference_grid,
            device_warnings=device_warnings,
        )

    # 3. Topological cleanup & component integrity audit
    if job_callback:
        job_callback(65, "Performing topological cleanup and disconnected island removal...")

    display_names = {
        i: threshold_display_name(name, acquisition.calibrated_hu)
        for i, name in label_names.items()
    } if engine in THRESHOLD_ENGINES else {}
    cleaned_label_img, topology_meta, topology_warnings = cleanup_and_check_topology(
        raw_label_img,
        {i: display_names.get(i) or name for i, name in label_names.items()},
        keep_single_largest=(engine == "ct_bone_threshold"),
    )

    if job_callback:
        job_callback(85, "Calculating region volumes and intensity statistics...")

    spacing = cleaned_label_img.GetSpacing()
    voxel_volume_mm3 = float(spacing[0] * spacing[1] * spacing[2])

    lbl_arr = sitk.GetArrayViewFromImage(cleaned_label_img)

    structures: List[StructureReport] = []
    labels_meta_entries: List[Dict[str, Any]] = []

    for label_id, name in label_names.items():
        mask = lbl_arr == label_id
        voxel_count = int(np.sum(mask))
        if voxel_count == 0:
            continue
        volume_mm3 = float(voxel_count * voxel_volume_mm3)
        voxel_intensities = vol_arr[mask]
        mean_intensity = float(np.mean(voxel_intensities, dtype=np.float64))
        std_intensity = float(np.std(voxel_intensities, dtype=np.float64))

        color = get_canonical_structure_color(label_id)
        comp_count = max(1, topology_meta.get(label_id, {}).get("final_components", 1))

        from app.core.analytics import compute_tissue_composition
        tissue_comp = compute_tissue_composition(voxel_intensities) if acquisition.calibrated_hu else None
        display_name = display_names.get(label_id)

        struct_report = StructureReport(
            id=int(label_id),
            name=name,
            display_name=display_name,
            color=color,
            volume_mm3=round(volume_mm3, 2),
            voxel_volume_mm3=round(volume_mm3, 2),
            surface_area_mm2=None,
            mean_thickness_mm=None,
            intensity_mean=round(mean_intensity, 2),
            intensity_std=round(std_intensity, 2),
            watertight=False,
            manifold=False,
            vertex_count=0,
            face_count=0,
            topology_components=comp_count,
            mesh_files={},
            sphericity=None,
            tissue_composition=tissue_comp,
        )
        structures.append(struct_report)

        labels_meta_entries.append({
            "id": int(label_id),
            "name": name,
            "display_name": display_name,
            "color": color,
            "voxel_count": voxel_count,
            "volume_mm3": round(volume_mm3, 2),
            "topology_components": comp_count,
            "tissue_composition": tissue_comp,
            "warnings": [w for w in topology_warnings if f"'{display_name or name}'" in w],
        })

    if not structures:
        raise SegmentationResultError("Segmentation found no foreground structures.", 422)

    labels_meta_payload: Dict[str, Any] = {
        "engine": engine,
        "requested_engine": plan.requested_engine,
        "task": plan.model_task[0] if plan.model_task else None,
        "device": actual_device,
        "device_used": actual_device,
        "structures": labels_meta_entries,
    }
    if plan.fallback_reason:
        labels_meta_payload["fallback_reason"] = plan.fallback_reason

    runtime_sec = round(time.time() - t0, 3)

    stage_status: StageStatus = "WARN" if topology_warnings else "PASS"
    report.scan.modality = acquisition.modality
    report.scan.intensity_unit = acquisition.intensity_unit
    report.segmentation.status = stage_status
    report.segmentation.model_used = engine
    report.segmentation.requested_engine = plan.requested_engine if plan.fallback_reason else None
    report.segmentation.task = plan.model_task[0] if plan.model_task else None
    report.segmentation.fallback_reason = plan.fallback_reason
    report.segmentation.runtime_sec = runtime_sec
    report.segmentation.peak_vram_mb = peak_mps
    report.segmentation.device = actual_device
    report.segmentation.device_used = actual_device
    report.segmentation.warnings = topology_warnings + device_warnings
    report.structures = structures
    report.stage_timings_sec["segment"] = runtime_sec

    # Update overall case status
    if any(s.status == "FAIL" for s in [report.geometry, report.motion, report.segmentation]):
        report.status = "fail"
    elif any(s.status == "WARN" for s in [report.geometry, report.motion, report.segmentation]):
        report.status = "warn"
    else:
        report.status = "pass"

    report_json = report.model_dump_json(indent=2)
    sitk.WriteImage(cleaned_label_img, str(case_dir / "labels.nii.gz"))
    (case_dir / "labels_meta.json").write_text(json.dumps(labels_meta_payload, indent=2), encoding="utf-8")
    (case_dir / "report.json").write_text(report_json, encoding="utf-8")

    if job_callback:
        job_callback(100, "Segmentation complete.")

    return report
