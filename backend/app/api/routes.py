"""API routes for health check, phantom generation, series upload, geometry correction, and case management."""

from dataclasses import replace
from datetime import datetime
import io
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
import zipfile

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.routing import APIRoute
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
import SimpleITK as sitk

from app import config
from app.core.cardiac import CARDIAC_ENGINE, CARDIAC_MODELS
from app.core.analytics import compute_structure_analytics
from app.core.case_storage import (
    CORRECTED, JOB, JOURNAL, MESHED, REPORT, SEGMENTED, CaseBusy, lock_case, publish_case, stage_case, write_job,
)
from app.core.geometry import (
    DicomIngestionError,
    analyze_dicom_series,
    correct_volume_geometry,
    is_ignored_dicom_candidate,
)
from app.core.mesh import MeshProfile, generate_structure_meshes
from app.core.motion import correct_slice_motion, inject_slice_motion
from app.core.phantoms import generate_sphere_phantom
from app.core.segment import (
    DEFAULT_STRUCTURE_COLORS,
    SegmentationPlan,
    execute_segmentation,
    get_canonical_structure_color,
    prepare_segmentation,
    run_segmentation,
)
from app.core.segmentation_policy import (
    THRESHOLD_ENGINES,
    SegmentationRequestError,
    SegmentationResultError,
    resolve_acquisition,
    threshold_display_name,
)
from app.models.schemas import CaseReport, HealthResponse
from app.validation.benchmark_storage import RUN_ID, benchmark_directory, read_summary

logger = logging.getLogger("slicem.api")

CASE_ID = re.compile(r"[a-zA-Z0-9_-]{1,100}")
ACQUISITION = ("geometry_meta.json", REPORT)
UPLOAD_LIMIT = 256 * 1024**2
EXTRACTED_LIMIT = 768 * 1024**2
MAX_UPLOAD_ENTRIES = 4096


def _case_visible(case_dir: Path) -> bool:
    if not case_dir.is_dir() or case_dir.is_symlink() or not CASE_ID.fullmatch(case_dir.name):
        return False
    if not config.public_demo():
        return True
    try:
        meta = json.loads((case_dir / "geometry_meta.json").read_text(encoding="utf-8"))
        return meta.get("synthetic_phantom") is True
    except (AttributeError, OSError, ValueError):
        return False


def _case_lock(case_dir: Path, exclusive: bool):
    try:
        return lock_case(case_dir, exclusive=exclusive)
    except CaseBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class CaseRoute(APIRoute):
    def get_route_handler(self):
        base_handler = super().get_route_handler()

        async def handle(request):
            case_id = request.path_params.get("case_id")
            if self.name == "upload_dicom_series":
                if config.public_demo():
                    raise HTTPException(status_code=403, detail="DICOM uploads require a private backend. Public demos use synthetic cases.")
                length = request.headers.get("content-length")
                if length and length.isdecimal() and int(length) > UPLOAD_LIMIT + 1024**2:
                    raise HTTPException(status_code=413, detail="The DICOM upload exceeds the size limit.")
                received = 0
                receive = request.receive

                async def bounded_receive():
                    nonlocal received
                    message = await receive()
                    received += len(message.get("body", b""))
                    if received > UPLOAD_LIMIT + 1024**2:
                        raise HTTPException(status_code=413, detail="The DICOM upload exceeds the size limit.")
                    return message

                request = Request(request.scope, receive=bounded_receive)
            if case_id is None:
                return await base_handler(request)
            case = config.WORKSPACE_DIR / case_id
            if not CASE_ID.fullmatch(case_id) or not _case_visible(case):
                raise HTTPException(status_code=404, detail="Case not found.")
            if self.name in {"start_segmentation", "get_segmentation_status"}:
                return await base_handler(request)
            # In-memory responses finish reading before this lock is released.
            with _case_lock(case, exclusive=request.method == "POST"):
                return await base_handler(request)

        return handle


router = APIRouter(tags=["cases"], route_class=CaseRoute)


def _present_case_report(case_dir: Path, report: CaseReport) -> CaseReport:
    """Apply unit and naming policy to legacy reports in memory."""
    calibrated_hu = False
    if report.geometry.status != "FAIL":
        try:
            acquisition = resolve_acquisition(case_dir, report)
        except SegmentationRequestError:
            report.scan.intensity_unit = "generic"
        else:
            report.scan.modality = acquisition.modality
            report.scan.intensity_unit = acquisition.intensity_unit
            calibrated_hu = acquisition.calibrated_hu
    for structure in report.structures:
        if report.segmentation.model_used in THRESHOLD_ENGINES:
            structure.display_name = threshold_display_name(structure.name, calibrated_hu)
        if not calibrated_hu:
            structure.tissue_composition = None
    return report


class PhantomGenerateRequest(BaseModel):
    """Configuration payload for synthetic CT sphere phantom generation."""

    shuffle_filenames: bool = Field(default=True, description="Scramble filenames and InstanceNumbers")
    gantry_tilt_deg: float = Field(default=0.0, description="Injected gantry tilt angle in degrees")
    declared_thickness_mm: Optional[float] = Field(
        default=None,
        description="Simulated wrong SliceThickness header value (vs true 2.0mm IPP spacing)",
    )
    drop_slice_index: Optional[int] = Field(
        default=None,
        description="Index of slice to drop for gap detection testing",
    )


class CorrectionRequest(BaseModel):
    """Request payload for Stop 3 volume geometry deskew and motion correction."""

    isotropic_spacing_mm: float = Field(default=1.0, ge=0.1, le=5.0, description="Target isotropic voxel dimension in mm")
    apply_motion_correction: bool = Field(default=True, description="Whether to execute 2D rigid slice registration")
    simulate_motion_mm: float = Field(default=0.0, ge=0.0, le=15.0, description="Injected random in-plane shift in mm (0 for none)")


class SegmentRequest(BaseModel):
    """Request payload for Stop 4 anatomical segmentation."""

    model_config = ConfigDict(extra="forbid")

    engine: str = Field(default="phantom_threshold", description="Segmentation engine name (phantom_threshold, ct_bone_threshold, totalsegmentator_fast, totalsegmentator_full, nnunet_custom, intensity_otsu)")
    roi_subset: Optional[List[str]] = Field(default=None, description="Optional ROI structure subset")
    sync: bool = Field(default=False, description="Whether to run synchronously instead of background task")
    task: Optional[str] = Field(default=None, description="Optional TotalSegmentator task override (e.g. total, total_mr, breasts, heartchambers_highres)")
    cardiac_model: Optional[str] = Field(default=None, description="Installed cardiac checkpoint ID for nnunet_custom")


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return backend service health status."""
    return HealthResponse(status="ok", service="slicem-backend", version="0.1.0")


@router.get("/capabilities")
def get_capabilities() -> dict[str, bool]:
    return {"accepts_dicom_uploads": not config.public_demo()}


@router.get("/cases", response_model=List[CaseReport])
def list_cases() -> List[CaseReport]:
    """Scan workspace/ and return all valid CaseReport objects.
    Each case lives in workspace/{case_id}/report.json.
    """
    workspace = config.WORKSPACE_DIR
    config.ensure_workspace()
    valid_cases: List[CaseReport] = []

    if not workspace.exists():
        return valid_cases

    for item in sorted(workspace.iterdir()):
        if _case_visible(item) and not (item / JOURNAL).exists():
            report_file = item / "report.json"
            if report_file.is_file():
                try:
                    with open(report_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    valid_cases.append(_present_case_report(item, CaseReport.model_validate(data)))
                except Exception:
                    # Ignore invalid/corrupt case directories during scanning
                    continue

    return valid_cases


@router.post("/cases/phantom", response_model=CaseReport)
def create_phantom_case(req: PhantomGenerateRequest) -> CaseReport:
    """Generate a synthetic multi-slice CT phantom and execute Phase 1 geometry verification."""
    workspace = config.WORKSPACE_DIR
    config.ensure_workspace()

    case_id = f"PHANTOM-{uuid.uuid4().hex.upper()}"
    case_dir = workspace / case_id
    raw_dicom_dir = case_dir / "raw_dicom"
    raw_dicom_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate multi-slice synthetic DICOM volume
    generate_sphere_phantom(
        output_dir=raw_dicom_dir,
        matrix_size=(60, 128, 128),
        pixel_spacing_mm=(1.0, 1.0),
        slice_spacing_mm=2.0,
        radius_mm=30.0,
        sphere_hu=400.0,
        background_hu=-1000.0,
        shuffle_filenames=req.shuffle_filenames,
        gantry_tilt_deg=req.gantry_tilt_deg,
        declared_thickness_mm=req.declared_thickness_mm,
        drop_slice_index=req.drop_slice_index,
    )

    # 2. Run spatial geometry analysis and construct volume
    report = analyze_dicom_series(
        dicom_dir=raw_dicom_dir,
        case_dir=case_dir,
        case_id=case_id,
        synthetic_phantom=True,
    )

    return report


def _copy_upload(source, path: Path, remaining: int) -> int:
    with path.open("wb") as destination:
        while chunk := source.read(1024**2):
            remaining -= len(chunk)
            if remaining < 0:
                raise HTTPException(status_code=413, detail="The extracted DICOM upload exceeds the size limit.")
            destination.write(chunk)
    return remaining


@router.post("/cases/upload", response_model=CaseReport)
def upload_dicom_series(files: List[UploadFile] = File(...)) -> CaseReport:
    """Stage bounded DICOM input using generated filenames."""
    if config.public_demo():
        raise HTTPException(status_code=403, detail="DICOM uploads require a private backend.")
    if len(files) > MAX_UPLOAD_ENTRIES or sum(file.size or 0 for file in files) > UPLOAD_LIMIT:
        raise HTTPException(status_code=413, detail="The DICOM upload exceeds its size or file-count limit.")
    workspace = config.ensure_workspace()
    case_id = f"UPLOAD-{uuid.uuid4().hex.upper()}"

    try:
        with TemporaryDirectory(dir=workspace, prefix=".upload-") as temporary:
            case_dir = Path(temporary) / case_id
            raw = case_dir / "raw_dicom"
            raw.mkdir(parents=True)
            remaining = EXTRACTED_LIMIT
            entries = len(files)
            for number, uploaded in enumerate(files):
                filename = uploaded.filename or "unknown.dcm"
                if filename.lower().endswith(".zip"):
                    with zipfile.ZipFile(uploaded.file) as archive:
                        members = archive.infolist()
                        entries += len(members)
                        if entries > MAX_UPLOAD_ENTRIES or sum(m.file_size for m in members) > remaining:
                            raise HTTPException(status_code=413, detail="The archive exceeds its expanded size or entry limit.")
                        for index, member in enumerate(members):
                            if member.is_dir() or is_ignored_dicom_candidate(member.filename):
                                continue
                            with archive.open(member) as source:
                                remaining = _copy_upload(source, raw / f"{number:04d}_{index:04d}.dcm", remaining)
                elif not is_ignored_dicom_candidate(filename):
                    remaining = _copy_upload(uploaded.file, raw / f"{number:04d}.dcm", remaining)

            report = analyze_dicom_series(raw, case_dir, case_id)
            case_dir.rename(workspace / case_id)
            return report
    except HTTPException:
        raise
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        logger.warning("DICOM upload could not be processed (%s).", type(exc).__name__)
        raise HTTPException(status_code=422, detail="Could not process the uploaded DICOM files.") from exc


def _require_accepted_ingestion(case_id: str) -> CaseReport:
    report = _read_case_report(case_id)
    if report.geometry.status == "FAIL":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="DICOM ingestion failed for this case. Review its geometry warnings and upload a valid series.",
        )
    return report


@router.post("/cases/{case_id}/correct", response_model=CaseReport)
def run_correction(case_id: str, req: CorrectionRequest) -> CaseReport:
    """Run Phase 2 tilt deskew, isotropic resampling, and slice-to-slice motion correction."""
    case = config.WORKSPACE_DIR / case_id
    case_report = _require_accepted_ingestion(case_id)
    with stage_case(case, ("volume_raw.npy", *ACQUISITION)) as stage:
        report = _correct_case(stage, case_report, req)
        publish_case(case, stage, (*CORRECTED, REPORT), (*SEGMENTED, *MESHED, JOB))
        return report


def _correct_case(case_dir: Path, case_report: CaseReport, req: CorrectionRequest) -> CaseReport:
    time_start = time.perf_counter()
    report_file = case_dir / REPORT

    # 1. Tilt Deskew & Isotropic Resampling
    try:
        iso_img, geom_corr_meta = correct_volume_geometry(
            case_dir=case_dir,
            isotropic_spacing_mm=req.isotropic_spacing_mm,
        )
    except DicomIngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Tilt deskew or isotropic resampling failed.",
        ) from exc

    # 2. Optional simulated motion injection (for demonstration/testing)
    known_shifts: Optional[List[float]] = None
    injected_offsets: list[tuple[float, float]] = []
    target_img = iso_img

    if req.simulate_motion_mm > 0.0:
        target_img, known_shifts = inject_slice_motion(
            img=iso_img,
            max_shift_mm=req.simulate_motion_mm,
            calibrated_hu=geom_corr_meta["calibrated_hu"],
            injected_offsets_xy_mm=injected_offsets,
        )

    # 3. Slice-by-slice Motion Registration
    if req.apply_motion_correction:
        corrected_img, motion_metrics = correct_slice_motion(
            img=target_img,
            known_initial_shifts_mm=known_shifts,
            case_dir=case_dir,
            calibrated_hu=geom_corr_meta["calibrated_hu"],
            injected_offsets_xy_mm=injected_offsets or None,
        )
    else:
        # If motion correction is disabled, save isotropic image directly as volume_corrected
        corrected_path = case_dir / "volume_corrected.nii.gz"
        sitk.WriteImage(target_img, str(corrected_path))
        num_slices = target_img.GetSize()[2]
        motion_metrics = {
            "applied": False,
            "per_slice_initial_shift_mm": known_shifts or [0.0] * num_slices,
            "per_slice_residual_shift_mm": known_shifts or [],
            "max_residual_shift_mm": max(known_shifts) if known_shifts else None,
            "residual_metric": "synthetic_vector_error" if known_shifts else None,
            "flagged": bool(known_shifts and max(known_shifts) > min(target_img.GetSpacing()[:2])),
            "status": "WARN" if known_shifts and max(known_shifts) > min(target_img.GetSpacing()[:2]) else "PASS",
        }

    elapsed_sec = round(time.perf_counter() - time_start, 3)

    # 4. Update CaseReport
    case_report.geometry.isotropic_spacing_mm = req.isotropic_spacing_mm
    case_report.motion = type(case_report.motion).model_validate(motion_metrics)
    case_report.stage_timings_sec["correct"] = elapsed_sec

    # Update overall status
    case_report.status = "warn" if "WARN" in (case_report.geometry.status, case_report.motion.status) else "pass"

    # Derived artifacts are invalidated when the new corrected grid is published.
    case_report.segmentation = type(case_report.segmentation)(status="PENDING")
    case_report.structures = []
    for key in ("segment", "mesh_and_analytics"):
        case_report.stage_timings_sec.pop(key, None)

    # Persist updated report.json
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(case_report.model_dump_json(indent=2))

    return case_report


@router.get("/cases/{case_id}", response_model=CaseReport)
@router.get("/cases/{case_id}/report", response_model=CaseReport)
def get_case(case_id: str, response: Response, download: bool = False) -> CaseReport:
    """Fetch an individual case report by ID."""
    if download:
        response.headers["Content-Disposition"] = f'attachment; filename="{case_id}_report.json"'
    return _present_case_report(config.WORKSPACE_DIR / case_id, _read_case_report(case_id))


def _read_case_report(case_id: str) -> CaseReport:
    workspace = config.WORKSPACE_DIR
    config.ensure_workspace()
    report_file = workspace / case_id / "report.json"

    if not report_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found in workspace",
        )

    try:
        with open(report_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return CaseReport.model_validate(data)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Persisted case report is invalid.",
        ) from exc


@router.api_route("/cases/{case_id}/preview/{slice_idx}", methods=["GET", "HEAD"])
def get_slice_preview(case_id: str, slice_idx: int) -> Response:
    """Render and return a 2D PNG preview of the specified sorted slice from raw volume."""
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id
    volume_path = case_dir / "volume_raw.npy"

    if not volume_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Volume data for case '{case_id}' not found.",
        )

    try:
        volume = np.load(str(volume_path))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load the case volume.",
        ) from exc

    num_slices = volume.shape[0]
    if slice_idx < 0 or slice_idx >= num_slices:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Slice index {slice_idx} out of bounds (0 to {num_slices - 1}).",
        )

    slice_data = volume[slice_idx]
    png_bytes = _window_to_png(slice_data)

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, no-store", "X-Slice-Count": str(num_slices)},
    )


@router.api_route("/cases/{case_id}/slice/{stage}/{axis}/{index}", methods=["GET", "HEAD"])
def get_orthogonal_slice(case_id: str, stage: str, axis: str, index: int) -> Response:
    """Render an orthogonal 2D PNG slice (axial, coronal, sagittal) for 'raw' or 'corrected' stage.

    Returns X-Slice-Count header with the total slice count along the requested axis.
    """
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id

    if not case_dir.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found",
        )

    stage_norm = stage.lower()
    axis_norm = axis.lower()

    if stage_norm not in ("raw", "corrected"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Stage must be either 'raw' or 'corrected'",
        )

    if axis_norm not in ("axial", "coronal", "sagittal"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Axis must be one of: 'axial', 'coronal', 'sagittal'",
        )

    # 1. Load volume array (Z, Y, X)
    vol: np.ndarray
    if stage_norm == "raw":
        vol_path = case_dir / "volume_raw.npy"
        if not vol_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Raw volume not found for case '{case_id}'",
            )
        vol = np.load(str(vol_path))
    else:  # corrected
        corr_path = case_dir / "volume_corrected.nii.gz"
        iso_path = case_dir / "volume_iso.nii.gz"
        if corr_path.is_file():
            sitk_img = sitk.ReadImage(str(corr_path))
            vol = sitk.GetArrayFromImage(sitk_img)  # (Z, Y, X)
        elif iso_path.is_file():
            sitk_img = sitk.ReadImage(str(iso_path))
            vol = sitk.GetArrayFromImage(sitk_img)
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Corrected volume not generated yet. Run Correction first.",
            )

    # 2. Extract slice along requested anatomical plane
    # Array shape is (Z, Y, X) -> Z=axial, Y=coronal, X=sagittal
    if axis_norm == "axial":
        total_slices = vol.shape[0]
        safe_idx = max(0, min(index, total_slices - 1)) if total_slices > 0 else 0
        slice_2d = vol[safe_idx, :, :]
    elif axis_norm == "coronal":
        total_slices = vol.shape[1]
        safe_idx = max(0, min(index, total_slices - 1)) if total_slices > 0 else 0
        # Flip vertically so superior (high Z) is top
        slice_2d = np.flipud(vol[:, safe_idx, :])
    else:  # sagittal
        total_slices = vol.shape[2]
        safe_idx = max(0, min(index, total_slices - 1)) if total_slices > 0 else 0
        # Flip vertically so superior (high Z) is top
        slice_2d = np.flipud(vol[:, :, safe_idx])

    png_bytes = _window_to_png(slice_2d)

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Slice-Count": str(total_slices),
            "Access-Control-Expose-Headers": "X-Slice-Count",
        },
    )


def _window_to_png(slice_data: np.ndarray) -> bytes:
    """Helper to convert 2D slice numpy array into windowed PNG bytes."""
    # CT soft tissue / phantom windowing: background air is -1000 HU, sphere is +400 HU
    if np.min(slice_data) < -500:
        vmin = -1000.0
        vmax = max(500.0, float(np.percentile(slice_data, 99.5)))
    else:
        vmin = float(np.percentile(slice_data, 1.0))
        vmax = float(np.percentile(slice_data, 99.0))
        if vmax <= vmin:
            vmax = vmin + 1.0

    normalized = np.clip((slice_data - vmin) / (vmax - vmin), 0.0, 1.0) * 255.0
    img = Image.fromarray(normalized.astype(np.uint8), mode="L")

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


# ─── Stop 4: Segmentation Endpoints & Multi-Label Overlay ─────────────────────


def _update_segment_job(
    case_dir: Path,
    job_status: str,
    progress: int,
    message: str,
    error: Optional[str] = None,
) -> None:
    """Persist lightweight segmentation job status to workspace/{case_id}/segment_job.json."""
    data = {
        "status": job_status,
        "progress": progress,
        "message": message,
        "error": error,
        "updated_at": datetime.utcnow().isoformat(),
    }
    write_job(case_dir, data)


def _get_segment_job(case_dir: Path) -> Dict[str, Any]:
    """Read segment_job.json or return default idle status."""
    job_file = case_dir / "segment_job.json"
    if job_file.is_file():
        try:
            with open(job_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "status": "idle",
        "progress": 0,
        "message": "No segmentation job initiated",
        "error": None,
    }


def _segment_case(
    case_dir: Path, engine: str, roi_subset: Optional[List[str]],
    task: Optional[str], plan: Optional[SegmentationPlan] = None,
) -> CaseReport:
    def callback(pct: int, msg: str) -> None:
        _update_segment_job(case_dir, "running", min(pct, 99), msg)

    _update_segment_job(case_dir, "running", 5, "Starting segmentation.")
    with stage_case(case_dir, (*CORRECTED, *ACQUISITION)) as stage:
        if plan is None:
            report = run_segmentation(stage, engine=engine, roi_subset=roi_subset, job_callback=callback, task=task)
        else:
            report = execute_segmentation(replace(plan, volume_path=stage / plan.volume_path.name), callback)
        report.stage_timings_sec.pop("mesh_and_analytics", None)
        (stage / REPORT).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        publish_case(case_dir, stage, (*SEGMENTED, REPORT), MESHED)
    _update_segment_job(case_dir, "completed", 100, "Segmentation completed successfully.")
    return report


def _run_segment_task(
    case_dir: Path, engine: str, roi_subset: Optional[List[str]], task: Optional[str] = None,
    plan: Optional[SegmentationPlan] = None, lease=None,
) -> None:
    with lease if lease is not None else lock_case(case_dir, exclusive=True):
        try:
            _segment_case(case_dir, engine, roi_subset, task, plan)
        except (SegmentationRequestError, SegmentationResultError) as exc:
            _update_segment_job(case_dir, "failed", 100, str(exc), error=str(exc))
        except Exception as exc:
            logger.error("Unexpected segmentation task failure (%s).", type(exc).__name__)
            _update_segment_job(case_dir, "failed", 100, "Segmentation failed unexpectedly.", error="Segmentation failed unexpectedly.")


@router.get("/cases/{case_id}/cardiac-models")
def get_case_cardiac_models(case_id: str) -> list[dict[str, str]]:
    """List installed cardiac checkpoints that can run on this corrected case."""
    if config.public_demo():
        return []
    case_dir = config.WORKSPACE_DIR / case_id
    report = _require_accepted_ingestion(case_id)
    result = []
    for model_id, label in CARDIAC_MODELS.items():
        try:
            prepare_segmentation(case_dir, CARDIAC_ENGINE, report=report, cardiac_model=model_id)
        except SegmentationRequestError:
            continue
        result.append({"id": model_id, "label": label})
    return result


@router.post("/cases/{case_id}/segment")
def start_segmentation(
    case_id: str, background_tasks: BackgroundTasks,
    req: SegmentRequest = SegmentRequest(), sync: Optional[bool] = Query(None),
) -> Any:
    """Validate and run or queue an exclusive segmentation operation."""
    case_dir = config.WORKSPACE_DIR / case_id
    lease = _case_lock(case_dir, exclusive=True)
    transferred = False
    try:
        report = _require_accepted_ingestion(case_id)
        try:
            plan = prepare_segmentation(
                case_dir, req.engine, req.roi_subset, req.task, report=report, cardiac_model=req.cardiac_model,
            )
        except SegmentationRequestError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        is_sync = req.sync if sync is None else sync
        if is_sync:
            try:
                return _segment_case(case_dir, req.engine, req.roi_subset, req.task, plan)
            except (SegmentationRequestError, SegmentationResultError) as exc:
                _update_segment_job(case_dir, "failed", 100, str(exc), error=str(exc))
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            except (OSError, RuntimeError, ValueError) as exc:
                logger.error("Unexpected segmentation failure (%s).", type(exc).__name__)
                message = "Segmentation failed unexpectedly."
                _update_segment_job(case_dir, "failed", 100, message, error=message)
                raise HTTPException(status_code=500, detail=message) from exc
        _update_segment_job(case_dir, "queued", 0, "Segmentation queued.")
        background_tasks.add_task(_run_segment_task, case_dir, req.engine, req.roi_subset, req.task, plan, lease)
        transferred = True
        return {"case_id": case_id, "job_status": _get_segment_job(case_dir)}
    finally:
        if not transferred:
            lease.close()


@router.get("/cases/{case_id}/segment/status")
def get_segmentation_status(case_id: str) -> Dict[str, Any]:
    """Retrieve current segmentation job status and CaseReport upon completion."""
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id

    if not case_dir.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found",
        )

    report_data = None
    try:
        with lock_case(case_dir, exclusive=False):
            job_data = _get_segment_job(case_dir)
            if job_data.get("status") in {"queued", "running"}:
                message = "The previous segmentation worker stopped. Start segmentation again."
                job_data = {**job_data, "status": "failed", "message": message, "error": message}
            if job_data.get("status") == "completed":
                report_data = json.loads((case_dir / REPORT).read_text(encoding="utf-8"))
    except CaseBusy as exc:
        job_data = _get_segment_job(case_dir)
        if (case_dir / JOURNAL).exists() or job_data.get("status") not in {"queued", "running"}:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="The completed segmentation report is unavailable.") from exc

    return {
        "case_id": case_id,
        "job_status": job_data,
        "report": report_data,
    }


def _hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    """Convert hex string '#rrggbb' to (r, g, b) integer tuple."""
    h = hex_str.lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (56, 189, 248)


@router.api_route("/cases/{case_id}/overlay/{axis}/{index}", methods=["GET", "HEAD"])
def get_overlay_slice(
    case_id: str,
    axis: str,
    index: int,
    opacity: float = Query(0.45, ge=0.0, le=1.0),
    visible_ids: Optional[str] = Query(None, description="Comma-separated structure IDs. Omit for all, or pass an empty value for none."),
) -> Response:
    """Render a 2D anatomical slice blended with multi-label segmentation mask overlay.

    Grayscale CT/MRI background is blended with distinct RGB colors for visible structures.
    Returns X-Slice-Count header with the total slice count along the requested axis.
    """
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id

    if not case_dir.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found",
        )

    axis_norm = axis.lower()
    if axis_norm not in ("axial", "coronal", "sagittal"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Axis must be one of: 'axial', 'coronal', 'sagittal'",
        )

    # 1. Load volume (corrected -> iso -> raw)
    corr_path = case_dir / "volume_corrected.nii.gz"
    iso_path = case_dir / "volume_iso.nii.gz"
    raw_path = case_dir / "volume_raw.npy"

    if corr_path.is_file():
        vol_img = sitk.ReadImage(str(corr_path))
        vol = sitk.GetArrayFromImage(vol_img)
    elif iso_path.is_file():
        vol_img = sitk.ReadImage(str(iso_path))
        vol = sitk.GetArrayFromImage(vol_img)
    elif raw_path.is_file():
        vol = np.load(str(raw_path))
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No volume data found for case",
        )

    # 2. Extract slice along requested anatomical plane
    if axis_norm == "axial":
        total_slices = vol.shape[0]
        safe_idx = max(0, min(index, total_slices - 1)) if total_slices > 0 else 0
        slice_vol = vol[safe_idx, :, :]
    elif axis_norm == "coronal":
        total_slices = vol.shape[1]
        safe_idx = max(0, min(index, total_slices - 1)) if total_slices > 0 else 0
        slice_vol = np.flipud(vol[:, safe_idx, :])
    else:  # sagittal
        total_slices = vol.shape[2]
        safe_idx = max(0, min(index, total_slices - 1)) if total_slices > 0 else 0
        slice_vol = np.flipud(vol[:, :, safe_idx])

    # 3. Normalize grayscale background into 3-channel RGB [0, 255]
    if np.min(slice_vol) < -500:
        vmin = -1000.0
        vmax = max(500.0, float(np.percentile(slice_vol, 99.5)))
    else:
        vmin = float(np.percentile(slice_vol, 1.0))
        vmax = float(np.percentile(slice_vol, 99.0))
        if vmax <= vmin:
            vmax = vmin + 1.0

    gray_norm = np.clip((slice_vol - vmin) / (vmax - vmin), 0.0, 1.0) * 255.0
    gray_u8 = gray_norm.astype(np.uint8)
    rgb_arr = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)

    # 4. Blend multi-label masks if labels.nii.gz exists
    labels_path = case_dir / "labels.nii.gz"
    if labels_path.is_file() and opacity > 1e-3 and visible_ids != "":
        lbl_img = sitk.ReadImage(str(labels_path))
        lbl_vol = sitk.GetArrayFromImage(lbl_img)

        if axis_norm == "axial" and safe_idx < lbl_vol.shape[0]:
            slice_lbl = lbl_vol[safe_idx, :, :]
        elif axis_norm == "coronal" and safe_idx < lbl_vol.shape[1]:
            slice_lbl = np.flipud(lbl_vol[:, safe_idx, :])
        elif axis_norm == "sagittal" and safe_idx < lbl_vol.shape[2]:
            slice_lbl = np.flipud(lbl_vol[:, :, safe_idx])
        else:
            slice_lbl = np.zeros(slice_vol.shape, dtype=np.uint16)

        # Parse visible structure IDs
        visible_set: Optional[set] = None
        if visible_ids is not None:
            visible_set = {
                int(x.strip()) for x in visible_ids.split(",") if x.strip().isdigit()
            }

        # Load color mapping from labels_meta.json if present
        color_map: Dict[int, Tuple[int, int, int]] = {}
        meta_file = case_dir / "labels_meta.json"
        if meta_file.is_file():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta_data = json.load(f)
                    for st in meta_data.get("structures", []):
                        color_map[int(st["id"])] = _hex_to_rgb(st.get("color", "#38bdf8"))
            except Exception:
                pass

        # Overlay each visible label ID
        unique_labels = np.unique(slice_lbl)
        for uid in unique_labels:
            if uid == 0:
                continue
            if visible_set is not None and uid not in visible_set:
                continue

            color_rgb = color_map.get(
                int(uid),
                _hex_to_rgb(get_canonical_structure_color(int(uid))),
            )
            color_np = np.array(color_rgb, dtype=np.float32)

            mask = slice_lbl == uid
            if np.any(mask):
                curr_pixels = rgb_arr[mask].astype(np.float32)
                blended = (1.0 - opacity) * curr_pixels + opacity * color_np
                rgb_arr[mask] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

    # 5. Encode RGB PNG
    pil_img = Image.fromarray(rgb_arr, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Slice-Count": str(total_slices),
            "Access-Control-Expose-Headers": "X-Slice-Count",
        },
    )


# ─── Stop 5: 3D Mesh Generation, CAD Assets, & Case Bundle Export ─────────────


class MeshGenerateRequest(BaseModel):
    """Configuration payload for 3D isosurface smoothing, decimation, and asset export."""

    smooth_iterations: int = Field(default=20, ge=1, le=100, description="Windowed-Sinc smoothing iterations")
    pass_band: float = Field(default=0.1, ge=0.01, le=2.0, description="Windowed-Sinc passband filter frequency")
    target_reduction: float = Field(default=0.5, ge=0.0, le=0.9, description="Target quadric decimation face reduction")
    include_marching_cubes_baseline: bool = Field(default=False, description="Export unsmoothed Marching Cubes baseline")
    profile: MeshProfile | None = Field(default=None, description="Preset overrides the smoothing and reduction fields")


@router.post("/cases/{case_id}/mesh", response_model=CaseReport)
def generate_meshes(
    case_id: str,
    req: MeshGenerateRequest = MeshGenerateRequest(),
) -> CaseReport:
    """Generate 3D assets, check indexed topology, and report available measurements."""
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id

    _require_accepted_ingestion(case_id)
    labels_file = case_dir / "labels.nii.gz"
    if not labels_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No segmentation labels found for case '{case_id}'. Please run Stop 4 (Segment) first.",
        )

    try:
        with stage_case(case_dir, (*CORRECTED, *SEGMENTED, *ACQUISITION)) as stage:
            mesh_results = generate_structure_meshes(
                case_dir=stage,
                smooth_iterations=req.smooth_iterations,
                pass_band=req.pass_band,
                target_reduction=req.target_reduction,
                include_marching_cubes_baseline=req.include_marching_cubes_baseline,
                profile=req.profile,
            )
            report = compute_structure_analytics(stage, mesh_results)
            # PDF downloads are generated on demand for the published report.
            publish_case(case_dir, stage, ("meshes", REPORT), ("report.pdf",))
            return report
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Mesh generation failed (%s).", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Mesh generation failed.") from exc


@router.get("/cases/{case_id}/meshes/{filename}")
def get_mesh_file(case_id: str, filename: str) -> Response:
    """Serve generated 3D mesh assets (.glb, .stl, .obj) with path-traversal safeguards."""
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id
    meshes_dir = (case_dir / "meshes").resolve()
    target_file = (meshes_dir / filename).resolve()

    if not meshes_dir.is_dir() or not target_file.is_file() or meshes_dir not in target_file.parents:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Mesh file '{filename}' not found for case '{case_id}'",
        )

    report = _require_accepted_ingestion(case_id)
    if f"meshes/{filename}" not in {name for structure in report.structures for name in structure.mesh_files.values()}:
        raise HTTPException(status_code=404, detail="Mesh asset is not in the current case result.")
    ext = target_file.suffix.lower()
    media_types = {
        ".glb": "model/gltf-binary",
        ".stl": "application/octet-stream",
        ".obj": "text/plain",
    }
    media_type = media_types.get(ext, "application/octet-stream")

    return Response(
        content=target_file.read_bytes(),
        media_type=media_type,
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/cases/{case_id}/export/bundle")
def export_case_bundle(case_id: str) -> Response:
    """Stream a comprehensive case export archive containing report.json, labels, and 3D meshes."""
    workspace = config.WORKSPACE_DIR
    case_dir = workspace / case_id

    report = _present_case_report(case_dir, _require_accepted_ingestion(case_id))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. report.json
        zf.writestr(f"{case_id}/report.json", report.model_dump_json(indent=2))

        # 2. labels.nii.gz & labels_meta.json
        lbl = case_dir / "labels.nii.gz"
        if lbl.is_file():
            zf.write(lbl, arcname=f"{case_id}/labels.nii.gz")

        lmeta = case_dir / "labels_meta.json"
        if lmeta.is_file():
            zf.write(lmeta, arcname=f"{case_id}/labels_meta.json")

        # Include only assets registered in the published report.
        for asset in sorted({name for structure in report.structures for name in structure.mesh_files.values()}):
            path = case_dir / asset
            if (
                Path(asset).parent == Path("meshes") and path.is_file() and not path.is_symlink()
                and path.resolve().parent == case_dir.resolve() / "meshes"
                and path.suffix.lower() in {".stl", ".obj", ".glb"}
            ):
                zf.write(path, arcname=f"{case_id}/{asset}")

    zip_bytes = buf.getvalue()
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{case_id}_bundle.zip"',
        },
    )


# ─── Stop 6: Validation & Benchmark Endpoints (Phase 5) ─────────────────────

@router.get("/benchmarks")
def list_benchmarks() -> List[Dict[str, Any]]:
    """List all saved benchmark runs in the workspace with metadata and pass rates."""
    benchmarks_dir = benchmark_directory()

    if not benchmarks_dir.is_dir():
        return []

    results: List[Dict[str, Any]] = []
    for item in benchmarks_dir.iterdir():
        data = read_summary(item)
        if data is not None:
            results.append({
                **{key: data[key] for key in (
                    "run_id", "created_at", "mode", "engine", "overall_pass_rate", "total_cases", "passed_cases",
                )},
                "misses_count": len(data["misses_summary"]),
                **({"status": data["status"]} if "status" in data else {}),
            })
    return sorted(results, key=lambda item: (item["created_at"], item["run_id"]), reverse=True)


@router.get("/benchmarks/{run_id}")
def get_benchmark(run_id: str) -> Dict[str, Any]:
    """Retrieve full summary.json payload for a specific benchmark run."""
    if not RUN_ID.fullmatch(run_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid run_id format",
        )

    summary = read_summary(benchmark_directory() / run_id)
    if summary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Completed benchmark summary not found.",
        )
    return summary


@router.post("/benchmarks/run-phantom")
def trigger_phantom_benchmark() -> Dict[str, Any]:
    """Trigger the 3-case synthetic phantom benchmark suite and return summary results."""
    from app.validation.run_benchmark import run_phantom_benchmark

    try:
        summary = run_phantom_benchmark()
        return summary
    except (OSError, ValueError) as exc:
        logger.error("Benchmark publication failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The benchmark results could not be saved.",
        ) from exc


# ─── Stop 7: PDF Reporting & Instant Demo Presets (Phase 6) ────────────────

@router.get("/cases/{case_id}/report/pdf")
def get_case_pdf_report(case_id: str) -> Response:
    """Generate and stream an executive one-page A4 PDF case report."""
    workspace = config.WORKSPACE_DIR
    case_dir = (workspace / case_id).resolve()

    if not case_dir.is_dir() or workspace.resolve() not in case_dir.parents:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found",
        )

    _require_accepted_ingestion(case_id)
    try:
        from app.core.reporting import generate_case_pdf

        pdf_bytes = generate_case_pdf(case_dir, save=False)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{case_id}_report.pdf"',
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The case report is unavailable.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate the case report.",
        ) from exc


@router.get("/presets")
def get_demo_presets() -> List[Dict[str, Any]]:
    """List available demo presets and cache readiness."""
    from app.core.presets import list_presets

    return list_presets(config.WORKSPACE_DIR)


@router.post("/cases/preset/{slug}")
def load_preset_case(slug: str) -> CaseReport:
    """Load cached CaseReport or generate demo preset end-to-end and cache."""
    from app.core.presets import PRESETS_CATALOG, load_or_generate_preset

    try:
        case_id = PRESETS_CATALOG[slug]["case_id"]
        workspace = config.ensure_workspace()
        lease_dir = workspace / ".preset-locks" / slug
        lease_dir.mkdir(parents=True, exist_ok=True)
        with _case_lock(lease_dir, exclusive=True):
            case_dir = workspace / case_id
            if case_dir.exists():
                if not _case_visible(case_dir):
                    raise HTTPException(status_code=404, detail="A synthetic preset is unavailable.")
                with _case_lock(case_dir, exclusive=True):
                    return load_or_generate_preset(slug, workspace)
            with TemporaryDirectory(dir=workspace, prefix=".preset-") as temporary:
                output = Path(temporary)
                report = load_or_generate_preset(slug, output)
                (output / case_id).rename(case_dir)
                return report
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown synthetic preset.",
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The synthetic preset could not be loaded.",
        ) from exc




