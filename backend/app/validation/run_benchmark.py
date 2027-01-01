"""Phantom and paired NIfTI benchmark runners and command-line entry point."""

import argparse
from datetime import datetime
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import SimpleITK as sitk

from app import config
from app.core.analytics import compute_structure_analytics
from app.core.geometry import analyze_dicom_series, correct_volume_geometry
from app.core.mesh import generate_structure_meshes
from app.core.motion import correct_slice_motion, inject_slice_motion
from app.core.phantoms import generate_sphere_phantom
from app.core.segment import execute_segmentation, prepare_segmentation, run_segmentation
from app.core.segmentation_policy import MODEL_ENGINES, THRESHOLD_ENGINES, SegmentationRequestError, SegmentationResultError
from app.validation.benchmark_storage import publish_summary, utc_now
from app.validation.dataset import DatasetCase, DatasetIssue, DatasetOptions, discover_dataset, initialize_case
from app.validation.metrics import ACCURACY_METRICS, TARGET_RUNTIME_SEC, TARGETS, compute_segmentation_metrics

logger = logging.getLogger("slicem.validation.benchmark")

PHANTOM_SEED = 42
PHANTOM_CONFIG = {
    "matrix_size": (60, 128, 128),
    "pixel_spacing_mm": (1.0, 1.0),
    "slice_spacing_mm": 2.0,
    "radius_mm": 30.0,
    "sphere_hu": 400.0,
    "background_hu": -1000.0,
}
PHANTOM_CASES = (
    ("CASE-BENCH-01-CLEAN", "Orthogonal Clean Sphere", False, 0.0, 0.0),
    ("CASE-BENCH-02-TILT", "12° Gantry Tilted Sphere", True, 12.0, 0.0),
    ("CASE-BENCH-03-MOTION", "5mm Motion-Perturbed Sphere", False, 0.0, 5.0),
)


def _source_version() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=config.REPO_ROOT,
            stderr=subprocess.DEVNULL, text=True, timeout=3,
        ).strip()

    try:
        return {"git_revision": git("rev-parse", "HEAD"), "git_worktree_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"git_revision": None, "git_worktree_dirty": None}


def _provenance(runtime_scope: str) -> dict:
    packages = {}
    for package in ("numpy", "scipy", "SimpleITK", "nibabel", "pydicom", "vtk", "torch", "TotalSegmentator"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "source": _source_version(),
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "software_versions": packages,
        "runtime_scope": runtime_scope,
        "evaluation": {
            "grid": "validated input/reference lattice in patient LPS millimetres",
            "surfaces": "six-connected boundary voxel centres with Euclidean distances",
            "msd": "mean of pooled bidirectional nearest surface distances",
            "hd95": "linear 95th percentile of pooled bidirectional nearest surface distances",
            "required_structures": "union of observed foreground IDs and explicitly mapped IDs",
            "peak_accelerator_memory": "unavailable; CPU and independent model subprocess allocations are unreported",
        },
    }


def _build_analytical_sphere_image(ref_img: sitk.Image, center_xyz_mm: list[float], radius_mm: float) -> sitk.Image:
    """Sample an independently specified sphere at physical voxel centres."""
    direction = np.reshape(ref_img.GetDirection(), (3, 3))
    centre = direction.T @ (np.asarray(center_xyz_mm) - ref_img.GetOrigin())
    x, y, z = [np.arange(n) * step - offset for n, step, offset in zip(
        ref_img.GetSize(), ref_img.GetSpacing(), centre,
    )]
    distance_squared = z[:, None, None] ** 2 + y[None, :, None] ** 2 + x[None, None, :] ** 2
    truth = sitk.GetImageFromArray((distance_squared <= radius_mm ** 2).astype(np.uint8))
    truth.CopyInformation(ref_img)
    return truth


def _failed_case(case_id: str, name: str, status: str, code: str, detail: str) -> dict:
    return {
        "case_id": case_id, "case_name": name, "status": status, "error_code": code, "detail": detail,
        "engine": None, "device": None, "runtime_sec": None, "runtime_passed": None, "peak_vram_mb": None,
        "memory_status": "unavailable", "spacing_mm_xyz": None, "ground_truth_resampled": None,
        "evaluated_structures": 0, "passed_structures": 0, "failed_structures": 0, "undefined_metrics": 0,
    }


def _score_case(
    case_id: str, case_name: str, metrics: list[dict], *, requested_engine: str, engine: str,
    device: str | None, elapsed: float, spacing: list[float], resampled: bool,
) -> tuple[dict, list[dict]]:
    if not metrics:
        return _failed_case(
            case_id, case_name, "rejected", "no_evaluable_structures",
            "The masks contain no foreground structures or declared required classes.",
        ), []
    runtime_passed = elapsed <= TARGET_RUNTIME_SEC
    passed_structures = sum(row["passed_all_targets"] for row in metrics)
    case_passed = passed_structures == len(metrics) and runtime_passed
    memory_status = "unavailable_external_process" if engine in MODEL_ENGINES else "not_applicable_cpu"
    case = {
        "case_id": case_id, "case_name": case_name, "status": "passed" if case_passed else "failed",
        "error_code": None, "detail": None, "engine": engine, "device": device,
        "runtime_sec": elapsed, "runtime_passed": runtime_passed, "peak_vram_mb": None,
        "memory_status": memory_status, "spacing_mm_xyz": spacing, "ground_truth_resampled": resampled,
        "evaluated_structures": len(metrics), "passed_structures": passed_structures,
        "failed_structures": len(metrics) - passed_structures,
        "undefined_metrics": sum(row[name] is None for row in metrics for name in ACCURACY_METRICS),
    }
    rows = []
    for metric in metrics:
        row = {
            **metric, "case_id": case_id, "case_name": case_name, "structure_name": metric["name"],
            "engine": engine, "requested_engine": requested_engine, "device": device, "runtime_sec": elapsed,
            "peak_vram_mb": None, "memory_status": memory_status,
            "passed_accuracy_targets": metric["passed_all_targets"],
            "passed_all_targets": metric["passed_all_targets"] and runtime_passed,
        }
        rows.append(row)
    return case, rows


def _summarize(
    mode: str, created_at: datetime, requested_engine: str, results: list[tuple[dict, list[dict]]],
    provenance: dict, issue: DatasetIssue | None = None,
) -> dict:
    cases = [case for case, _ in results]
    rows = [row for _, metric_rows in results for row in metric_rows]
    passed = sum(case["status"] == "passed" for case in cases)
    rejected = sum(case["status"] == "rejected" for case in cases)
    processing_failures = sum(case["status"] == "processing_failed" for case in cases)
    evaluated = len(cases) - rejected - processing_failures
    engines = sorted({case["engine"] for case in cases if case["engine"]})
    misses = [
        {key: row[key] for key in ("case_id", "case_name", "structure_name", "misses")}
        for row in rows if row["misses"]
    ]
    for case in cases:
        execution_misses = []
        if case["detail"]:
            execution_misses.append(case["detail"])
        if case["runtime_passed"] is False:
            execution_misses.append(f"Runtime {case['runtime_sec']:.8g}s > target {TARGET_RUNTIME_SEC:g}s")
        if execution_misses:
            misses.append({
                "case_id": case["case_id"], "case_name": case["case_name"],
                "structure_name": "", "misses": execution_misses,
            })

    status = "failed"
    if evaluated:
        status = "completed" if evaluated == len(cases) else "partial"
    engine = "unavailable"
    if engines:
        engine = engines[0] if len(engines) == 1 else "mixed"
    return {
        "created_at": created_at.isoformat().replace("+00:00", "Z"),
        "mode": mode, "engine": engine,
        "requested_engine": requested_engine, "status": status, "targets": TARGETS.copy(),
        "total_cases": len(cases), "discovered_cases": len(cases), "evaluated_cases": evaluated,
        "rejected_cases": rejected, "processing_failures": processing_failures,
        "passed_cases": passed, "failed_cases": len(cases) - passed,
        "overall_pass_rate": round(100 * passed / len(cases), 1) if cases else 0.0,
        "evaluated_structures": len(rows),
        "passed_structures": sum(case["passed_structures"] for case in cases),
        "failed_structures": sum(case["failed_structures"] for case in cases),
        "undefined_metrics": sum(case["undefined_metrics"] for case in cases),
        "cases": cases, "rows": rows, "misses_summary": misses, "reproducibility": provenance,
        "dataset_issue": {"code": issue.code, "detail": str(issue)} if issue is not None else None,
    }


def _run_phantom_case(suite_dir: Path, spec: tuple, motion_method: str) -> tuple[dict, list[dict]]:
    case_id, name, shuffle, tilt, motion_shift = spec
    case_dir = suite_dir / case_id
    dcm_dir = case_dir / "dicom"
    started = time.perf_counter()
    phantom = generate_sphere_phantom(dcm_dir, **PHANTOM_CONFIG, shuffle_filenames=shuffle, gantry_tilt_deg=tilt)
    analyze_dicom_series(dcm_dir, case_dir, case_id, synthetic_phantom=True)
    reference, geometry = correct_volume_geometry(case_dir, isotropic_spacing_mm=1.0)
    motion_stats = None
    if motion_shift > 0:
        injected_offsets = []
        perturbed, shifts = inject_slice_motion(
            reference, max_shift_mm=motion_shift, seed=PHANTOM_SEED, calibrated_hu=geometry["calibrated_hu"],
            injected_offsets_xy_mm=injected_offsets,
        )
        corrected, motion_stats = correct_slice_motion(
            perturbed, known_initial_shifts_mm=shifts, calibrated_hu=geometry["calibrated_hu"],
            injected_offsets_xy_mm=injected_offsets, method=motion_method,
        )
        sitk.WriteImage(corrected, str(case_dir / "volume_corrected.nii.gz"))

    report = run_segmentation(case_dir, engine="phantom_threshold")
    compute_structure_analytics(case_dir, generate_structure_meshes(case_dir))
    elapsed = time.perf_counter() - started

    prediction = sitk.ReadImage(str(case_dir / "labels.nii.gz"))
    definition = phantom["ground_truth"]
    truth = _build_analytical_sphere_image(reference, definition["center_xyz_mm"], definition["radius_mm"])
    case, rows = _score_case(
        case_id, name, compute_segmentation_metrics(prediction, truth, {1: "phantom_sphere"}),
        requested_engine="phantom_threshold", engine=report.segmentation.model_used,
        device=report.segmentation.device_used, elapsed=elapsed, spacing=list(reference.GetSpacing()),
        resampled=False,
    )
    if motion_stats is not None:
        case["motion"] = motion_stats
    return case, rows


def run_phantom_benchmark(
    output_base_dir: Path | None = None, save_in_workspace: bool = True, *, motion_method: str = "robust",
) -> dict:
    """Run all three fixed synthetic fixtures, optionally returning only an in-memory summary."""
    created_at = utc_now()
    results = []
    with TemporaryDirectory(prefix="slicem-phantom-") as scratch:
        for spec in PHANTOM_CASES:
            try:
                results.append(_run_phantom_case(Path(scratch), spec, motion_method))
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Phantom pipeline failed (%s).", type(exc).__name__)
                results.append((_failed_case(
                    spec[0], spec[1], "processing_failed", "phantom_processing_failed",
                    "The synthetic reconstruction or scoring pipeline failed.",
                ), []))
    provenance = _provenance("wall time for phantom generation, geometry, motion, segmentation, meshing and analytics")
    provenance["phantom"] = {
        **{key: list(value) if isinstance(value, tuple) else value for key, value in PHANTOM_CONFIG.items()},
        "seed": PHANTOM_SEED, "output_spacing_mm": 1.0, "motion_method": motion_method,
        "cases": [
            {"case_id": case_id, "gantry_tilt_deg": tilt, "motion_shift_mm": shift, "shuffle_filenames": shuffle}
            for case_id, _, shuffle, tilt, shift in PHANTOM_CASES
        ],
    }
    summary = _summarize("phantom", created_at, "phantom_threshold", results, provenance)
    return publish_summary(summary, created_at, output_base_dir, save_in_workspace)


def _run_dataset_case(
    case: DatasetCase, case_dir: Path, requested: str, options: DatasetOptions, created_at: datetime
) -> tuple[dict, list[dict]]:
    if case.issue:
        raise case.issue
    truth, resampled, spacing = initialize_case(case, case_dir, options, created_at)
    started = time.perf_counter()
    try:
        plan = prepare_segmentation(case_dir, engine=requested)
    except SegmentationRequestError as exc:
        raise DatasetIssue("unsupported_dataset", str(exc)) from exc
    if plan.model_task:
        _, model_classes = plan.model_task
        if not options.label_map:
            raise DatasetIssue("missing_class_map", "Model benchmarking requires an explicit ground-truth class map.")
        if any(model_classes.get(label) != name for label, name in options.label_map.items()):
            raise DatasetIssue("incompatible_class_map", "The ground-truth class map disagrees with the selected model task.")
    report = execute_segmentation(plan)
    elapsed = time.perf_counter() - started

    prediction = sitk.ReadImage(str(case_dir / "labels.nii.gz"))
    metrics = compute_segmentation_metrics(prediction, truth, options.label_map)
    return _score_case(
        case.case_id, case.case_id, metrics, requested_engine=requested, engine=report.segmentation.model_used,
        device=report.segmentation.device_used, elapsed=elapsed, spacing=spacing, resampled=resampled,
    )


def run_dataset_benchmark(
    dataset_dir: Path,
    engine: str = "totalsegmentator_fast",
    output_base_dir: Path | None = None,
    *,
    options: DatasetOptions | None = None,
    save_in_workspace: bool = True,
) -> dict:
    """Evaluate explicitly paired, read-only NIfTI sources using temporary case copies."""
    options = options if options is not None else DatasetOptions()
    created_at = utc_now()
    cases, dataset_issue = discover_dataset(Path(dataset_dir))
    results = []
    with TemporaryDirectory(prefix="slicem-dataset-") as scratch:
        for case in cases:
            case_dir = Path(scratch) / case.case_id
            case_dir.mkdir()
            try:
                results.append(_run_dataset_case(case, case_dir, engine, options, created_at))
            except DatasetIssue as exc:
                results.append((_failed_case(case.case_id, case.case_id, "rejected", exc.code, str(exc)), []))
            except SegmentationResultError as exc:
                results.append((_failed_case(
                    case.case_id, case.case_id, "processing_failed", "segmentation_failed", str(exc),
                ), []))
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Dataset pipeline failed (%s).", type(exc).__name__)
                results.append((_failed_case(
                    case.case_id, case.case_id, "processing_failed", "processing_failed",
                    "The case could not be segmented or scored.",
                ), []))

    provenance = _provenance("segmentation wall time from preflight through label publication")
    provenance["dataset"] = {
        "modality": options.modality, "intensity_unit": options.intensity_unit,
        "allow_gt_resampling": options.allow_gt_resampling, "explicit_class_map": options.label_map is not None,
    }
    summary = _summarize("dataset", created_at, engine, results, provenance, dataset_issue)
    return publish_summary(summary, created_at, output_base_dir, save_in_workspace)


def main() -> None:
    parser = argparse.ArgumentParser(description="SliceM validation and benchmark suite")
    parser.add_argument("--mode", choices=["phantom", "dataset"], default="phantom")
    parser.add_argument("--dataset-dir", type=Path, help="Directory of paired NIfTI cases (dataset mode)")
    parser.add_argument("--engine", choices=sorted(MODEL_ENGINES | THRESHOLD_ENGINES | {"nnunet_custom"}),
                        default="phantom_threshold")
    parser.add_argument("--output-dir", type=Path, help="Explicit directory in which to create benchmarks/")
    parser.add_argument("--no-save", action="store_true", help="Use in-memory results unless --output-dir is supplied")
    parser.add_argument("--motion-method", choices=["robust", "sequential"], default="robust",
                        help="Use sequential to reproduce the published Phase 2E.1 motion benchmark")
    parser.add_argument("--modality", default="UNKNOWN", help="Verified dataset modality")
    parser.add_argument("--intensity-unit", choices=["generic", "HU"], default="generic",
                        help="Use HU only if the source CT voxels are already verified to be in HU")
    parser.add_argument("--class-map", type=Path, help="JSON object mapping ground-truth IDs to class names")
    parser.add_argument("--allow-gt-resampling", action="store_true",
                        help="Assert paired images share one patient frame and permit nearest-neighbor alignment")
    args = parser.parse_args()

    if args.mode == "phantom":
        summary = run_phantom_benchmark(args.output_dir, save_in_workspace=not args.no_save, motion_method=args.motion_method)
    else:
        if args.dataset_dir is None:
            parser.error("dataset mode requires --dataset-dir")
        try:
            labels = None
            if args.class_map is not None:
                raw_labels = json.loads(args.class_map.read_text(encoding="utf-8"))
                if not isinstance(raw_labels, dict):
                    raise ValueError("Expected a class map object")
                labels = {int(key): name for key, name in raw_labels.items()}
                if len(labels) != len(raw_labels) or any(str(int(key)) != key for key in raw_labels):
                    raise ValueError("Invalid or duplicated class ID")
            options = DatasetOptions(args.modality, args.intensity_unit, labels, args.allow_gt_resampling)
        except (OSError, TypeError, ValueError):
            parser.error("invalid dataset modality, calibration or class-map declaration")
        summary = run_dataset_benchmark(
            args.dataset_dir, args.engine, args.output_dir, options=options, save_in_workspace=not args.no_save,
        )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
