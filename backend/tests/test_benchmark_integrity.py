"""Synthetic benchmark regressions. External model execution is never required."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from app import config
from app.main import app
from app.validation.dataset import DatasetOptions
from app.validation.metrics import compute_segmentation_metrics
from app.validation.run_benchmark import run_dataset_benchmark, run_phantom_benchmark


def label_image(data, *, spacing=(1, 1, 1), origin=(0, 0, 0)):
    image = sitk.GetImageFromArray(np.asarray(data), isVector=False)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image


def write_pair(directory, *, flat=False):
    directory.mkdir(parents=True, exist_ok=True)
    truth = np.zeros((8, 9, 10), dtype=np.uint16)
    truth[1:5, 2:6, 3:7] = 1
    signal = (truth * 100).astype(np.int16)
    for suffix, data in (("image", signal), ("gt", truth)):
        name = f"source_{suffix}.nii.gz" if flat else f"{suffix}.nii.gz"
        sitk.WriteImage(label_image(data, spacing=(0.7, 1.2, 2.1), origin=(-21, 12, -9)), directory / name)


@pytest.mark.parametrize("flat", [False, True], ids=["folder", "flat"])
def test_pair_executes_against_independent_truth(tmp_path, flat):
    dataset = tmp_path / "dataset"
    write_pair(dataset if flat else dataset / "source", flat=flat)
    output = tmp_path / "runs"
    result = run_dataset_benchmark(dataset, engine="intensity_otsu", output_base_dir=output)
    assert result["total_cases"] == result["evaluated_cases"] == result["passed_cases"] == 1
    assert result["rows"][0]["dice"] == 1
    assert result["rows"][0]["peak_vram_mb"] is None
    assert json.loads((output / "benchmarks" / result["run_id"] / "summary.json").read_text()) == result


def test_incomplete_discovered_case_stays_in_denominator(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    (dataset / "incomplete").mkdir(parents=True)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path / "redirected")
    result = run_dataset_benchmark(dataset, engine="intensity_otsu")
    assert result["total_cases"] == result["rejected_cases"] == 1
    assert result["evaluated_cases"] == result["passed_cases"] == 0
    assert result["status"] == "failed"
    assert (config.WORKSPACE_DIR / "benchmarks" / result["run_id"] / "summary.json").is_file()


def test_unexpected_prediction_is_scored_and_volume_error_is_undefined():
    truth = np.zeros((4, 4, 4), dtype=np.uint16)
    truth[1, 1, 1] = 1
    prediction = truth.copy()
    prediction[2, 2, 2] = 9
    rows = compute_segmentation_metrics(label_image(prediction), label_image(truth))
    assert [r["id"] for r in rows] == [1, 9]
    assert rows[1]["dice"] == 0
    assert rows[1]["vol_err_pct"] is None
    assert rows[1]["passed_all_targets"] is False
    json.dumps(rows, allow_nan=False)


def test_equal_size_shifted_ground_truth_cannot_be_scored_without_alignment():
    data = np.ones((4, 4, 4), dtype=np.uint16)
    with pytest.raises(ValueError, match="grid"):
        compute_segmentation_metrics(label_image(data), label_image(data, origin=(2, 0, 0)))


def forbid_accelerator_telemetry(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The benchmark must never query accelerator telemetry in this process.")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        mps=SimpleNamespace(current_allocated_memory=forbidden, driver_allocated_memory=forbidden),
        cuda=SimpleNamespace(
            is_available=forbidden, init=forbidden, memory_allocated=forbidden,
            max_memory_allocated=forbidden, reset_peak_memory_stats=forbidden,
        ),
    ))


def test_cpu_phantom_is_repeatable_without_any_accelerator_probes(tmp_path, monkeypatch):
    forbid_accelerator_telemetry(monkeypatch)
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(config, "WORKSPACE_DIR", workspace)
    first = run_phantom_benchmark(save_in_workspace=False, motion_method="sequential")
    second = run_phantom_benchmark(tmp_path / "explicit-run", save_in_workspace=False, motion_method="sequential")
    assert not workspace.exists()
    assert (tmp_path / "explicit-run" / "benchmarks" / second["run_id"] / "results.csv").is_file()
    assert first["run_id"] != second["run_id"]
    for result in (first, second):
        assert result["status"] == "completed"
        assert result["total_cases"] == result["evaluated_cases"] == 3
        assert result["passed_cases"] == 2 and result["failed_cases"] == 1
        assert result["targets"]["target_dice"] == 0.90
        assert [round(row["dice"], 4) for row in result["rows"]] == [0.9887, 0.9877, 0.8986]
        assert result["rows"][2]["target_outcomes"]["dice"] is False
        assert all(row["peak_vram_mb"] is None and row["memory_status"] == "not_applicable_cpu"
                   for row in result["rows"])
        assert result["reproducibility"]["phantom"]["seed"] == 42
    science_keys = ("dice", "msd_mm", "hd95_mm", "vol_err_pct", "vol_gt_mm3", "vol_pred_mm3", "target_outcomes")
    assert [[row[key] for key in science_keys] for row in first["rows"]] == [
        [row[key] for key in science_keys] for row in second["rows"]
    ]


def test_model_subprocess_memory_is_unavailable_even_if_the_pipeline_completes(tmp_path, monkeypatch):
    forbid_accelerator_telemetry(monkeypatch)
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    monkeypatch.setenv("SPACE_ID", "synthetic-sandbox")  # existing subprocess CPU routing
    monkeypatch.setattr("app.validation.run_benchmark._source_version", lambda: {})
    calls = []

    def predict(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[cmd.index("-ta") + 1] == "total_mr"
        assert cmd[cmd.index("--device") + 1] == "cpu"
        source = sitk.ReadImage(cmd[cmd.index("-i") + 1])
        mask = sitk.Cast(sitk.Greater(source, 0), sitk.sitkUInt16)
        sitk.WriteImage(mask, cmd[cmd.index("-o") + 1])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", predict)
    options = DatasetOptions(modality="MR", label_map={1: "spleen"})
    result = run_dataset_benchmark(dataset, options=options, save_in_workspace=False)
    assert len(calls) == 1
    assert result["rows"][0]["dice"] == 1
    assert result["rows"][0]["peak_vram_mb"] is None
    assert result["rows"][0]["memory_status"] == "unavailable_external_process"
    assert result["cases"][0]["device"] == "cpu"


@pytest.mark.parametrize(("options", "expected"), [
    (DatasetOptions(), "unsupported_dataset"),
    (DatasetOptions(modality="CT"), "unsupported_dataset"),
    (DatasetOptions(modality="MRI"), "missing_class_map"),
    (DatasetOptions(modality="MRI", label_map={1: "liver"}), "incompatible_class_map"),
])
def test_anatomical_benchmark_requires_identity_calibration_and_semantic_mapping(tmp_path, monkeypatch, options, expected):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    monkeypatch.setattr("app.core.segment._segment_totalsegmentator",
                        lambda *args, **kwargs: pytest.fail("Invalid benchmark launched a model."))
    result = run_dataset_benchmark(dataset, options=options, save_in_workspace=False)
    assert result["cases"][0]["error_code"] == expected
    assert result["rejected_cases"] == 1 and result["evaluated_cases"] == 0
    assert result["status"] == "failed"


def test_explicit_nonct_fallback_reports_requested_and_executed_engines(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    forbid_accelerator_telemetry(monkeypatch)
    result = run_dataset_benchmark(dataset, options=DatasetOptions(modality="PET"), save_in_workspace=False)
    assert result["requested_engine"] == "totalsegmentator_fast"
    assert result["engine"] == result["rows"][0]["engine"] == "intensity_otsu"
    assert result["rows"][0]["memory_status"] == "not_applicable_cpu"
    assert result["passed_cases"] == 1


def test_same_timestamp_concurrent_runs_and_api_round_trip(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path / "workspace")
    stamp = datetime(2025, 6, 7, 8, 9, 10, tzinfo=timezone.utc)
    monkeypatch.setattr("app.validation.run_benchmark.utc_now", lambda: stamp)

    def evaluate():
        return run_dataset_benchmark(dataset, engine="intensity_otsu")

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(evaluate) for _ in range(2)]
        first, second = [job.result() for job in runs]
    assert first["created_at"] == second["created_at"]
    assert first["run_id"] != second["run_id"]
    assert all(run["run_id"].startswith("BENCH-DATASET-20250607-080910-") for run in (first, second))

    client = TestClient(app)
    listed = client.get("/api/benchmarks")
    assert listed.status_code == 200
    assert {item["run_id"] for item in listed.json()} == {first["run_id"], second["run_id"]}
    for run in (first, second):
        response = client.get(f"/api/benchmarks/{run['run_id']}")
        assert response.status_code == 200 and response.json() == run


def test_summary_publication_failure_does_not_leak_partial_run(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path / "workspace")
    good = run_dataset_benchmark(dataset, engine="intensity_otsu")
    replace = Path.replace

    def fail_summary(path, target):
        if target.name == "summary.json":
            raise OSError("simulated publication failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_summary)
    with pytest.raises(OSError, match="simulated publication failure"):
        run_dataset_benchmark(dataset, engine="intensity_otsu")
    parent = config.WORKSPACE_DIR / "benchmarks"
    assert sorted(path.name for path in parent.iterdir()) == [good["run_id"]]
    assert TestClient(app).get(f"/api/benchmarks/{good['run_id']}").json() == good


def test_listing_ignores_corrupt_or_incomplete_runs_and_preserves_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    current = run_dataset_benchmark(dataset, engine="intensity_otsu", save_in_workspace=False)
    legacy_id = "BENCH-DATASET-20250101-030000"
    legacy_keys = ("created_at", "mode", "engine", "targets", "total_cases", "passed_cases",
                   "overall_pass_rate", "rows", "misses_summary")
    legacy = {**{key: current[key] for key in legacy_keys}, "run_id": legacy_id}
    legacy["rows"][0]["peak_vram_mb"] = 0.0  # Historical payload is preserved as saved.
    parent = tmp_path / "benchmarks"
    for run_id, contents in [
        (legacy_id, json.dumps(legacy)),
        ("BENCH-PHANTOM-incomplete", None),
        ("BENCH-PHANTOM-broken", "{"),
        ("BENCH-PHANTOM-bad-math", json.dumps(legacy).replace("0.0", "Infinity")),
        ("BENCH-PHANTOM-incomplete-schema", '{"status":"completed","run_id":"BENCH-PHANTOM-incomplete-schema"}'),
    ]:
        directory = parent / run_id
        directory.mkdir(parents=True)
        path = directory / ("summary.json" if contents is not None else ".summary.pending")
        path.write_text(contents if contents is not None else json.dumps(legacy))
    client = TestClient(app)
    assert [item["run_id"] for item in client.get("/api/benchmarks").json()] == [legacy_id]
    assert client.get(f"/api/benchmarks/{legacy_id}").json() == legacy
    for suffix in ("missing", "incomplete", "broken", "bad-math", "incomplete-schema"):
        assert client.get(f"/api/benchmarks/BENCH-PHANTOM-{suffix}").status_code == 404


def test_mixed_layouts_aliases_and_discovery_errors_are_counted(tmp_path):
    dataset = tmp_path / "dataset"
    write_pair(dataset / "a-valid-identifier-should-stay-private")
    write_pair(dataset, flat=True)
    (dataset / "source_gt.nii.gz").rename(dataset / "source_labels.nii.gz")
    write_pair(dataset / "source")  # Duplicate across layouts.
    write_pair(dataset / "z-flatless")
    (dataset / "z-flatless" / "image.nii.gz").rename(dataset / "z-flatless" / "img.nii.gz")
    (dataset / "z-flatless" / "gt.nii.gz").rename(dataset / "z-flatless" / "label.nii.gz")

    for folder_name in ("b-missing-image", "c-missing-truth", "d-ambiguous-image", "e-ambiguous-gt"):
        write_pair(dataset / folder_name)
    (dataset / "b-missing-image" / "image.nii.gz").unlink()
    (dataset / "c-missing-truth" / "gt.nii.gz").unlink()
    for folder, original, copy in (
        ("d-ambiguous-image", "image.nii.gz", "volume.nii.gz"),
        ("e-ambiguous-gt", "gt.nii.gz", "seg.nii.gz"),
    ):
        (dataset / folder / copy).write_bytes((dataset / folder / original).read_bytes())
    # A distinct flat case exercises the alias and layout without a clash.
    for suffix in ("image", "labels"):
        candidate = dataset / f"source_{suffix}.nii.gz"
        (dataset / f"zzanother_{suffix}.nii.gz").write_bytes(candidate.read_bytes())

    files_before = {path: path.read_bytes() for path in dataset.rglob("*.nii.gz")}
    result = run_dataset_benchmark(dataset, engine="intensity_otsu", save_in_workspace=False)
    assert result["status"] == "partial"
    assert (result["total_cases"], result["evaluated_cases"], result["rejected_cases"]) == (8, 3, 5)
    assert result["failed_cases"] == 5 and result["passed_cases"] == 3
    assert result["overall_pass_rate"] == 37.5
    assert [case["case_id"] for case in result["cases"]] == [f"DATASET-{i:04d}" for i in range(1, 9)]
    assert [case["error_code"] for case in result["cases"]] == [
        None, "missing_image", "missing_ground_truth", "ambiguous_image", "ambiguous_ground_truth",
        "duplicate_case_identifier", None, None,
    ]
    assert {path: path.read_bytes() for path in dataset.rglob("*.nii.gz")} == files_before
    serialized = json.dumps(result, allow_nan=False)
    assert "a-valid-identifier-should-stay-private" not in serialized
    assert str(tmp_path) not in serialized


@pytest.mark.parametrize("issue", ["dataset_missing", "dataset_empty"])
def test_no_dataset_or_no_candidates_has_explicit_failed_status(tmp_path, issue):
    dataset = tmp_path / "dataset"
    if issue == "dataset_empty":
        dataset.mkdir()
    result = run_dataset_benchmark(dataset, engine="intensity_otsu", save_in_workspace=False)
    assert result["status"] == "failed"
    assert result["dataset_issue"]["code"] == issue
    assert result["total_cases"] == result["passed_cases"] == 0
    assert result["overall_pass_rate"] == 0


@pytest.mark.parametrize(("issue", "error"), [
    ("unreadable", "invalid_image"), ("4d", "invalid_image"), ("vector", "invalid_image"),
    ("bad_units", "invalid_image"), ("nan_intensity", "invalid_image"), ("no_affine", "invalid_image"),
    ("bad_gt_dtype", "invalid_ground_truth"), ("nan_gt", "invalid_ground_truth"),
    ("wrong_frame", "invalid_ground_truth"), ("displaced_gt", "invalid_ground_truth"),
])
def test_invalid_nifti_inputs_are_rejected_without_a_model(tmp_path, issue, error):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    input_path, gt_path = dataset / "source_image.nii.gz", dataset / "source_gt.nii.gz"
    if issue == "unreadable":
        input_path.write_bytes(b"invalid gzip and NIfTI bytes")
    elif issue == "vector":
        image = sitk.GetImageFromArray(np.ones((8, 9, 10, 3), dtype=np.uint8), isVector=True)
        sitk.WriteImage(image, input_path)
    else:
        path = gt_path if "gt" in issue or issue == "wrong_frame" else input_path
        original = nib.load(path)
        pixels = original.get_fdata()
        image = nib.Nifti1Image(pixels[..., None] if issue == "4d" else pixels, original.affine, original.header)
        image.set_data_dtype(np.float32)
        if issue == "bad_units":
            image.header.set_xyzt_units("meter")
        elif issue == "no_affine":
            image.set_qform(None, code=0)
            image.set_sform(None, code=0)
        elif issue in ("nan_intensity", "nan_gt", "bad_gt_dtype"):
            np.asanyarray(image.dataobj)[0, 0, 0] = 0.5 if issue == "bad_gt_dtype" else np.nan
        elif issue == "wrong_frame":
            image.set_qform(None, code=0)
            image.set_sform(original.affine, code=2)
        elif issue == "displaced_gt":
            transform = original.affine.copy()
            transform[0, 3] += 2
            image.set_qform(None, code=0)
            image.set_sform(transform, code=1)
        nib.save(image, path)
    result = run_dataset_benchmark(dataset, engine="intensity_otsu", save_in_workspace=False)
    assert result["cases"][0]["error_code"] == error
    assert result["status"] == "failed" and result["rows"] == []


@pytest.mark.parametrize(("allow", "outside", "passed"), [
    (False, False, False), (True, False, True), (True, True, False),
])
def test_ground_truth_shared_frame_resampling_requires_opt_in_and_retains_foreground(tmp_path, allow, outside, passed):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    gt_path = dataset / "source_gt.nii.gz"
    source = sitk.ReadImage(gt_path)
    expanded = np.pad(sitk.GetArrayFromImage(source), ((0, 0), (0, 0), (2, 2)))
    if outside:
        expanded[2, 2, 0] = 1
    origin = source.GetOrigin()
    spacing = source.GetSpacing()
    shifted = label_image(expanded, origin=(origin[0] - 2 * spacing[0], *origin[1:]), spacing=spacing)
    sitk.WriteImage(shifted, gt_path)
    result = run_dataset_benchmark(
        dataset, engine="intensity_otsu", options=DatasetOptions(allow_gt_resampling=allow), save_in_workspace=False,
    )
    if passed:
        assert result["cases"][0]["ground_truth_resampled"] is True
        assert result["rows"][0]["dice"] == 1
        assert result["rows"][0]["vol_gt_mm3"] == pytest.approx(64 * 0.7 * 1.2 * 2.1, abs=1e-4)
    else:
        assert result["cases"][0]["error_code"] == "invalid_ground_truth"
        expected = "outside" if outside else "authorized"
        assert expected in result["cases"][0]["detail"]


def test_anisotropic_msds_and_hd95_use_pooled_directed_physical_distances():
    truth = np.zeros((7, 7, 8), dtype=np.uint16)
    truth[2, 3, 2] = 1
    prediction = truth.copy()
    prediction[2, 3, 5] = 1
    spacing = (2.0, 3.0, 4.0)
    row, = compute_segmentation_metrics(label_image(prediction, spacing=spacing), label_image(truth, spacing=spacing))
    assert row["dice"] == pytest.approx(2 / 3)
    assert row["vol_gt_mm3"] == 24 and row["vol_pred_mm3"] == 48
    assert row["vol_err_pct"] == 100
    # Pred -> truth [0, 6mm]; truth -> pred [0]. Pooled list [0, 0, 6].
    assert row["msd_mm"] == 2
    assert row["hd95_mm"] == pytest.approx(5.4)

    prediction[:] = 0
    prediction[3, 4, 3] = 1
    row, = compute_segmentation_metrics(label_image(prediction, spacing=spacing), label_image(truth, spacing=spacing))
    assert row["dice"] == 0
    assert row["msd_mm"] == row["hd95_mm"] == pytest.approx(np.sqrt(2**2 + 3**2 + 4**2))
    assert row["vol_err_pct"] == 0


def test_empty_and_declared_required_structures_never_score_a_success():
    empty = label_image(np.zeros((3, 4, 5), dtype=np.uint16))
    assert compute_segmentation_metrics(empty, empty) == []
    row, = compute_segmentation_metrics(empty, empty, {4: "required_structure"})
    assert row["metric_status"] == "missing_both"
    for key in ("dice", "msd_mm", "hd95_mm", "vol_err_pct"):
        assert row[key] is None and row["target_outcomes"][key] is None
    assert row["passed_all_targets"] is False
    assert row["vol_gt_mm3"] == row["vol_pred_mm3"] == 0
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("mapping", [{0: "background"}, {-1: "bad"}, {1: "", 2: "other"},
                                    {1: "duplicate", 2: "duplicate"}, {True: "bad"}, {2: "wrong_id"}])
def test_invalid_or_incomplete_ground_truth_mappings_fail(mapping):
    image = label_image(np.ones((2, 3, 4), dtype=np.uint16))
    with pytest.raises(ValueError, match="[Cc]lass map"):
        compute_segmentation_metrics(image, image, mapping)


def test_pass_evaluation_uses_unrounded_near_threshold_dice():
    truth = np.zeros(35000, dtype=np.uint16)
    prediction = truth.copy()
    truth[:30000] = 1
    prediction[3001:33001] = 1
    row, = compute_segmentation_metrics(label_image(prediction.reshape(35, 100, 10)),
                                        label_image(truth.reshape(35, 100, 10)))
    assert row["dice"] == pytest.approx(26999 / 30000)
    assert round(row["dice"], 4) == 0.90
    assert row["target_outcomes"]["dice"] is False
    assert row["passed_all_targets"] is False


def test_case_accounting_is_independent_of_structure_counts(tmp_path, monkeypatch):
    from app.validation import run_benchmark

    dataset = tmp_path / "dataset"
    for name in ("a-exact", "b-two-labels", "c-processing-error"):
        write_pair(dataset / name)
    truth_path = dataset / "b-two-labels" / "gt.nii.gz"
    original = sitk.ReadImage(truth_path)
    labels = sitk.GetArrayFromImage(original)
    labels[5:7, 5:7, 5:7] = 2
    truth = sitk.GetImageFromArray(labels)
    truth.CopyInformation(original)
    sitk.WriteImage(truth, truth_path)
    execute = run_benchmark.execute_segmentation

    def fail_one(plan):
        if plan.report.case_id == "DATASET-0003":
            raise RuntimeError("this internal traceback must stay private")
        return execute(plan)

    monkeypatch.setattr(run_benchmark, "execute_segmentation", fail_one)
    result = run_dataset_benchmark(dataset, engine="intensity_otsu", save_in_workspace=False)
    assert result["status"] == "partial"
    assert (result["discovered_cases"], result["evaluated_cases"], result["processing_failures"]) == (3, 2, 1)
    assert (result["passed_cases"], result["failed_cases"], result["rejected_cases"]) == (1, 2, 0)
    assert (result["evaluated_structures"], result["passed_structures"], result["failed_structures"]) == (3, 2, 1)
    assert result["overall_pass_rate"] == 33.3
    assert result["cases"][1]["status"] == "failed"
    assert result["cases"][2]["status"] == "processing_failed"
    assert result["undefined_metrics"] == 2
    assert result["rows"][2]["metric_status"] == "missing_prediction"
    assert result["rows"][2]["vol_err_pct"] == 100
    assert "internal traceback" not in json.dumps(result, allow_nan=False)


def test_case_runtime_target_does_not_change_structure_accuracy_counts(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    write_pair(dataset, flat=True)
    times = iter([10.0, 310.00001])
    monkeypatch.setattr("app.validation.run_benchmark.time", SimpleNamespace(perf_counter=times.__next__))
    result = run_dataset_benchmark(dataset, engine="intensity_otsu", save_in_workspace=False)
    assert result["status"] == "completed"
    assert result["passed_cases"] == 0 and result["failed_cases"] == 1
    assert result["passed_structures"] == 1 and result["failed_structures"] == 0
    assert result["cases"][0]["runtime_passed"] is False
    assert result["rows"][0]["passed_accuracy_targets"] is True
    assert result["rows"][0]["passed_all_targets"] is False


def test_analytical_sphere_respects_oblique_reference_axes():
    from app.validation.run_benchmark import _build_analytical_sphere_image

    image = label_image(np.zeros((5, 6, 7), dtype=np.uint16), spacing=(1, 2, 3), origin=(-10, 12, -5))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    # Index (3, 2, 1) maps to origin + (-4, 3, 3). A 1.1 mm radius includes
    # the two X-index neighbours only, independently of the image data.
    truth = _build_analytical_sphere_image(image, [-14, 15, -2], 1.1)
    locations = np.argwhere(sitk.GetArrayFromImage(truth))
    np.testing.assert_array_equal(locations, [[1, 2, 2], [1, 2, 3], [1, 2, 4]])
    assert truth.GetDirection() == image.GetDirection()
