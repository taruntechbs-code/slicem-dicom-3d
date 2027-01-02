import numpy as np
import pytest
import trimesh

from app.core.mesh import MAX_SMOOTHING_VOXEL_FRACTION, _adaptive_smoothing, _prefer_reference
from app.core.mesh_validation import validate_mesh
from app.validation.mesh_accuracy import run_mesh_accuracy, score_surface


def test_exact_box_reference_and_sampling_are_physical():
    box = trimesh.creation.box(extents=(4, 6, 8))
    box.apply_translation((12, -20, 37))
    scores = score_surface(box, np.array([12, -20, 37]), np.eye(3), (2, 3, 4), box=True)
    assert scores["sample_max_mm"] == pytest.approx(0)
    assert scores["signed_volume_mm3"] == pytest.approx(192)
    assert scores["signed_volume_error_pct"] == pytest.approx(0)


def test_measured_face_reduction_gate_preserves_eligible_geometry():
    box = trimesh.creation.box()
    initial = validate_mesh(box.vertices, box.faces)
    opened = validate_mesh(box.vertices, box.faces[:-1])
    scaled = validate_mesh(box.vertices * 0.98, box.faces)
    unchanged = validate_mesh(box.vertices + [2, 5, 8], box.faces)
    assert "topology" in _prefer_reference(initial, opened)
    assert "drift" in _prefer_reference(initial, scaled)
    unmeasurable = initial.model_copy(update={"volume_measurement_status": "unavailable"})
    assert "unavailable" in _prefer_reference(initial, unmeasurable)
    assert _prefer_reference(initial, unchanged) is None
    assert _prefer_reference(opened, initial) is None


def test_adaptive_smoothing_caps_an_outlier_without_discarding_safe_motion():
    raw = trimesh.creation.icosphere(subdivisions=2, radius=12)
    raw_points = raw.vertices.copy()
    spacing = (0.5, 1.0, 2.0)
    proposed = raw.vertices.copy()
    proposed[0] += (0.5, 0.0, 1.5)
    proposed[1] += (0.0, 0.15, 0.0)

    initial = validate_mesh(raw.vertices, raw.faces)
    smoothed, warning = _adaptive_smoothing(raw, proposed, spacing, initial)
    shifts = np.linalg.norm((smoothed.vertices - raw.vertices) / spacing, axis=1)
    assert warning is None
    assert shifts[0] == pytest.approx(MAX_SMOOTHING_VOXEL_FRACTION)
    assert shifts.max() <= MAX_SMOOTHING_VOXEL_FRACTION
    assert smoothed.vertices[1] == pytest.approx(proposed[1])
    assert np.array_equal(smoothed.faces, raw.faces)
    assert np.array_equal(raw.vertices, raw_points)


def test_adaptive_smoothing_backs_off_before_excessive_volume_drift():
    raw = trimesh.creation.icosphere(subdivisions=2, radius=12)
    initial = validate_mesh(raw.vertices, raw.faces)
    proposed = raw.vertices * 0.93

    smoothed, warning = _adaptive_smoothing(raw, proposed, (1.0, 1.0, 1.0), initial)
    final = validate_mesh(smoothed.vertices, smoothed.faces)
    displacement = np.linalg.norm(smoothed.vertices - raw.vertices, axis=1)
    assert warning is None
    assert 0 < displacement.max() < 0.75
    assert final.signed_volume_mm3 < initial.signed_volume_mm3
    assert final.signed_volume_mm3 >= 0.98 * initial.signed_volume_mm3
    assert final.face_component_count == initial.face_component_count
    assert final.validation_status == initial.validation_status == "passed"


def test_adaptive_smoothing_dampens_a_local_fold_without_weakening_other_vertices():
    raw = trimesh.creation.box(extents=(4, 4, 4)).subdivide().subdivide().subdivide()
    fold, = np.flatnonzero(np.all(raw.vertices == (2, 0, 0), axis=1))
    safe, = np.flatnonzero(np.all(raw.vertices == (-2, 0, 0), axis=1))
    proposed = raw.vertices.copy()
    proposed[fold, 1] += 0.7
    proposed[safe, 2] += 0.15

    initial = validate_mesh(raw.vertices, raw.faces)
    smoothed, warning = _adaptive_smoothing(raw, proposed, (1.0, 1.0, 1.0), initial)
    alignment = np.einsum("ij,ij->i", raw.face_normals, smoothed.face_normals)
    assert warning is None
    assert 0.0 < smoothed.vertices[fold, 1] < proposed[fold, 1]
    assert smoothed.vertices[safe] == pytest.approx(proposed[safe])
    assert np.all(alignment > 0)
    assert np.array_equal(smoothed.faces, raw.faces)


def test_stagewise_benchmark_includes_independent_holdout_and_preserves_voxel_grid():
    result = run_mesh_accuracy(include_profiles=True)
    assert len(result["results"]) == 12
    assert {r["fixture"] for r in result["results"]} >= {"oblique-box", "holdout-small-sphere"}
    for row in result["results"]:
        for stage in ("extraction", "smoothing", "repair", "final"):
            assert row["stages"][stage]["triangles"] > 0
            assert row["stages"][stage]["self_intersection"] == "not_checked"
        assert row["stages"]["final"]["topology"] == "passed"
    for fixture in {r["fixture"] for r in result["results"]}:
        assert len({r["voxel_volume_mm3"] for r in result["results"] if r["fixture"] == fixture}) == 1

    legacy_box = next(row for row in result["results"] if row["fixture"] == "oblique-box" and row["setting"] == "published")
    assert legacy_box["voxel_volume_error_pct"] == pytest.approx(17.848958333)
    assert legacy_box["stages"]["extraction"]["signed_volume_error_pct"] > 17
    phases = result["box_grid_phase_sweep"]
    assert len({row["grid_phase_voxels_per_axis"] for row in phases}) == 8
    for row in phases:
        assert row["stages"]["final"]["reference_volume_mm3"] == 6048
        assert row["stages"]["final"]["topology"] == "passed"
        assert abs(row["voxel_volume_error_pct"]) < 4
        assert abs(row["stages"]["final"]["signed_volume_error_pct"]) < 4

    sphere = {r["setting"]: r for r in result["reconstruction_profiles"] if r["fixture"] == "sphere"}
    for row in sphere.values():
        assert row["stages"]["smoothing_accepted"]["topology"] == "passed"
        assert row["stages"]["final"]["topology"] == "passed"
    assert sphere["high_quality"]["stages"]["final"]["triangles"] >= sphere["balanced"]["stages"]["final"]["triangles"]
