"""Synthetic cases exercising the segmentation boundary without external inference."""

import json
import io
from pathlib import Path
import subprocess
import zipfile
import re
import zlib

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import CTImageStorage
import pytest
import SimpleITK as sitk

from app import config
from app.core.geometry import analyze_dicom_series, correct_volume_geometry
from app.core.phantoms import generate_sphere_phantom
from app.core.segment import run_segmentation
from app.main import app
from .test_ingestion_integrity import SOP_CLASSES, _classic, _enhanced


OBLIQUE = np.array([[0.36, -0.8, -0.48], [0.48, 0.6, -0.64], [0.8, 0, 0.6]])
ORIGIN = np.array([-10, -20, -30], dtype=float)


def make_case(tmp_path, modality="CT", *, unit="HU", geometry_modality=None, case_id="synthetic", basis=None):
    case = tmp_path / case_id
    case.mkdir()
    report = {
        "case_id": case_id, "created_at": "2026-01-01T00:00:00Z", "status": "pending",
        "scan": {"modality": modality, "slice_count": 8, "rows": 8, "cols": 8,
                 "pixel_spacing_mm": [1, 1], "intensity_unit": unit},
        "geometry": {"status": "PASS", "slices_reordered": False},
        "motion": {"status": "PASS", "applied": False, "flagged": False},
        "segmentation": {"status": "PENDING"},
    }
    (case / "report.json").write_text(json.dumps(report))
    (case / "geometry_meta.json").write_text(json.dumps({
        "modality": modality if geometry_modality is None else geometry_modality,
        "intensity_unit": unit,
    }))
    data = np.full((8, 8, 8), -900, dtype=np.float32)
    data[1:4, 1:4, 1:4] = 420
    image = sitk.GetImageFromArray(data)
    image.SetOrigin(ORIGIN.tolist())
    if basis is not None:
        image.SetDirection(basis.ravel().tolist())
    sitk.WriteImage(image, case / "volume_iso.nii.gz")
    return case, image


def output_mock(monkeypatch, image, *, values=None, origin=None, direction=None, writer=None):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        path = Path(cmd[cmd.index("-o") + 1])
        if writer is not None:
            writer(path)
        else:
            data = np.zeros((8, 8, 8), dtype=np.float32) if values is None else values
            if values is None:
                data[1:4, 1:4, 1:4] = 5
            result = sitk.GetImageFromArray(data)
            result.CopyInformation(image)
            if origin is not None:
                result.SetOrigin(origin)
            if direction is not None:
                result.SetDirection(direction)
            sitk.WriteImage(result, path)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.parametrize(("modality", "engine", "task", "expected"), [
    ("MRI", "totalsegmentator_fast", "total", "incompatible"),
    ("CT", "totalsegmentator_full", "arbitrary", "task"),
    ("PT", "ct_bone_threshold", None, "requires CT"),
    ("MRI", "ct_bone_threshold", None, "requires CT"),
    ("NM", "ct_bone_threshold", None, "requires CT"),
    ("CBCT", "ct_bone_threshold", None, "requires CT"),
    ("UNKNOWN", "totalsegmentator_fast", None, "modality"),
    ("PET", "totalsegmentator_fast", "total", "modality"),
    ("NM", "totalsegmentator_full", "total_mr", "modality"),
    ("CBCT", "totalsegmentator_fast", "total", "modality"),
    ("CT", "totalsegmentator_full", "total_mr", "incompatible"),
    ("MRI", "totalsegmentator_full", "breasts", "incompatible"),
    ("CT", "totalsegmentator_fast", "breasts", "fast mode"),
    ("CT", "totalsegmentator_fast", "heartchambers_highres", "fast mode"),
    ("CT", "totalsegmentator_full", "", "task"),
    ("CT", "totalsegmentator_full", " total ", "task"),
    ("CT", "intensity_otsu", "", "overrides"),
    ("CT", "nnunet_custom", None, "unavailable"),
    ("CT", "unregistered_engine", None, "Unsupported"),
])
def test_invalid_selection_precedes_model_execution(tmp_path, monkeypatch, modality, engine, task, expected):
    case, image = make_case(tmp_path, modality, unit="HU" if modality == "CT" else None)
    calls = output_mock(monkeypatch, image)
    with pytest.raises(ValueError, match=expected):
        run_segmentation(case, engine=engine, task=task)
    assert calls == []
    assert not (case / "labels.nii.gz").exists()


def test_conflicting_persisted_modalities_fail_before_model(tmp_path, monkeypatch):
    case, image = make_case(tmp_path, geometry_modality="MRI")
    calls = output_mock(monkeypatch, image)
    with pytest.raises(ValueError, match="[Cc]onflict.*modality"):
        run_segmentation(case, engine="totalsegmentator_fast")
    assert calls == []


def test_equal_size_translated_model_output_requires_coverage(tmp_path, monkeypatch):
    case, image = make_case(tmp_path)
    calls = output_mock(monkeypatch, image, origin=(-9, -20, -30))
    with pytest.raises(RuntimeError, match="[Aa]lign"):
        run_segmentation(case, engine="totalsegmentator_fast")
    assert len(calls) == 1
    assert not (case / "labels.nii.gz").exists()


def test_fractional_labels_fail_before_publication(tmp_path, monkeypatch):
    case, image = make_case(tmp_path)
    labels = np.full((8, 8, 8), 5.5, dtype=np.float32)
    output_mock(monkeypatch, image, values=labels)
    with pytest.raises(RuntimeError, match="integer"):
        run_segmentation(case, engine="totalsegmentator_fast")
    assert not (case / "labels.nii.gz").exists()


def test_generic_ct_rejects_hu_threshold(tmp_path):
    case, _ = make_case(tmp_path, unit="generic")
    with pytest.raises(ValueError, match="HU calibration"):
        run_segmentation(case, engine="ct_bone_threshold")


@pytest.mark.parametrize(("modality", "canonical", "identifier", "display"), [
    ("PET", "PT", "high_uptake_region", "High-intensity region (threshold-based)"),
    ("SPECT", "NM", "high_uptake_region", "High-intensity region (threshold-based)"),
    ("CBCT", "CBCT", "volumetric_anatomy", "Threshold-segmented region"),
])
def test_nonmodel_fallback_uses_neutral_display_name(tmp_path, monkeypatch, modality, canonical, identifier, display):
    case, image = make_case(tmp_path, modality, unit="generic", geometry_modality=canonical)
    calls = output_mock(monkeypatch, image)
    report = run_segmentation(case, engine="totalsegmentator_fast")
    assert calls == []
    assert report.scan.modality == canonical
    assert report.scan.intensity_unit == "generic"
    assert report.segmentation.model_used == "intensity_otsu"
    assert report.segmentation.requested_engine == "totalsegmentator_fast"
    assert report.structures[0].name == identifier
    assert report.structures[0].display_name == display
    assert report.structures[0].tissue_composition is None


@pytest.mark.parametrize(("modality", "engine", "task", "selected", "label", "expected"), [
    ("CT", "totalsegmentator_fast", None, "total", 5, "liver"),
    ("CT", "totalsegmentator_full", "total", "total", 5, "liver"),
    (" MR ", "totalsegmentator_fast", None, "total_mr", 22, "heart"),
    ("MRI", "totalsegmentator_full", "total_mr", "total_mr", 22, "heart"),
    ("CT", "totalsegmentator_full", "breasts", "breasts", 1, "breast"),
    ("CT", "totalsegmentator_full", "heartchambers_highres", "heartchambers_highres", 5, "heart_ventricle_right"),
])
def test_model_cli_and_task_specific_labels(tmp_path, monkeypatch, modality, engine, task, selected, label, expected):
    monkeypatch.setenv("TOTALSEG_HOME_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"license_number": "test-fixture"}))
    case, image = make_case(tmp_path, modality, unit="HU" if modality == "CT" else "generic")
    labels = np.zeros((8, 8, 8), dtype=np.uint16)
    labels[1:4, 1:4, 1:4] = label
    calls = output_mock(monkeypatch, image, values=labels)
    result = run_segmentation(case, engine=engine, task=task)
    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[cmd.index("-ta") + 1] == selected
    assert ("--fast" in cmd) == engine.endswith("_fast")
    assert {"--ml", "--nr_thr_saving", "--nr_thr_resamp"} <= set(cmd)
    assert "--license_number" not in cmd and "test-fixture" not in cmd
    assert result.segmentation.task == selected
    assert [(st.id, st.name, st.display_name) for st in result.structures] == [(label, expected, None)]
    if modality != "CT":
        assert result.scan.modality == "MRI"
        assert result.structures[0].tissue_composition is None
    assert not list(case.glob(".totalseg-*"))


@pytest.mark.parametrize(("task", "subset", "message"), [
    ("heartchambers_highres", None, "requires a license"),
    ("breasts", ["breast"], "ROI subsets"),
    ("total", ["pulmonary_artery"], "class unavailable"),
    ("total", ["--fast"], "class unavailable"),
])
def test_license_and_roi_checks(tmp_path, monkeypatch, task, subset, message):
    monkeypatch.setenv("TOTALSEG_HOME_DIR", str(tmp_path))
    monkeypatch.setenv("TOTALSEG_LICENSE_KEY", "ignored-fixture")
    case, image = make_case(tmp_path)
    calls = output_mock(monkeypatch, image)
    with pytest.raises(ValueError, match=message):
        run_segmentation(case, engine="totalsegmentator_full", task=task, roi_subset=subset)
    assert calls == []


@pytest.mark.parametrize("bad_modality", ["CT HEAD", "PET-CT", "PTX", "MR/O", ["CT"]])
def test_malformed_geometry_modality_cannot_enable_model(tmp_path, monkeypatch, bad_modality):
    case, image = make_case(tmp_path, geometry_modality=bad_modality)
    calls = output_mock(monkeypatch, image)
    with pytest.raises(ValueError, match="modality"):
        run_segmentation(case, engine="totalsegmentator_full")
    assert calls == []


def test_missing_modality_recovers_known_identity_or_uses_generic_policy(tmp_path, monkeypatch):
    case, image = make_case(tmp_path, "UNKNOWN", geometry_modality="MR", unit=None)
    report_path = case / "report.json"
    report = json.loads(report_path.read_text())
    del report["scan"]["modality"]
    report_path.write_text(json.dumps(report))
    calls = output_mock(monkeypatch, image)
    result = run_segmentation(case, engine="totalsegmentator_fast")
    assert result.scan.modality == "MRI"
    assert calls[0][calls[0].index("-ta") + 1] == "total_mr"

    unknown, unknown_image = make_case(tmp_path, "UNKNOWN", unit=None, case_id="unknown")
    (unknown / "geometry_meta.json").unlink()
    calls = output_mock(monkeypatch, unknown_image)
    result = run_segmentation(unknown, engine="intensity_otsu")
    assert result.scan.modality == "UNKNOWN" and result.scan.intensity_unit == "generic"
    assert result.structures[0].display_name == "Threshold-segmented region"
    assert calls == []


def test_only_internal_phantom_generation_provides_provenance(tmp_path):
    raw = tmp_path / "raw"
    generate_sphere_phantom(raw, matrix_size=(9, 20, 20), radius_mm=4)
    untrusted = tmp_path / "phantom-in-case-name"
    trusted = tmp_path / "generated"
    for case, internal in [(untrusted, False), (trusted, True)]:
        ingest = analyze_dicom_series(raw, case, case.name, synthetic_phantom=internal)
        assert ingest.scan.intensity_unit == "HU"
        correct_volume_geometry(case)
        result = run_segmentation(case)
        assert result.structures[0].name == ("phantom_sphere" if internal else "tissue_volume")
        assert (case / "phantom_truth.json").is_file() == internal


def nifti_image(data, origin=ORIGIN, direction=np.eye(3), spacing=(1, 1, 1)):
    """Create NIfTI XYZ data with an independently specified RAS affine."""
    affine = np.eye(4)
    affine[:3, :3] = direction * spacing
    affine[:3, 3] = origin
    affine[:2, :] *= -1  # LPS patient coordinates to NIfTI RAS
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    image.set_sform(affine, code="scanner")
    return image


@pytest.mark.parametrize("geometry", [
    "identical", "roundoff", "rotated", "same_size_shifted", "larger_shifted", "finer", "coarser",
])
def test_oblique_asymmetric_landmark_alignment(tmp_path, monkeypatch, record_property, geometry):
    case, ref = make_case(tmp_path, basis=OBLIQUE)
    expected_indices = {1: (2, 1, 3), 5: (5, 4, 2), 6: (3, 5, 5)}
    origin, basis, spacing, size = ORIGIN, OBLIQUE, 1.0, 8
    source_indices = expected_indices
    voxel_displacement = 0.0
    if geometry == "roundoff":
        origin = ORIGIN + [0.000025, -0.000025, 0]
    elif geometry == "rotated":
        # Source (+i,+j,+k) maps to reference (7-j,i,k).
        basis = OBLIQUE[:, [1, 0, 2]] * [1, -1, 1]
        origin = ORIGIN + 7 * OBLIQUE[:, 0]
        source_indices = {label: (y, 7 - x, z) for label, (x, y, z) in expected_indices.items()}
    elif geometry == "same_size_shifted":
        # Wider voxels allow the shifted grid to cover the complete domain.
        spacing = 1.125
        origin = ORIGIN + OBLIQUE @ [-0.4375, -0.4375, -0.4375]
        voxel_displacement = max(
            float(np.linalg.norm(np.array(ijk) * 0.125 - 0.4375)) for ijk in expected_indices.values()
        )
    elif geometry == "larger_shifted":
        origin = ORIGIN + OBLIQUE @ [-2, -1, -1]
        size = 12
        source_indices = {label: (x + 2, y + 1, z + 1) for label, (x, y, z) in expected_indices.items()}
    elif geometry == "finer":
        origin = ORIGIN + OBLIQUE @ [-0.3, -0.3, -0.3]
        spacing, size = 0.5, 17
        source_indices = {label: (2*x + 1, 2*y + 1, 2*z + 1) for label, (x, y, z) in expected_indices.items()}
        voxel_displacement = float(np.sqrt(3) * 0.2)
    elif geometry == "coarser":
        origin = ORIGIN + OBLIQUE @ [0.5, 0.5, 0.5]
        spacing, size = 2.0, 4
        source_indices = {1: (1, 0, 1), 5: (2, 2, 1), 6: (1, 2, 2)}
        expected_indices = {label: tuple(2*v + 0.5 for v in ijk) for label, ijk in source_indices.items()}

    labels = np.zeros((size,) * 3, dtype=np.uint16)
    for label, ijk in source_indices.items():
        labels[ijk] = label

    def writer(path):
        nib.save(nifti_image(labels, origin, basis, (spacing,) * 3), path)

    if geometry in {"identical", "roundoff"}:
        def unexpected_resampling(*args, **kwargs):
            pytest.fail("Matching physical grids must bypass resampling")

        monkeypatch.setattr("app.core.label_alignment.resample_label_to_reference", unexpected_resampling)
    calls = output_mock(monkeypatch, ref, writer=writer)
    report = run_segmentation(case, engine="totalsegmentator_fast")
    assert len(calls) == 1 and report.segmentation.status == "PASS"
    output = sitk.ReadImage(case / "labels.nii.gz")
    assert output.GetSize() == ref.GetSize()
    np.testing.assert_allclose(output.GetOrigin(), ORIGIN, atol=1e-4, rtol=0)
    np.testing.assert_allclose(output.GetDirection(), OBLIQUE.ravel(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(output.GetSpacing(), (1, 1, 1), atol=1e-5, rtol=0)
    values = sitk.GetArrayFromImage(output).T
    assert output.GetPixelID() == sitk.sitkUInt16
    assert set(np.unique(values)) == {0, 1, 5, 6}
    grid_error = []
    sampling_error = []
    for label, ijk in expected_indices.items():
        occupied = np.argwhere(values == label)
        assert len(occupied) == (8 if geometry == "coarser" else 1)
        np.testing.assert_allclose(occupied.mean(axis=0), ijk, atol=0, rtol=0)
        expected_mm = ORIGIN + OBLIQUE @ ijk
        points = np.array([output.TransformIndexToPhysicalPoint(tuple(int(i) for i in p)) for p in occupied])
        center = points.mean(axis=0)
        grid_error.append(float(np.linalg.norm(center - expected_mm)))
        source_mm = origin + basis @ (np.array(source_indices[label]) * spacing)
        sampling_error.append(float(np.linalg.norm(center - source_mm)))
    assert max(grid_error) <= 1e-4
    assert max(sampling_error) <= voxel_displacement + 1e-4
    record_property("max_reference_landmark_error_mm", max(grid_error))
    record_property("max_source_to_output_centroid_mm", max(sampling_error))


@pytest.mark.parametrize(("issue", "expected"), [
    ("partial", "cover"), ("disjoint", "cover"), ("oblique_crop", "cover"),
    ("reflection", "reflected"), ("missing", "no coded"), ("conflict", "disagree"),
    ("shear", "non-orthogonal"), ("singular", "invalid spacing"), ("nan_affine", "non-finite"),
    ("metres", "millimetres"), ("unspecified_units", "millimetres"),
    ("template_space", "template space"), ("4d", "scalar 3D"), ("vector", "scalar 3D"),
])
def test_reject_unestablished_external_coordinates(tmp_path, monkeypatch, issue, expected):
    case, ref = make_case(tmp_path, basis=OBLIQUE)
    values = np.full((8, 8, 8), 5, dtype=np.uint16)

    def writer(path):
        origin, basis, spacing = ORIGIN, OBLIQUE.copy(), (1, 1, 1)
        if issue == "partial":
            origin = ORIGIN + OBLIQUE[:, 0] * 4
        elif issue == "disjoint":
            origin = ORIGIN + OBLIQUE[:, 0] * 9
        elif issue == "oblique_crop":
            # The larger rotated cube covers the reference LPS bounding box
            # and still excludes some corners in the true oriented domain.
            c = np.sqrt(0.5)
            basis = OBLIQUE @ np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])
            spacing = (1.2,) * 3
            origin = ORIGIN + (OBLIQUE - 1.2 * basis) @ [3.5, 3.5, 3.5]
            assert np.all(1.2 * np.sum(np.abs(basis), axis=1) >= np.sum(np.abs(OBLIQUE), axis=1))
        elif issue == "reflection":
            basis[:, 0] *= -1
            origin = ORIGIN + OBLIQUE[:, 0] * 7
        elif issue == "shear":
            basis[:, 0] += 0.1 * basis[:, 1]

        if issue == "vector":
            vector = sitk.GetImageFromArray(np.stack([values, values], axis=-1), isVector=True)
            sitk.WriteImage(vector, path)
            return
        image = nifti_image(values[..., None] if issue == "4d" else values, origin, basis, spacing)
        if issue == "missing":
            image.set_sform(None, code=0)
            image.set_qform(None, code=0)
        elif issue == "conflict":
            affine = image.affine.copy()
            affine[0, 3] += 2
            image.set_qform(affine, code="scanner")
        elif issue == "metres":
            image.header.set_xyzt_units("meter")
        elif issue == "unspecified_units":
            image.header.set_xyzt_units("unknown")
        elif issue == "template_space":
            image.set_sform(image.affine, code="mni")
        elif issue in {"nan_affine", "singular"}:
            # Modify the serialized header; nibabel refuses a degenerate
            # transform if asked to derive a quaternion from it.
            image.header["srow_x"][0] = np.nan if issue == "nan_affine" else 0
            if issue == "singular":
                for row in ("srow_y", "srow_z"):
                    image.header[row][0] = 0
            image = nib.Nifti1Image(values, None, header=image.header)
        nib.save(image, path)

    calls = output_mock(monkeypatch, ref, writer=writer)
    with pytest.raises(RuntimeError, match=expected):
        run_segmentation(case, engine="totalsegmentator_full")
    assert len(calls) == 1
    assert not (case / "labels.nii.gz").exists()
    assert not (case / "labels_meta.json").exists()
    assert not list(case.glob(".totalseg-*"))


@pytest.mark.parametrize(("value", "task", "reason"), [
    (0, "total", "no foreground"), (-1, "total", "between 0 and 65535"),
    (0.1, "total", "integer"), (np.nan, "total", "finite"), (np.inf, "total", "finite"),
    (256, "total", "class map"), (65536, "total", "between 0 and 65535"),
    (5, "breasts", "class map"),
])
def test_model_voxel_integrity(tmp_path, monkeypatch, value, task, reason):
    case, ref = make_case(tmp_path)
    data = np.full((8, 8, 8), value, dtype=np.float64)
    output_mock(monkeypatch, ref, writer=lambda p: nib.save(nifti_image(data), p))
    before = (case / "report.json").read_bytes()
    with pytest.raises(RuntimeError, match=reason):
        run_segmentation(case, engine="totalsegmentator_full", task=task)
    assert not (case / "labels.nii.gz").exists()
    assert (case / "report.json").read_bytes() == before


def test_large_valid_class_id_survives_alignment_and_cleanup(tmp_path, monkeypatch):
    from totalsegmentator.registry import class_map

    monkeypatch.setitem(class_map, "total", {513: "test_class"})
    case, ref = make_case(tmp_path)
    data = np.zeros((10, 10, 10), dtype=np.uint16)
    data[2:4, 2:4, 2:4] = 513
    output_mock(monkeypatch, ref, writer=lambda p: nib.save(nifti_image(data, ORIGIN - 1), p))
    result = run_segmentation(case, engine="totalsegmentator_full")
    persisted = sitk.ReadImage(case / "labels.nii.gz")
    assert result.structures[0].id == 513
    assert persisted.GetPixelID() == sitk.sitkUInt16
    assert persisted.GetPixel(1, 1, 1) == 513
    assert set(np.unique(sitk.GetArrayFromImage(persisted))) == {0, 513}


@pytest.mark.parametrize(("modality", "rescale_type", "expected_unit"), [
    ("CT", "HU", "HU"), ("CT", None, "HU"), ("CT", "US", "generic"),
    ("MR", "HU", "generic"), ("PT", "HU", "generic"), ("NM", "HU", "generic"),
    ("CBCT", "HU", "generic"),
])
def test_dicom_pixel_calibration_and_correction_background(tmp_path, modality, rescale_type, expected_unit):
    raw, case = tmp_path / "raw", tmp_path / "case"
    files = _classic(raw, modality, order=(0, 1, 3), sop_class=SOP_CLASSES.get(modality, CTImageStorage))
    for index, path in enumerate(files):
        ds = pydicom.dcmread(path)
        if index == 2:
            ds.ImagePositionPatient = [0, 0, 7.6]
        ds.RescaleSlope, ds.RescaleIntercept = "2", "-700"
        if rescale_type is not None:
            ds.RescaleType = rescale_type
        ds.save_as(path, enforce_file_format=True)
    report = analyze_dicom_series(raw, case, "synthetic-calibration")
    assert report.scan.intensity_unit == expected_unit
    raw_data = np.load(case / "volume_raw.npy")
    np.testing.assert_array_equal(raw_data[:, 0, 0], [-710, -690, -650])
    corrected, metadata = correct_volume_geometry(case, isotropic_spacing_mm=1)
    assert metadata["calibrated_hu"] == (expected_unit == "HU")
    assert corrected.GetPixel(0, 0, corrected.GetSize()[2] - 1) == (-1000 if expected_unit == "HU" else -710)


@pytest.mark.parametrize(("scope", "units", "expected"), [
    ("shared", ["HU"] * 3, "HU"), ("per-frame", ["HU"] * 3, "HU"),
    ("per-frame", ["HU", "US", "HU"], "generic"),
    ("per-frame", ["HU", None, "HU"], "generic"),
])
def test_enhanced_ct_calibration_checks_each_frame(tmp_path, scope, units, expected):
    raw, case = tmp_path / "raw", tmp_path / "case"
    raw.mkdir()
    path = raw / "enhanced.dcm"
    ds = _enhanced(path)
    groups = ds.SharedFunctionalGroupsSequence if scope == "shared" else ds.PerFrameFunctionalGroupsSequence
    for index, group in enumerate(groups):
        transform = Dataset()
        transform.RescaleSlope = str(index + 1)
        transform.RescaleIntercept = "-1000"
        if units[index] is not None:
            transform.RescaleType = units[index]
        group.PixelValueTransformationSequence = Sequence([transform])
    ds.save_as(path, enforce_file_format=True)
    report = analyze_dicom_series(raw, case, "enhanced-calibration")
    assert report.scan.intensity_unit == expected
    expected_pixels = [-999, -998, -997] if scope == "shared" else [-999, -996, -991]
    np.testing.assert_array_equal(np.load(case / "volume_raw.npy")[:, 0, 0], expected_pixels)


def test_ct_without_transform_evidence_and_multienergy_are_generic(tmp_path):
    for name in ("missing-transform", "multienergy"):
        raw = tmp_path / name
        files = _classic(raw)
        if name == "multienergy":
            for path in files:
                ds = pydicom.dcmread(path)
                ds.RescaleSlope, ds.RescaleIntercept = "1", "-1024"
                ds.MultienergyCTAcquisition = "YES"
                ds.save_as(path, enforce_file_format=True)
        report = analyze_dicom_series(raw, tmp_path / f"{name}-case", name)
        assert report.scan.intensity_unit == "generic"


def test_conflicting_units_do_not_enable_hu_processing(tmp_path):
    case, _ = make_case(tmp_path)
    path = case / "geometry_meta.json"
    path.write_text(json.dumps({"modality": "CT", "intensity_unit": "generic"}))
    with pytest.raises(ValueError, match="Conflicting persisted intensity calibration"):
        run_segmentation(case, engine="ct_bone_threshold")


def test_api_rejects_overrides_and_preserves_existing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    case, image = make_case(tmp_path)
    url = f"/api/cases/{case.name}/segment"
    client = TestClient(app)
    calls = output_mock(monkeypatch, image, origin=(-9, -20, -30))
    payloads = [
        {"engine": "arbitrary"},
        {"engine": "totalsegmentator_fast", "task": " total "},
        {"engine": "totalsegmentator_fast", "task": "total_mr"},
        {"engine": "ct_bone_threshold", "modality": "MRI", "user_override": "secret-fixture"},
    ]
    for payload in payloads:
        response = client.post(url, json=payload)
        assert response.status_code == 422
        assert "secret-fixture" not in response.text
    assert not (case / "segment_job.json").exists()
    assert calls == []

    success = client.post(url, json={"engine": "ct_bone_threshold", "sync": True})
    assert success.status_code == 200
    assert success.json()["structures"][0]["display_name"] == "High-density region (>300 HU)"
    assert success.json()["structures"][0]["tissue_composition"] is not None
    artifacts = ("report.json", "labels.nii.gz", "labels_meta.json", "volume_iso.nii.gz", "geometry_meta.json")
    saved = {name: (case / name).read_bytes() for name in artifacts}
    failure = client.post(url, json={"engine": "totalsegmentator_full", "sync": True})
    assert failure.status_code == 502
    assert "Label alignment failed" in failure.json()["detail"]
    assert str(case) not in failure.text
    assert len(calls) == 1
    assert {name: (case / name).read_bytes() for name in artifacts} == saved
    queued = client.post(url, json={"engine": "totalsegmentator_full"})
    assert queued.json()["job_status"]["status"] == "queued"
    job = client.get(url + "/status").json()["job_status"]
    assert job["status"] == "failed"
    assert "Label alignment failed" in job["error"]
    assert len(calls) == 2


def test_unavailable_runtime_and_safe_subprocess_diagnostics(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    case, image = make_case(tmp_path)
    calls = output_mock(monkeypatch, image)
    client = TestClient(app)
    url = f"/api/cases/{case.name}/segment"
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, "totalsegmentator.registry", None)
        response = client.post(url, json={"engine": "totalsegmentator_fast"})
    assert response.status_code == 503
    assert response.json()["detail"] == "The TotalSegmentator runtime is unavailable."
    assert calls == []

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 3, "", f"secret-fixture {case} traceback")

    monkeypatch.setattr(subprocess, "run", run)
    response = client.post(url, json={"engine": "totalsegmentator_fast", "sync": True})
    assert response.status_code == 502
    assert response.json()["detail"] == "TotalSegmentator failed (code 3)."
    assert not (case / "labels.nii.gz").exists()


@pytest.mark.parametrize(("modality", "unit", "engine", "expected"), [
    ("CT", "HU", "ct_bone_threshold", "High-density region"),
    ("CT", "generic", "intensity_otsu", "Threshold-segmented region"),
    ("PT", "generic", "totalsegmentator_full", "High-intensity region"),
    ("NM", "generic", "intensity_otsu", "High-intensity region"),
    ("MRI", "generic", "intensity_otsu", "Threshold-segmented region"),
    ("CBCT", "generic", "intensity_otsu", "Threshold-segmented region"),
])
def test_api_pdf_and_export_agree_on_semantics(tmp_path, monkeypatch, modality, unit, engine, expected):
    from app.core.reporting import generate_case_pdf

    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    case, image = make_case(tmp_path, modality, unit=unit)
    calls = output_mock(monkeypatch, image)
    client = TestClient(app)
    url = f"/api/cases/{case.name}"
    response = client.post(url + "/segment", json={"engine": engine, "sync": True})
    assert response.status_code == 200
    assert calls == []
    report = response.json()
    assert report["scan"]["intensity_unit"] == unit
    structure = report["structures"][0]
    assert structure["display_name"].startswith(expected)
    assert (structure["tissue_composition"] is not None) == (unit == "HU")
    with zipfile.ZipFile(io.BytesIO(client.get(url + "/export/bundle").content)) as archive:
        exported = json.loads(archive.read(f"{case.name}/report.json"))
        labels = json.loads(archive.read(f"{case.name}/labels_meta.json"))
        assert exported["scan"]["intensity_unit"] == unit
        assert exported["structures"][0]["display_name"] == structure["display_name"]
        assert labels["structures"][0]["display_name"] == structure["display_name"]
    pdf = generate_case_pdf(case)
    streams = [m.group(1) for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.S)]
    content = b"\n".join(zlib.decompress(s) for s in streams if s.startswith(b"x")).decode("latin-1")
    pdf_label = structure["display_name"].replace("(", "\\(").replace(")", "\\)")
    assert pdf_label in content
    assert ("Intensity \\(HU\\)" in content) == (unit == "HU")
    assert "High Uptake Region" not in content
