"""Synthetic geometry checks with independent physical landmarks and surfaces."""

from itertools import product
import json
import struct

from fastapi.testclient import TestClient
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import SimpleITK as sitk
import trimesh

from app.core.geometry import analyze_dicom_series, correct_volume_geometry, resample_label_to_reference
from app.core.mesh import generate_structure_meshes
from app.core.motion import correct_slice_motion, inject_slice_motion
from app.core.segment import run_segmentation
from app.main import app


# Affine arithmetic, file serialization, and anatomical sampling have separate budgets.
AFFINE_ATOL = 1e-6  # mm, ordinary synthetic patient coordinate scale
NIFTI_ATOL = 1e-4  # mm, header round-off
MESH_EXPORT_ATOL = 1e-4  # mm, float32 STL/GLB vertices at the tested coordinates
E2E_CENTROID_ATOL = 0.65  # mm, about 1.3 output voxels
E2E_BOUNDS_ATOL = 1.25  # mm, combined interpolation, discretization and smoothing
E2E_VOLUME_RTOL = 0.08
E2E_AREA_RTOL = 0.10
E2E_ORIENTATION_ATOL_DEG = 6

AXIAL = np.eye(3)
AXIAL_90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
AXIAL_180 = np.diag([-1, -1, 1])
SAGITTAL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
CORONAL = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
OBLIQUE = np.array([[0.36, -0.8, -0.48], [0.48, 0.6, -0.64], [0.8, 0, 0.6]])


def _write_ct(raw, planes, positions, *, basis=AXIAL, origin=(10, 20, 30),
              pixel_spacing=(1, 1), thickness=1, shifts=None, order=None):
    raw.mkdir()
    study, series, frame = (generate_uid() for _ in range(3))
    shifts = shifts if shifts is not None else [(0, 0)] * len(positions)
    order = order if order is not None else range(len(positions))
    for file_index, slice_index in enumerate(order):
        path = raw / f"{file_index:03d}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality = "CT"
        ds.RescaleSlope = "1"
        ds.RescaleIntercept = "0"
        ds.RescaleType = "HU"
        ipp = np.asarray(origin) + basis @ np.array([*shifts[slice_index], positions[slice_index]])
        ds.ImagePositionPatient = [f"{v:.9f}" for v in ipp]
        ds.ImageOrientationPatient = basis[:, :2].T.ravel().tolist()
        ds.PixelSpacing = list(pixel_spacing)
        ds.InstanceNumber = slice_index + 1
        if thickness is not None:
            ds.SliceThickness = thickness if np.isscalar(thickness) else thickness[slice_index]
        ds.Rows, ds.Columns = planes[slice_index].shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.PixelData = np.asarray(planes[slice_index], dtype="<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)


def _ingest(raw, case):
    report = analyze_dicom_series(raw, case, "SPATIAL-TEST")
    assert report.geometry.status in {"PASS", "WARN"}, report.geometry.warnings
    return report


@pytest.mark.parametrize(
    ("basis", "origin", "expected", "order"),
    [
        (AXIAL, (10, 20, 30), (11, 20, 30), (0, 1, 2)),
        (AXIAL_90, (10, 20, 30), (10, 21, 30), (2, 1, 0)),
        (AXIAL_180, (-12, -23, -34), (-13, -23, -34), (0, 2, 1)),
        (SAGITTAL, (-12, 23, -34), (-12, 24, -34), (0, 1, 2)),
        (CORONAL, (10, 20, 30), (11, 20, 30), (0, 1, 2)),
        (OBLIQUE, (10, 20, 30), (10.36, 20.48, 30.8), (1, 2, 0)),
    ],
    ids=["axial", "audit-rotated-90", "rotated-180", "sagittal", "coronal", "oblique"],
)
def test_dicom_landmark_and_nifti_affine(tmp_path, basis, origin, expected, order, record_property):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _write_ct(raw, np.arange(3 * 4 * 7).reshape(3, 4, 7), [0, 1, 2], basis=basis,
              origin=origin, order=order)
    assert _ingest(raw, case).geometry.slices_reordered == (order != (0, 1, 2))
    img, _ = correct_volume_geometry(case)
    assert img.GetSize() == (7, 4, 3)
    assert img.GetSpacing() == (1, 1, 1)
    np.testing.assert_allclose(img.GetOrigin(), origin, atol=AFFINE_ATOL, rtol=0)
    np.testing.assert_allclose(img.TransformIndexToPhysicalPoint((1, 0, 0)), expected, atol=AFFINE_ATOL, rtol=0)
    direction = np.reshape(img.GetDirection(), (3, 3))
    np.testing.assert_allclose(direction, basis, atol=AFFINE_ATOL, rtol=0)
    np.testing.assert_allclose(direction.T @ direction, np.eye(3), atol=1e-12, rtol=0)
    assert np.linalg.det(direction) == pytest.approx(1.0, abs=1e-12)

    reloaded = sitk.ReadImage(case / "volume_iso.nii.gz")
    assert reloaded.GetSize() == (7, 4, 3)
    np.testing.assert_allclose(reloaded.GetSpacing(), (1, 1, 1), atol=NIFTI_ATOL, rtol=0)
    np.testing.assert_allclose(reloaded.GetOrigin(), origin, atol=NIFTI_ATOL, rtol=0)
    np.testing.assert_allclose(reloaded.GetDirection(), basis.ravel(), atol=NIFTI_ATOL, rtol=0)
    np.testing.assert_allclose(reloaded.TransformIndexToPhysicalPoint((1, 0, 0)), expected, atol=NIFTI_ATOL, rtol=0)
    np.testing.assert_allclose(
        reloaded.TransformPhysicalPointToContinuousIndex(expected), (1, 0, 0), atol=NIFTI_ATOL, rtol=0
    )
    corner = (6, 3, 2)
    expected_corner = np.asarray(origin) + basis @ corner
    for name, output, tolerance in (("affine", img, AFFINE_ATOL), ("nifti", reloaded, NIFTI_ATOL)):
        error = float(np.linalg.norm(output.TransformIndexToPhysicalPoint(corner) - expected_corner))
        assert error <= tolerance
        record_property(f"{name}_corner_error_mm", error)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(reloaded), np.arange(84).reshape(3, 4, 7))


@pytest.mark.parametrize(
    ("positions", "spacing", "expected_samples"),
    [
        ([0, 2, 4, 6], 1, [0, 10, 20, 30, 40, 50, 60]),
        ([0, 2, 4.6, 7.4], 1, [0, 10, 20, 30, 40, 50, 60, 70]),
        ([0, 2, 4.6, 7.6], 1, [0, 10, 20, 30, 40, 50, 60, 70, -1000]),
        ([0, 2, 4.6, 7.4], 0.5, [*range(0, 75, 5), -1000]),
    ],
    ids=["integer", "audit-span-7.4", "upper-background", "fractional"],
)
def test_z_sample_values_match_header(tmp_path, positions, spacing, expected_samples):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _write_ct(raw, np.broadcast_to(np.array(positions)[:, None, None] * 10, (4, 5, 6)),
              positions, thickness=9)
    _ingest(raw, case)
    img, _ = correct_volume_geometry(case, spacing)
    assert img.GetSize()[2] == len(expected_samples)
    assert img.GetSpacing() == (spacing,) * 3
    assert img.TransformIndexToPhysicalPoint((0, 0, len(expected_samples) - 1))[2] == pytest.approx(
        30 + (len(expected_samples) - 1) * spacing, abs=AFFINE_ATOL
    )
    np.testing.assert_allclose(sitk.GetArrayFromImage(img)[:, 1, 1], expected_samples, atol=1e-4, rtol=0)


def test_anisotropic_pixel_support_and_linear_ramp(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    z, y, x = np.indices((3, 4, 6))
    _write_ct(raw, 20 * x + 16 * y + 20 * z, [0, 2, 4], pixel_spacing=(2, 1.25))
    _ingest(raw, case)
    img, _ = correct_volume_geometry(case, 0.5)
    assert img.GetSize() == (16, 17, 9)
    assert img.GetOrigin() == pytest.approx((9.5, 19, 30), abs=AFFINE_ATOL)
    assert img.TransformIndexToPhysicalPoint((15, 16, 8)) == pytest.approx((17, 27, 34), abs=AFFINE_ATOL)
    assert img.GetPixel(5, 8, 3) == pytest.approx(71.0, abs=1e-4)  # x=2, y=3, z=1.5 mm from first IPP
    assert img.GetPixel(0, 2, 0) == 0.0  # half-pixel boundary extension of the first column
    assert img.GetPixel(15, 2, 0) == -1000.0  # outside source pixel support


def test_spacing_larger_than_all_source_extents(tmp_path):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _write_ct(raw, np.full((3, 2, 3), 150), [0, 0.5, 1], pixel_spacing=(0.75, 0.5))
    _ingest(raw, case)
    img, _ = correct_volume_geometry(case, 5)
    assert img.GetSize() == (1, 1, 1)
    assert img.GetOrigin() == (10, 20, 30)
    assert img.GetPixel(0, 0, 0) == 150


@pytest.mark.parametrize("spacing", [0, -0.25, float("nan"), float("inf")])
def test_invalid_spacing_fails_before_writing(tmp_path, spacing):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _write_ct(raw, np.zeros((3, 2, 3)), [0, 1, 2])
    _ingest(raw, case)
    with pytest.raises(ValueError, match="spacing.*finite and positive"):
        correct_volume_geometry(case, spacing)
    assert not (case / "volume_iso.nii.gz").is_file()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("iop", [0, 0, 0, 0, 1, 0], "orthonormal patient directions"),
        ("iop", [1, 0, 0, 0.5, 1, 0], "orthonormal patient directions"),
        ("sorted_ipps", [], "ImagePositionPatient for every slice"),
    ],
    ids=["degenerate", "nonorthogonal", "missing-ipps"],
)
def test_invalid_persisted_geometry_is_a_controlled_correction_failure(tmp_path, monkeypatch, key, value, message):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr("app.config.WORKSPACE_DIR", workspace)
    raw, case = tmp_path / "raw", workspace / "SPATIAL-TEST"
    _write_ct(raw, np.zeros((3, 5, 6)), [0, 1, 2])
    _ingest(raw, case)
    meta_path = case / "geometry_meta.json"
    meta = json.loads(meta_path.read_text())
    meta[key] = value
    meta_path.write_text(json.dumps(meta))
    with TestClient(app) as client:
        response = client.post("/api/cases/SPATIAL-TEST/correct", json={"apply_motion_correction": False})
        assert response.status_code == 422
        assert message in response.json()["detail"]
    assert not (case / "volume_iso.nii.gz").is_file()
    assert not (case / "volume_corrected.nii.gz").is_file()


@pytest.mark.parametrize(
    ("basis", "dx", "dy"), [(AXIAL, 1, 0), (AXIAL, -1, 0), (OBLIQUE, 1, -1), (AXIAL, 0, 0)],
    ids=["positive", "negative", "oblique-two-axis", "zero"],
)
def test_tilt_preserves_fixed_landmarks_and_edge_pixels(tmp_path, basis, dx, dy):
    raw, case = tmp_path / "raw", tmp_path / "case"
    origin = np.array([-15, 24, 35])
    planes = np.full((5, 10, 10), -1000)
    shifts = [(dx * k, dy * k) for k in range(5)]
    for k, (sx, sy) in enumerate(shifts):
        planes[k, 4 - sy, 5 - sx] = 700
        planes[k, 7, 0] = 900
    _write_ct(raw, planes, range(5), basis=basis, origin=origin, shifts=shifts)
    _ingest(raw, case)
    img, meta = correct_volume_geometry(case)
    assert meta["deskew_applied"] == bool(dx or dy)
    assert img.GetSize() == (10 + abs(dx) * 4, 10 + abs(dy) * 4, 5)
    for k, (sx, sy) in enumerate(shifts):
        for point, value in (((5, 4, k), 700), ((sx, 7 + sy, k), 900)):
            world = origin + basis @ point
            index = img.TransformPhysicalPointToIndex(tuple(world))
            np.testing.assert_allclose(img.TransformIndexToPhysicalPoint(index), world, atol=AFFINE_ATOL, rtol=0)
            assert img.GetPixel(index) == pytest.approx(value, abs=1e-3)


@pytest.mark.parametrize(
    ("positions", "thickness", "typical", "variable", "flagged"),
    [
        ([0, 2, 4.2, 6.2], 2, 2, True, []),
        ([0, 2, 4, 6], [2, 3, 2, 3], 2, False, []),
        ([0, 2, 4, 6], None, 2, False, []),
        ([0, 2, 4, 6], 4, 2, False, []),
        ([0, 2, 4, 8], 4, 2, True, [2]),
    ],
    ids=["irregular-constant-thickness", "regular-variable-thickness", "thickness-absent", "overlap", "exceptional"],
)
def test_spacing_and_thickness_are_independent(tmp_path, positions, thickness, typical, variable, flagged):
    raw, case = tmp_path / "raw", tmp_path / "case"
    _write_ct(raw, np.zeros((4, 5, 6)), positions, thickness=thickness)
    result = _ingest(raw, case).geometry
    assert result.measured_spacing_mm == typical
    warnings = " ".join(result.warnings)
    assert ("Variable slice spacing detected" in warnings) == variable
    assert "interpolated" not in warnings
    assert result.missing_slice_indices == flagged
    if flagged:
        assert "Potential missing slice" in warnings


@pytest.mark.parametrize("basis", [SAGITTAL, CORONAL, OBLIQUE])
def test_motion_path_retains_oblique_or_reformatted_reference(tmp_path, basis):
    raw, case = tmp_path / "raw", tmp_path / "case"
    planes = np.full((5, 18, 23), -1000)
    planes[:, 4:12, 7:13] = 400
    _write_ct(raw, planes, range(5), basis=basis)
    _ingest(raw, case)
    img, correction = correct_volume_geometry(case)
    moved, shifts = inject_slice_motion(img, 1.5, calibrated_hu=correction["calibrated_hu"])
    assert max(shifts) > 0
    aligned, _ = correct_slice_motion(moved, shifts, case_dir=case, calibrated_hu=correction["calibrated_hu"])
    for output in (moved, aligned, sitk.ReadImage(case / "volume_corrected.nii.gz")):
        assert output.GetSize() == (23, 18, 5)
        np.testing.assert_allclose(output.GetDirection(), basis.ravel(), atol=NIFTI_ATOL, rtol=0)
        np.testing.assert_allclose(output.TransformIndexToPhysicalPoint((3, 5, 2)),
                                   np.array([10, 20, 30]) + basis @ [3, 5, 2], atol=NIFTI_ATOL, rtol=0)


def test_same_size_label_resampled_by_physical_origin():
    ref = sitk.Image((7, 5, 3), sitk.sitkFloat32)
    ref.SetDirection(tuple(float(v) for v in AXIAL_90.ravel()))
    ref.SetOrigin((10, 20, 30))
    pixels = np.zeros((3, 5, 7), dtype=np.uint16)
    pixels[1, 2, 2] = 7
    label = sitk.GetImageFromArray(pixels)
    label.SetDirection(ref.GetDirection())
    label.SetOrigin((10, 21, 30))
    registered = resample_label_to_reference(label, ref)
    assert registered.GetPixel(3, 2, 1) == 7
    assert registered.GetPixel(2, 2, 1) == 0
    assert registered.GetOrigin() == (10, 20, 30)


def _stl_triangles(path):
    """Read the binary STL independently of the production exporter."""
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    records = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    assert len(data) == 84 + count * records.itemsize
    return np.frombuffer(data, dtype=records, count=count, offset=84)["vertices"].astype(float)


def _obj_vertices(path):
    with path.open() as source:
        return np.array([[float(x) for x in line.split()[1:4]] for line in source if line.startswith("v ")])


def _asset_paths(case, report, key):
    return case / report[0]["mesh_files"][key]


def _point_set_error(a, b):
    return max(float(np.max(cKDTree(a).query(b)[0])), float(np.max(cKDTree(b).query(a)[0])))


def _mask_mesh(case, mask, basis, origin):
    case.mkdir()
    image = sitk.GetImageFromArray(mask)
    image.SetSpacing((0.8, 1.2, 1.5))
    image.SetDirection(tuple(float(v) for v in basis.ravel()))
    image.SetOrigin(origin)
    sitk.WriteImage(image, case / "labels.nii.gz")
    return generate_structure_meshes(case, include_marching_cubes_baseline=True)


@pytest.mark.parametrize("basis", [AXIAL_90, OBLIQUE], ids=["rotated", "oblique"])
def test_mesh_affine_exports_and_rigid_invariance(tmp_path, basis, record_property):
    pixels = np.zeros((13, 15, 16), dtype=np.uint16)
    pixels[0:4, 2:8, 0:5] = 1
    pixels[6:10, 9:13, 8:15] = 1
    identity_case, rotated_case = tmp_path / "local", tmp_path / "patient"
    origin = np.array([-31.5, 22.25, 103.75])
    baseline = _mask_mesh(identity_case, pixels, AXIAL, (0., 0., 0.))
    rotated = _mask_mesh(rotated_case, pixels, basis, tuple(origin))

    local_stl = _stl_triangles(_asset_paths(identity_case, baseline, "stl")).reshape(-1, 3)
    patient_stl = _stl_triangles(_asset_paths(rotated_case, rotated, "stl")).reshape(-1, 3)
    patient_obj = _obj_vertices(_asset_paths(rotated_case, rotated, "obj"))
    expected = local_stl @ basis.T + origin
    stl_error = _point_set_error(expected, patient_stl)
    obj_error = _point_set_error(expected, patient_obj)
    record_property("stl_affine_error_mm", stl_error)
    record_property("obj_affine_error_mm", obj_error)
    assert stl_error <= MESH_EXPORT_ATOL
    assert obj_error <= MESH_EXPORT_ATOL
    assert rotated[0]["volume_mm3"] == baseline[0]["volume_mm3"]
    assert rotated[0]["surface_area_mm2"] == baseline[0]["surface_area_mm2"]
    local_mesh = trimesh.load_mesh(_asset_paths(identity_case, baseline, "stl"))
    mesh = trimesh.load_mesh(_asset_paths(rotated_case, rotated, "stl"))
    assert len(mesh.split()) == 2
    assert mesh.volume > 0
    exported_volume_error = float(abs(mesh.volume - local_mesh.volume))
    exported_area_error = float(abs(mesh.area - local_mesh.area))
    assert exported_volume_error < 0.003  # mm³, accumulated float32 export precision
    assert exported_area_error < 0.003  # mm², accumulated float32 export precision
    record_property("rigid_export_volume_error_mm3", exported_volume_error)
    record_property("rigid_export_area_error_mm2", exported_area_error)

    # GLB intentionally retains legacy display-coordinate numerics.
    for key in ("glb", "mc_baseline_glb"):
        local = trimesh.load_scene(_asset_paths(identity_case, baseline, key)).to_mesh()
        display = trimesh.load_scene(_asset_paths(rotated_case, rotated, key)).to_mesh()
        assert _point_set_error(local.vertices + origin, display.vertices) <= MESH_EXPORT_ATOL
        if key == "mc_baseline_glb":
            np.testing.assert_allclose(local.bounds, [[-0.4, 1.8, -0.75], [11.6, 15, 14.25]],
                                       atol=MESH_EXPORT_ATOL, rtol=0)
        else:
            assert _point_set_error((display.vertices - origin) @ basis.T + origin, patient_stl) <= MESH_EXPORT_ATOL


def test_oblique_dicom_to_patient_space_mesh(tmp_path, record_property):
    raw, case = tmp_path / "raw", tmp_path / "case"
    origin = np.array([-38, 53, 115])
    boxes = np.array([
        [[5.25, 4.25, 4.25], [21.75, 14.75, 16.75]],
        [[24.75, 6.25, 5.75], [34.25, 12.75, 13.25]],
        [[8.25, 18.75, 6.75], [16.75, 26.25, 14.25]],
    ])
    z, y, x = np.meshgrid(np.arange(17) * 1.5, np.arange(30), np.arange(44) * 0.875, indexing="ij")
    points = np.stack((x, y, z), axis=-1)
    # Analytic signed face-distance ramps give a known threshold surface at -200 HU.
    distance = np.maximum.reduce([np.minimum(points - low, high - points).min(axis=-1) for low, high in boxes])
    planes = np.round(np.clip(-200 + 120 * distance, -1000, 800))
    _write_ct(raw, planes, np.arange(17) * 1.5, basis=OBLIQUE, origin=origin, pixel_spacing=(1, 0.875),
              order=(16, 0, *range(1, 16)))
    assert _ingest(raw, case).geometry.slices_reordered
    img, _ = correct_volume_geometry(case, 0.5)
    sitk.WriteImage(img, case / "volume_corrected.nii.gz")
    run_segmentation(case, engine="phantom_threshold")
    labels = sitk.ReadImage(case / "labels.nii.gz")
    for value, expected in [(labels.GetDirection(), img.GetDirection()), (labels.GetOrigin(), img.GetOrigin()),
                            (labels.GetSize(), img.GetSize()), (labels.GetSpacing(), img.GetSpacing())]:
        np.testing.assert_allclose(value, expected, atol=NIFTI_ATOL, rtol=0)

    result = generate_structure_meshes(case, target_reduction=0.35)
    validation = result[0]["mesh_validation"]
    assert validation["closed_two_manifold"] and validation["winding_consistent"]
    assert validation["face_component_count"] == 3
    assert validation["euler_characteristic"] == 6
    assert [component["genus"] for component in validation["components"]] == [0, 0, 0]
    record_property("production_topology", json.dumps(validation))
    stl_path = _asset_paths(case, result, "stl")
    mesh = trimesh.load_mesh(stl_path)
    components = mesh.split()
    assert len(components) == len(boxes)
    expected_centers = boxes.mean(axis=1) @ OBLIQUE.T + origin
    expected_dimensions = boxes[:, 1] - boxes[:, 0]
    expected_volumes = np.prod(expected_dimensions, axis=1)
    expected_areas = 2 * np.sum(expected_volumes[:, None] / expected_dimensions, axis=1)
    expected_bounds_vertices = np.array([p for box in boxes for p in product(*box.T)]) @ OBLIQUE.T + origin
    expected_bounds = np.stack((expected_bounds_vertices.min(axis=0), expected_bounds_vertices.max(axis=0)))
    bounds_error = float(np.max(np.abs(mesh.bounds - expected_bounds)))

    landmark_errors = []
    dimension_errors = []
    measured_dimensions = []
    orientation_errors = []
    distances = np.linalg.norm(expected_centers[:, None] - [mesh.center_mass for mesh in components], axis=2)
    expected_indices, observed_indices = linear_sum_assignment(distances)
    for index, observed in zip(expected_indices, observed_indices):
        component = components[observed]
        landmark_errors.append(float(distances[index, observed]))
        dimensions = np.ptp((component.vertices - origin) @ OBLIQUE, axis=0)
        dimension_errors.append(float(np.max(np.abs(dimensions - expected_dimensions[index]))))
        measured_dimensions.append(dimensions.tolist())
        if index == 0:  # unequal extents give three distinguishable inertia directions
            directions = component.principal_inertia_vectors.T
            agreement = np.max(np.abs(directions.T @ OBLIQUE), axis=1)
            orientation_errors.extend(np.degrees(np.arccos(np.clip(agreement, 0, 1))).tolist())

    center = np.average(expected_centers, axis=0, weights=expected_volumes)
    centroid_displacement = float(np.linalg.norm(mesh.center_mass - center))
    stl_vertices = _stl_triangles(stl_path).reshape(-1, 3)
    obj_roundtrip = _point_set_error(_obj_vertices(_asset_paths(case, result, "obj")), stl_vertices)
    stl_roundtrip = _point_set_error(mesh.vertices, stl_vertices)
    measurements = {
        "landmark_errors_mm": landmark_errors, "centroid_displacement_mm": centroid_displacement,
        "orientation_errors_deg": orientation_errors, "dimension_errors_mm": dimension_errors,
        "observed_dimensions_mm": measured_dimensions,
        "observed_bounds_mm": mesh.bounds.tolist(), "analytic_bounds_mm": expected_bounds.tolist(),
        "bounds_error_mm": bounds_error, "volume_mm3": mesh.volume, "analytic_volume_mm3": expected_volumes.sum(),
        "area_mm2": mesh.area, "analytic_area_mm2": expected_areas.sum(),
        "obj_stl_export_error_mm": obj_roundtrip, "stl_reimport_error_mm": stl_roundtrip,
    }
    for key, value in measurements.items():
        record_property(key, value)
    assert bounds_error <= E2E_BOUNDS_ATOL
    assert max(dimension_errors) <= E2E_BOUNDS_ATOL
    assert max(landmark_errors) <= E2E_CENTROID_ATOL
    assert centroid_displacement <= E2E_CENTROID_ATOL
    assert max(orientation_errors) <= E2E_ORIENTATION_ATOL_DEG
    assert mesh.volume == pytest.approx(expected_volumes.sum(), rel=E2E_VOLUME_RTOL)
    assert mesh.area == pytest.approx(expected_areas.sum(), rel=E2E_AREA_RTOL)
    assert obj_roundtrip <= MESH_EXPORT_ATOL
    assert stl_roundtrip <= MESH_EXPORT_ATOL
