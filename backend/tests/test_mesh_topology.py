"""Independent synthetic fixtures for the final mesh validation contract."""

import io
import json
import re
import zipfile
import zlib

from fastapi.testclient import TestClient
import numpy as np
import pytest
from pydantic import ValidationError
import SimpleITK as sitk
import trimesh

from app import config
from app.core import mesh as meshing
from app.core.analytics import compute_structure_analytics
from app.core.geometry import analyze_dicom_series, correct_volume_geometry
from app.core.mesh_validation import validate_mesh
from app.core.phantoms import generate_sphere_phantom
from app.core.segment import run_segmentation
from app.main import app
from app.models.schemas import CaseReport, MeshValidationReport, StructureReport


TETRA_VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
TETRA_FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def shared_vertex_mesh():
    vertices = np.vstack([TETRA_VERTICES, -TETRA_VERTICES[1:]])
    second_faces = np.array([0, 4, 5, 6])[TETRA_FACES[:, ::-1]]
    return trimesh.Trimesh(vertices=vertices, faces=np.vstack([TETRA_FACES, second_faces]), process=False)


def tetra():
    return trimesh.Trimesh(vertices=TETRA_VERTICES.copy(), faces=TETRA_FACES.copy(), process=False)


def torus(n=16, m=12):
    u, v = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(m) / m, indexing="ij")
    points = np.stack(((3 + np.cos(v)) * np.cos(u), (3 + np.cos(v)) * np.sin(u), np.sin(v)), axis=-1)
    i, j = np.indices((n, m))
    a, b = i*m+j, ((i+1) % n)*m+j
    c, d = ((i+1) % n)*m+(j+1) % m, i*m+(j+1) % m
    faces = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
    return trimesh.Trimesh(vertices=points.reshape(-1, 3), faces=faces, process=False)


def joined(first, second):
    return trimesh.Trimesh(
        vertices=np.vstack((first.vertices, second.vertices)),
        faces=np.vstack((first.faces, second.faces + len(first.vertices))),
        process=False,
    )


def check(mesh):
    return validate_mesh(mesh.vertices, mesh.faces)


def test_pipeline_rejects_closed_edge_shortcut_for_shared_vertex(tmp_path, monkeypatch):
    surface = shared_vertex_mesh()
    edges = np.sort(surface.faces[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2)), axis=1)
    _, incidence = np.unique(edges, axis=0, return_counts=True)
    assert len(incidence) == 12 and np.all(incidence == 2)
    assert surface.is_watertight and surface.is_winding_consistent
    opposites = [set(face) - {0} for face in surface.faces if 0 in face]
    assert sum(edge <= {1, 2, 3} for edge in opposites) == 3
    assert sum(edge <= {4, 5, 6} for edge in opposites) == 3

    labels = sitk.GetImageFromArray(np.ones((4, 4, 4), dtype=np.uint8))
    sitk.WriteImage(labels, tmp_path / "labels.nii.gz")
    monkeypatch.setattr(meshing, "_polydata_to_trimesh", lambda poly: surface.copy())
    result, = meshing.generate_structure_meshes(tmp_path)
    assert result["watertight"] is True
    assert result["manifold"] is False
    validation = MeshValidationReport.model_validate(result["mesh_validation"])
    assert validation.winding_consistent is True
    assert validation.non_manifold_vertex_count == 1
    assert validation.validation_status == "failed"
    assert result["volume_mm3"] is None


@pytest.mark.parametrize(("fixture", "counts", "chi", "genus"), [
    ("tetrahedron", (4, 6, 4), 2, 0), ("cube", (8, 18, 12), 2, 0),
    ("icosphere", (42, 120, 80), 2, 0), ("torus", (192, 576, 384), 0, 1),
])
def test_closed_surface_invariants(fixture, counts, chi, genus, record_property):
    surface = {
        "tetrahedron": tetra, "cube": trimesh.creation.box,
        "icosphere": lambda: trimesh.creation.icosphere(subdivisions=1), "torus": torus,
    }[fixture]()
    result = check(surface)
    assert result.validation_status == "passed"
    assert result.edge_manifold and result.vertex_manifold and result.closed_two_manifold and result.winding_consistent
    assert result.boundary_edge_count == result.non_manifold_edge_count == result.non_manifold_vertex_count == 0
    assert (result.vertex_count, result.unique_edge_count, result.face_count) == counts
    assert result.face_component_count == result.vertex_component_count == 1
    assert result.euler_characteristic == chi and result.components[0].genus == genus
    assert result.components[0].orientation == "outward"
    assert result.volume_measurement_status == "provisional"
    assert result.self_intersection_status == "not_checked" and result.self_intersection_count is None
    record_property("topology", result.model_dump_json())


@pytest.mark.parametrize("unequal", [False, True])
def test_disjoint_closed_components_remain_valid(unequal, record_property):
    first = trimesh.creation.icosphere(subdivisions=1)
    second = trimesh.creation.icosphere(subdivisions=2 if unequal else 1, radius=0.5 if unequal else 1)
    second.apply_translation([4, 1, 0])
    result = check(joined(first, second))
    assert result.closed_two_manifold and result.validation_status == "passed"
    assert result.face_component_count == result.vertex_component_count == 2
    assert result.euler_characteristic == 4
    assert [c.genus for c in result.components] == [0, 0]
    assert [c.face_count for c in result.components] == [80, 320 if unequal else 80]
    assert result.shell_relationship == "separated_bounds"
    assert result.volume_measurement_status == "provisional"
    record_property("topology", result.model_dump_json())


def test_rigid_invariance_anisotropic_physical_coordinates_and_no_mutation():
    points = TETRA_VERTICES * [2.0, 3.0, 5.0]
    f = TETRA_FACES.copy()
    source = validate_mesh(points, f)
    angle = np.deg2rad(37)
    basis = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = points @ basis.T + [23, -44, 102]
    original = moved.copy()
    moved.flags.writeable = f.flags.writeable = False
    result = validate_mesh(moved, f)
    assert result.signed_volume_mm3 == pytest.approx(5.0, abs=1e-12)
    assert result.components[0].signed_volume_mm3 == pytest.approx(source.components[0].signed_volume_mm3, abs=1e-12)
    deltas = ("validation_status", "closed_two_manifold", "winding_consistent", "euler_characteristic",
              "face_component_count", "boundary_edge_count", "non_manifold_vertex_count")
    assert [getattr(result, key) for key in deltas] == [getattr(source, key) for key in deltas]
    np.testing.assert_array_equal(moved, original)
    np.testing.assert_array_equal(f, TETRA_FACES)


@pytest.mark.parametrize(("fixture", "boundary", "bad_edges", "bad_vertices", "components", "euler"), [
    ("open_cube", 3, 0, 0, 1, 1), ("disk", 4, 0, 0, 1, 1),
    ("triple_edge", 6, 1, 2, 1, 1), ("point_join", 0, 0, 1, 2, 3),
    ("bow_tie", 6, 0, 1, 2, 1),
])
def test_topology_defects_are_independent(fixture, boundary, bad_edges, bad_vertices, components, euler, record_property):
    cube = trimesh.creation.box()
    disk_vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [-1, -1, 0]])
    cases = {
        "open_cube": (cube.vertices, cube.faces[:-1]),
        "disk": (disk_vertices[:4], [[0, 1, 2], [0, 2, 3]]),
        "triple_edge": (TETRA_VERTICES.tolist() + [[0, -1, 0]], [[0, 1, 2], [1, 0, 3], [0, 1, 4]]),
        "bow_tie": (disk_vertices, [[0, 1, 2], [0, 3, 4]]),
    }
    result = check(shared_vertex_mesh()) if fixture == "point_join" else validate_mesh(*cases[fixture])
    assert result.validation_status == "failed"
    assert result.geometry_valid is True
    assert result.closed_two_manifold is False
    assert result.edge_manifold == (bad_edges == 0)
    assert result.vertex_manifold == (bad_vertices == 0)
    assert (result.boundary_edge_count, result.non_manifold_edge_count, result.non_manifold_vertex_count) == (
        boundary, bad_edges, bad_vertices,
    )
    assert result.face_component_count == components and result.vertex_component_count == 1
    assert result.euler_characteristic == euler
    assert all(c.genus is None for c in result.components)
    assert result.volume_measurement_status == "unavailable"
    if fixture == "point_join":
        assert result.closed_surface is True and result.winding_consistent is True
    record_property("topology", result.model_dump_json())


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_opposite_edges_and_reversed_duplicate_faces(reverse):
    # Two copies of one triangle give two incidences per edge, but the
    # link has a duplicated opposite edge at every vertex.
    v = TETRA_VERTICES[:3]
    first = np.array([0, 1, 2])
    result = validate_mesh(v, [first, first[::-1] if reverse else first])
    assert result.closed_surface is True
    assert result.closed_two_manifold is False
    assert result.geometry_valid is False and result.validation_status == "failed"
    assert result.duplicate_face_count == 1
    assert result.reversed_duplicate_face_count == int(reverse)
    assert result.non_manifold_vertex_count == 3
    assert result.components[0].genus is None


@pytest.mark.parametrize(("faces", "field"), [
    ([[0, 0, 2]], "repeated_index_face_count"), ([[-1, 1, 2]], "invalid_index_face_count"),
    ([[0, 1, 9]], "invalid_index_face_count"),
])
def test_degenerate_indices_fail_without_fabricating_edge_diagnostics(faces, field):
    result = validate_mesh(TETRA_VERTICES, faces)
    assert result.geometry_valid is False and result.validation_status == "failed"
    assert result.unique_edge_count is None and result.closed_two_manifold is None
    assert getattr(result, field) == 1
    assert result.components == []


@pytest.mark.parametrize(("points", "faces"), [
    (np.empty((0, 3)), TETRA_FACES), (TETRA_VERTICES, np.empty((0, 3), dtype=int)),
    (TETRA_VERTICES, [[0, 1, 2, 3]]), (TETRA_VERTICES, TETRA_FACES.astype(float)),
    (np.full((4, 3), np.nan), TETRA_FACES), (np.full((4, 3), np.inf), TETRA_FACES),
])
def test_malformed_geometry_is_unmeasurable(points, faces):
    result = validate_mesh(points, faces)
    assert result.validation_status == "failed" and result.geometry_valid is False
    assert result.volume_measurement_status == "unavailable"
    assert result.signed_volume_mm3 is None
    assert result.boundary_edge_count is None


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_degeneracy_threshold_is_relative_to_triangle_scale(scale):
    points = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1e-10, 0]])
    result = validate_mesh(points * scale, [[0, 1, 2]])
    assert result.geometry_valid is True
    assert result.zero_area_face_count == 0 and result.near_degenerate_face_count == 1
    points[2, 1] = 0
    zero = validate_mesh(points * scale, [[0, 1, 2]])
    assert zero.geometry_valid is False
    assert zero.zero_area_face_count == 1 and zero.near_degenerate_face_count == 0


def test_unreferenced_vertices_are_reported_and_excluded_from_invariants():
    points = np.vstack(([[1e20, -1e20, 1e20]], TETRA_VERTICES))
    result = validate_mesh(points, TETRA_FACES + 1)
    assert result.vertex_count == 5 and result.unreferenced_vertex_count == 1
    assert result.components[0].vertex_count == 4 and result.euler_characteristic == 2
    assert result.validation_status == "passed"
    assert result.signed_volume_mm3 == pytest.approx(1 / 6)


def test_winding_is_separate_from_manifoldness():
    one_flipped = TETRA_FACES.copy()
    one_flipped[0] = one_flipped[0, ::-1]
    result = validate_mesh(TETRA_VERTICES, one_flipped)
    assert result.closed_two_manifold is True
    assert result.winding_consistent is False and result.winding_conflict_edge_count == 3
    assert result.signed_volume_mm3 is None and result.components[0].genus is None
    assert result.volume_measurement_status == "unavailable"

    reversed_shell = validate_mesh(TETRA_VERTICES, TETRA_FACES[:, ::-1])
    assert reversed_shell.closed_two_manifold and reversed_shell.winding_consistent
    assert reversed_shell.components[0].orientation == "inward"
    assert reversed_shell.components[0].genus == 0
    assert reversed_shell.signed_volume_mm3 == pytest.approx(-1 / 6)
    assert reversed_shell.volume_measurement_status == "unavailable"


def test_separated_shells_can_have_mixed_signed_orientation():
    inward = trimesh.Trimesh(vertices=TETRA_VERTICES + [3, 1, 0], faces=TETRA_FACES[:, ::-1], process=False)
    result = check(joined(tetra(), inward))
    assert result.closed_two_manifold and result.winding_consistent
    assert [c.orientation for c in result.components] == ["outward", "inward"]
    assert result.shell_relationship == "separated_bounds"
    assert result.volume_measurement_status == "unavailable"


@pytest.mark.parametrize("fixture", ["intersecting_shells", "coincident_vertices", "coplanar_overlap",
                                     "ordinary_adjacency", "nested_shells", "cavity"])
def test_intersection_and_cavity_status_stays_explicit(fixture, record_property):
    if fixture in ("coplanar_overlap", "ordinary_adjacency"):
        if fixture == "coplanar_overlap":
            result = validate_mesh(
                [[0, 0, 0], [2, 0, 0], [0, 2, 0], [.3, .3, 0], [1.3, .3, 0], [.3, 1.3, 0]],
                [[0, 1, 2], [3, 4, 5]],
            )
        else:
            result = validate_mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, -2, 0]], [[0, 1, 2], [1, 0, 3]])
        assert result.geometry_valid and result.edge_manifold and result.vertex_manifold
        assert not result.closed_two_manifold
    else:
        outer = tetra()
        if fixture == "intersecting_shells":
            inner = trimesh.Trimesh(vertices=TETRA_VERTICES + [0.25, 0.2, 0.1], faces=TETRA_FACES, process=False)
        elif fixture == "coincident_vertices":
            inner = trimesh.Trimesh(vertices=-TETRA_VERTICES, faces=TETRA_FACES[:, ::-1], process=False)
        else:
            inner_faces = TETRA_FACES[:, ::-1] if fixture == "cavity" else TETRA_FACES
            inner = trimesh.Trimesh(vertices=TETRA_VERTICES / 4 + .1, faces=inner_faces, process=False)
        result = check(joined(outer, inner))
        assert result.closed_two_manifold
        assert result.shell_relationship == "undetermined"
        if fixture == "coincident_vertices":
            assert result.coincident_vertex_count == 2
        if fixture == "cavity":
            assert [c.orientation for c in result.components] == ["outward", "inward"]
    assert result.self_intersection_status == "not_checked" and result.self_intersection_count is None
    assert result.volume_measurement_status == "unavailable"
    record_property("topology", result.model_dump_json())


@pytest.mark.parametrize("tilt", [0.0, 12.0], ids=["clean", "tilted"])
def test_production_phantom_final_mesh(tmp_path, tilt, record_property):
    source, case = tmp_path / "input", tmp_path / "case"
    generate_sphere_phantom(
        source, matrix_size=(60, 128, 128), radius_mm=30, pixel_spacing_mm=(1, 1),
        slice_spacing_mm=2, gantry_tilt_deg=tilt, shuffle_filenames=bool(tilt),
    )
    analyze_dicom_series(source, case, "SYNTHETIC-MESH", synthetic_phantom=True)
    correct_volume_geometry(case)
    run_segmentation(case)
    info, = meshing.generate_structure_meshes(case)
    validation = MeshValidationReport.model_validate(info["mesh_validation"])
    assert validation.closed_two_manifold and validation.winding_consistent
    assert validation.face_component_count == 1
    assert validation.euler_characteristic == 2 and validation.components[0].genus == 0
    assert validation.volume_measurement_status == "provisional"
    assert validation.self_intersection_status == "not_checked"
    record_property("production_topology", validation.model_dump_json())


def test_boundary_capped_and_disconnected_assets_round_trip(tmp_path, record_property):
    labels = np.zeros((22, 26, 28), dtype=np.uint16)
    labels[:8, :8, :8] = 1
    labels[12:19, 14:22, 16:25] = 1
    source = sitk.GetImageFromArray(labels)
    source.SetSpacing((1.2, 0.9, 1.6))
    source.SetOrigin((-17, 29, 14))
    source.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    sitk.WriteImage(source, tmp_path / "labels.nii.gz")
    info, = meshing.generate_structure_meshes(tmp_path)
    validation = MeshValidationReport.model_validate(info["mesh_validation"])
    assert validation.closed_two_manifold and validation.winding_consistent
    assert validation.face_component_count == validation.vertex_component_count == 2
    assert validation.euler_characteristic == 4
    assert validation.volume_measurement_status == "provisional"
    record_property("production_topology", validation.model_dump_json())

    # STL stores independent triangle corners. Explicitly reconstruct shared
    # indices at import, separately from the read-only validator.
    stl = trimesh.load_mesh(tmp_path / info["mesh_files"]["stl"], process=False)
    assert check(stl).boundary_edge_count > 0
    stl.merge_vertices()
    obj = trimesh.load_mesh(tmp_path / info["mesh_files"]["obj"], process=False)
    glb = trimesh.load_mesh(tmp_path / info["mesh_files"]["glb"], process=False)
    for loaded in (stl, obj, glb):
        result = check(loaded)
        assert result.closed_two_manifold and result.winding_consistent
        assert result.face_component_count == 2 and result.euler_characteristic == 4

    direction = np.reshape(source.GetDirection(), (3, 3))
    origin = source.GetOrigin()
    patient_points = (glb.vertices - origin) @ direction.T + origin
    from scipy.spatial import cKDTree

    assert max(cKDTree(obj.vertices).query(patient_points)[0]) < 1e-4


def _synthetic_case(path):
    from .test_segmentation_integrity import make_case

    case, _ = make_case(path)
    report = run_segmentation(case)
    return case, report


def test_missing_mesh_keeps_voxel_analytics_and_has_no_fabricated_volume(tmp_path):
    case, segmented = _synthetic_case(tmp_path)
    report = compute_structure_analytics(case, [])
    result, = report.structures
    assert result.id == segmented.structures[0].id
    assert result.voxel_volume_mm3 == segmented.structures[0].volume_mm3
    assert result.volume_mm3 is None and result.surface_area_mm2 is None and result.sphericity is None
    assert result.mesh_validation.validation_status == "not_checked"
    assert result.mesh_validation.closed_surface is None
    assert CaseReport.model_validate_json((case / "report.json").read_text()) == report


def test_pipeline_continues_when_one_structure_cannot_be_generated(tmp_path, monkeypatch):
    labels = np.zeros((12, 12, 12), dtype=np.uint16)
    labels[:5, :5, :5] = 1
    labels[7:, 7:, 7:] = 2
    sitk.WriteImage(sitk.GetImageFromArray(labels), tmp_path / "labels.nii.gz")
    convert = meshing._polydata_to_trimesh
    pending = iter([True, False])

    def fail_first(poly):
        if next(pending):
            raise ValueError("Synthetic extraction failure")
        return convert(poly)

    monkeypatch.setattr(meshing, "_polydata_to_trimesh", fail_first)
    first, second = meshing.generate_structure_meshes(tmp_path)
    assert first["id"] == 1 and second["id"] == 2
    assert first["mesh_files"] == {} and first["volume_mm3"] is None
    assert first["mesh_validation"]["validation_status"] == "not_checked"
    assert second["mesh_validation"]["validation_status"] == "passed"
    assert second["manifold"] is True and second["volume_mm3"] > 0


def _pdf_text(pdf):
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.S)
    return " ".join(zlib.decompress(s).decode("latin-1") for s in streams if s.startswith(b"x"))


def test_failed_topology_propagates_to_api_pdf_and_bundle(tmp_path, monkeypatch):
    case, _ = _synthetic_case(tmp_path)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(meshing, "_polydata_to_trimesh", lambda poly: shared_vertex_mesh())
    client = TestClient(app)
    response = client.post(f"/api/cases/{case.name}/mesh")
    assert response.status_code == 200
    structure, = response.json()["structures"]
    assert structure["watertight"] and structure["manifold"] is False
    assert structure["volume_mm3"] is None and structure["sphericity"] is None
    assert structure["voxel_volume_mm3"] > 0
    details = structure["mesh_validation"]
    assert details["validation_status"] == "failed"
    assert details["non_manifold_vertex_count"] == 1 and details["self_intersection_status"] == "not_checked"
    assert details["volume_measurement_status"] == "unavailable"
    assert client.get(f"/api/cases/{case.name}").json()["structures"][0] == structure

    bundle = client.get(f"/api/cases/{case.name}/export/bundle")
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        exported = json.loads(archive.read(f"{case.name}/report.json"))
        assert exported["structures"][0] == structure
        assert any(path.endswith(".stl") for path in archive.namelist())
    pdf = client.get(f"/api/cases/{case.name}/report/pdf").content
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == 1
    assert re.search(rb"/MediaBox\s*\[0 0 595\.2\d 841\.8\d\]", pdf)
    text = _pdf_text(pdf)
    assert "(Edge Closed)" in text and "(YES)" in text and "(NO)" in text
    assert "(N/A)" in text and "Self-intersection was not checked." in text
    assert "RESEARCH & PRE-SURGICAL PLANNING USE ONLY" in text
    assert "<1%" not in text


def test_legacy_report_stays_readable_without_verification_claim(tmp_path):
    from app.core.reporting import generate_case_pdf

    case, report = _synthetic_case(tmp_path)
    legacy = report.structures[0].model_dump(exclude={"mesh_validation", "voxel_volume_mm3"})
    legacy.update(watertight=True, manifold=True, vertex_count=4, face_count=4, volume_mm3=10000)
    structure = StructureReport.model_validate(legacy)
    assert structure.mesh_validation is None and structure.watertight is True
    report.structures = [structure]
    (case / "report.json").write_text(report.model_dump_json())
    text = _pdf_text(generate_case_pdf(case))
    assert text.count("(N/C)") >= 2 and "(YES)" not in text
    assert "10.00" not in text and "<1%" not in text
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MeshValidationReport.model_validate({"validation_status": "passed", "unrecognized": True})


def test_pdf_displays_provisional_volume_and_synthetic_motion_warning(tmp_path):
    from app.core.reporting import generate_case_pdf
    from app.models.schemas import MotionReport

    case, _ = _synthetic_case(tmp_path)
    report = compute_structure_analytics(case, meshing.generate_structure_meshes(case))
    structure, = report.structures
    assert structure.mesh_validation.volume_measurement_status == "provisional"
    report.motion = MotionReport(
        status="WARN", applied=True, flagged=True, method="robust",
        residual_metric="synthetic_vector_error", max_residual_shift_mm=1.0791,
    )
    (case / "report.json").write_text(report.model_dump_json())
    text = _pdf_text(generate_case_pdf(case))
    assert f"(Est. {structure.volume_mm3 / 1000:,.2f})" in text
    assert "(Max Synthetic Vector Error)" in text
    assert "(1.08 mm)" in text and "(WARN)" in text
