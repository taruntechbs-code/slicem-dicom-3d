"""3D surface mesh extraction, smoothing, decimation, and multi-format CAD asset generation (Phase 4).

Pipeline:
1. Binary mask extraction for each segmented structure from labels.nii.gz.
2. Isosurface generation via vtkFlyingEdges3D in local image space (mm).
3. Surface smoothing via vtkWindowedSincPolyDataFilter.
4. Optional PyMeshLab quadric decimation and repair, with a Trimesh repair fallback.
5. Read-only validation of final indexed geometry, vertex links and winding.
6. STL/OBJ in patient LPS millimetres, GLB in legacy display coordinates.
7. Optional unsmoothed Marching Cubes baseline generation for comparison.
"""

import json
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy.spatial import cKDTree

from app.core.segment import get_canonical_structure_color
from app.core.mesh_validation import validate_mesh
from app.models.schemas import MeshValidationReport
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import (
    vtkFlyingEdges3D,
    vtkMarchingCubes,
    vtkTriangleFilter,
    vtkWindowedSincPolyDataFilter,
)

logger = logging.getLogger(__name__)
MAX_DECIMATION_VOLUME_DRIFT = 0.02
MAX_SMOOTHING_VOXEL_FRACTION = 0.75
SMOOTHING_STRENGTHS = (1.0, 0.5, 0.25, 0.125, 0.0625)
MeshProfile = Literal["fast", "balanced", "high_quality"]
MESH_PROFILES: dict[MeshProfile, tuple[int, float, float]] = {
    "fast": (15, 0.10, 0.60),
    "balanced": (20, 0.10, 0.50),
    "high_quality": (25, 0.10, 0.10),
}

# Optional pymeshlab support with graceful fallback
try:
    import pymeshlab

    HAS_PYMESHLAB = True
except Exception:
    HAS_PYMESHLAB = False


def _slugify(text: str) -> str:
    """Sanitize structure name to a filesystem-safe identifier."""
    clean = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "_", clean)


def _polydata_to_trimesh(poly: Any) -> trimesh.Trimesh:
    """Convert a vtkPolyData with triangular cells to a trimesh.Trimesh."""
    tri_filter = vtkTriangleFilter()
    tri_filter.SetInputData(poly)
    tri_filter.Update()
    tri_poly = tri_filter.GetOutput()
    if tri_poly.GetNumberOfPoints() == 0 or tri_poly.GetNumberOfPolys() == 0:
        raise ValueError("No triangle surface was extracted.")

    pts = vtk_to_numpy(tri_poly.GetPoints().GetData())
    conn = vtk_to_numpy(tri_poly.GetPolys().GetConnectivityArray())
    faces = conn.reshape(-1, 3)

    return trimesh.Trimesh(vertices=pts, faces=faces, process=True)


def _repair_and_decimate(
    mesh: trimesh.Trimesh,
    target_reduction: float = 0.5,
    on_decimated: Callable[[trimesh.Trimesh], None] | None = None,
) -> trimesh.Trimesh:
    """Decimate and repair via PyMeshLab when available, otherwise use Trimesh repair."""
    if len(mesh.faces) <= 100:
        return mesh

    target_facenum = max(100, int(len(mesh.faces) * (1.0 - target_reduction)))

    if HAS_PYMESHLAB:
        try:
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=mesh.vertices, face_matrix=mesh.faces))
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=target_facenum,
                preserveboundary=True,
                preservenormal=True,
            )
            if on_decimated is not None:
                decimated = ms.current_mesh()
                on_decimated(trimesh.Trimesh(
                    vertices=decimated.vertex_matrix(), faces=decimated.face_matrix(), process=False,
                ))
            ms.meshing_close_holes(maxholesize=30)
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()

            m_out = ms.current_mesh()
            repaired = trimesh.Trimesh(
                vertices=m_out.vertex_matrix(),
                faces=m_out.face_matrix(),
                process=True,
            )
            trimesh.repair.fix_normals(repaired)
            return repaired
        except Exception:
            pass

    # Fallback path if pymeshlab is absent or fails
    try:
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fix_inversion(mesh)
    except Exception:
        pass

    return mesh


def _prefer_reference(
    reference: MeshValidationReport, candidate: MeshValidationReport, stage: str = "Face reduction",
    *, check_signed_integral: bool = False,
) -> str | None:
    """Protect checked topology, orientation and eligible signed volume."""
    if not reference.geometry_valid or not reference.closed_two_manifold or not reference.winding_consistent:
        return None
    if (
        not candidate.geometry_valid or not candidate.closed_two_manifold or not candidate.winding_consistent
        or candidate.face_component_count != reference.face_component_count
        or sorted((c.euler_characteristic, c.orientation) for c in candidate.components)
        != sorted((c.euler_characteristic, c.orientation) for c in reference.components)
    ):
        return f"{stage} changed checked topology or orientation."
    if reference.volume_measurement_status == "provisional" and candidate.volume_measurement_status != "provisional":
        return f"{stage} made a previously available volume estimate unavailable."
    before, after = reference.signed_volume_mm3, candidate.signed_volume_mm3
    # A signed integral can protect relative geometry even when shell nesting
    # prevents reporting it as a physical mesh volume.
    if before is not None and (check_signed_integral or reference.volume_measurement_status == "provisional"):
        if after is None or abs(after - before) > MAX_DECIMATION_VOLUME_DRIFT * abs(before):
            return f"{stage} exceeded the 2% volume drift budget relative to its input surface."
    return None


def _adaptive_smoothing(
    extracted: trimesh.Trimesh,
    proposal: np.ndarray,
    spacing: tuple[float, float, float],
    reference: MeshValidationReport,
) -> tuple[trimesh.Trimesh, str | None]:
    """Bound corresponding vertex offsets and back off if the result is unsafe."""
    if not (reference.geometry_valid and reference.closed_two_manifold and reference.winding_consistent):
        return extracted, "Smoothing requires valid closed topology and consistent winding."
    if proposal.shape != extracted.vertices.shape or not np.isfinite(proposal).all():
        return extracted, "Smoothing could not match the extracted vertices."

    offsets = proposal - extracted.vertices
    magnitudes = np.linalg.norm(offsets / spacing, axis=1)
    # Allow for floating-point rounding when adding offsets to physical coordinates.
    limit = MAX_SMOOTHING_VOXEL_FRACTION - 1e-9
    bounded = offsets * (limit / np.maximum(magnitudes, limit))[:, None]
    if not np.any(bounded):
        return extracted, None

    original_cross = trimesh.triangles.cross(extracted.triangles)

    def reversed_faces(vertices: np.ndarray) -> np.ndarray:
        moved_cross = trimesh.triangles.cross(vertices[extracted.faces])
        return np.einsum("ij,ij->i", original_cross, moved_cross) <= 0

    # A tight bend can reverse a small number of triangles. Dampen their
    # corners first so an isolated fold does not weaken the whole surface.
    for _ in range(3):
        reversed_mask = reversed_faces(extracted.vertices + bounded)
        if not np.any(reversed_mask):
            break
        bounded[np.unique(extracted.faces[reversed_mask])] *= 0.5

    for strength in SMOOTHING_STRENGTHS:
        positions = extracted.vertices + strength * bounded
        if np.any(reversed_faces(positions)):
            continue
        candidate = extracted.copy()
        candidate.vertices = positions
        checked = validate_mesh(candidate.vertices, candidate.faces)
        if _prefer_reference(reference, checked, "Smoothing", check_signed_integral=True) is None:
            return candidate, None
    return extracted, "Smoothing could not preserve checked geometry within the displacement and volume limits."


def generate_structure_meshes(
    case_dir: Path,
    smooth_iterations: int = 20,
    pass_band: float = 0.1,
    target_reduction: float = 0.5,
    include_marching_cubes_baseline: bool = False,
    *,
    profile: MeshProfile | None = None,
    observe_stage: Callable[[int, str, trimesh.Trimesh], None] | None = None,
) -> List[Dict[str, Any]]:
    """Generate and check 3D surface meshes from segmentation labels.

    Args:
        case_dir: Path to case directory containing labels.nii.gz and labels_meta.json.
        smooth_iterations: Number of VTK windowed-sinc smoothing iterations.
        pass_band: Windowed-Sinc passband parameter (smaller = smoother, 0.1 is standard).
        target_reduction: Fraction of faces to eliminate during decimation (0.0 to 0.8).
        include_marching_cubes_baseline: Whether to export unsmoothed Marching Cubes baseline.
        profile: Optional validated smoothing and triangle-retention preset.
        observe_stage: Optional observation of independent patient-space stage snapshots.

    Returns:
        List of per-structure mesh dictionaries containing geometric and topological metrics.
    """
    labels_path = case_dir / "labels.nii.gz"
    meta_path = case_dir / "labels_meta.json"

    if not labels_path.is_file():
        raise FileNotFoundError(f"Segmentation labels not found at {labels_path}")

    labels_img = sitk.ReadImage(str(labels_path))
    labels_arr = sitk.GetArrayViewFromImage(labels_img)  # (Z, Y, X)

    spacing = labels_img.GetSpacing()  # (sx, sy, sz)
    dims = labels_img.GetSize()        # (X, Y, Z)
    origin = np.asarray(labels_img.GetOrigin(), dtype=np.float64)
    direction = np.asarray(labels_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(direction) <= 0:
        raise ValueError("Mesh extraction requires a right-handed orthonormal label direction.")
    local_to_patient = np.eye(4)
    local_to_patient[:3, :3] = direction
    local_to_patient[:3, 3] = origin

    # Load structure metadata (name, color, id)
    structures_meta: List[Dict[str, Any]] = []
    if meta_path.is_file():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                structures_meta = json.load(f).get("structures", [])
        except Exception:
            pass

    if not structures_meta:
        # Deduce from unique non-zero voxel values
        unique_ids = [int(x) for x in np.unique(labels_arr) if x > 0]
        structures_meta = [
            {"id": uid, "name": f"structure_{uid}", "color": get_canonical_structure_color(uid)}
            for uid in unique_ids
        ]

    meshes_dir = case_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    # For 3 mm TotalSegmentator (Fast) models, use slightly stronger windowed-sinc smoothing
    # when the caller passes default settings (20 iterations, pass_band 0.1).
    effective_iterations = smooth_iterations
    effective_pass_band = pass_band

    report_file = case_dir / "report.json"
    if profile is not None:
        effective_iterations, effective_pass_band, target_reduction = MESH_PROFILES[profile]
    elif report_file.is_file():
        try:
            with open(report_file, "r", encoding="utf-8") as f:
                rdata = json.load(f)
                engine = rdata.get("segmentation", {}).get("model_used")
                if engine == "totalsegmentator_fast" and smooth_iterations == 20 and pass_band == 0.1:
                    effective_iterations = 30
                    effective_pass_band = 0.05
        except Exception:
            pass

    results: List[Dict[str, Any]] = []

    for st in structures_meta:
        struct_id = int(st["id"])
        name = st.get("name", f"structure_{struct_id}")
        slug = _slugify(name)
        color_hex = st.get("color") or get_canonical_structure_color(struct_id)

        # 1. Create binary mask for this structure
        bin_arr = (labels_arr == struct_id).astype(np.uint8)
        if np.sum(bin_arr) == 0:
            continue

        def observe(stage: str, surface: trimesh.Trimesh) -> None:
            if observe_stage is not None:
                snapshot = surface.copy()
                snapshot.apply_transform(local_to_patient)
                observe_stage(struct_id, stage, snapshot)

        try:
            # Include an exterior background sample on all six faces.
            bin_arr_padded = np.pad(bin_arr, 1, mode="constant", constant_values=0)
            padded_dims = (dims[0] + 2, dims[1] + 2, dims[2] + 2)
            # In numpy (Z, Y, X), C-order flattening has X changing fastest, matching VTK (X, Y, Z)
            bin_arr_contig = np.ascontiguousarray(bin_arr_padded, dtype=np.uint8)
            vtk_scalars = numpy_to_vtk(bin_arr_contig.ravel(), deep=True, array_type=VTK_UNSIGNED_CHAR)

            vtk_img = vtkImageData()
            vtk_img.SetDimensions(padded_dims[0], padded_dims[1], padded_dims[2])
            vtk_img.SetSpacing(spacing[0], spacing[1], spacing[2])
            # Sample one padded voxel before index zero. VTK applies spacing here;
            # patient direction and translation are applied once, after processing.
            vtk_img.SetOrigin(*(-np.asarray(spacing)))
            vtk_img.GetPointData().SetScalars(vtk_scalars)

            # 2. Surface extraction via vtkFlyingEdges3D
            fe = vtkFlyingEdges3D()
            fe.SetInputData(vtk_img)
            fe.SetValue(0, 0.5)
            fe.Update()
            extracted = _polydata_to_trimesh(fe.GetOutput()) if profile or observe_stage else None
            if extracted is not None:
                if profile is not None:
                    trimesh.repair.fix_normals(extracted)
                    trimesh.repair.fix_winding(extracted)
                observe("extraction", extracted)

            # 3. VTK windowed-sinc smoothing
            smooth = vtkWindowedSincPolyDataFilter()
            smooth.SetInputConnection(fe.GetOutputPort())
            smooth.SetNumberOfIterations(effective_iterations)
            smooth.SetPassBand(effective_pass_band)
            smooth.NonManifoldSmoothingOn()
            smooth.FeatureEdgeSmoothingOff()
            smooth.NormalizeCoordinatesOn()
            smooth.Update()

            # 4. Bound the proposed motion before decimation can change vertex IDs.
            smoothing_warning = None
            extraction_check = None
            if profile is not None and extracted is not None:
                extraction_check = validate_mesh(extracted.vertices, extracted.faces)
                original_points = vtk_to_numpy(fe.GetOutput().GetPoints().GetData())
                smoothed_points = vtk_to_numpy(smooth.GetOutput().GetPoints().GetData())
                mesh = extracted
                # Trimesh can weld or reorder points. Match back to the unchanged
                # VTK grid before using the filter's point-index correspondence.
                distances, indices = cKDTree(original_points).query(extracted.vertices)
                if original_points.shape == smoothed_points.shape and np.all(distances == 0):
                    proposed = smoothed_points[indices]
                    if observe_stage is not None:
                        proposal = extracted.copy()
                        proposal.vertices = proposed
                        observe("smoothing", proposal)
                    mesh, smoothing_warning = _adaptive_smoothing(extracted, proposed, spacing, extraction_check)
                else:
                    smoothing_warning = "Smoothing could not match the extracted vertices."
                observe("smoothing_accepted", mesh)
            else:
                mesh = _polydata_to_trimesh(smooth.GetOutput())
                observe("smoothing", mesh)
            reference = mesh.copy() if len(mesh.faces) > 100 and target_reduction > 0 else None

            # 5. Decimation & topological hole repair
            if observe_stage is None:
                mesh = _repair_and_decimate(mesh, target_reduction=target_reduction)
            else:
                mesh = _repair_and_decimate(mesh, target_reduction, lambda surface: observe("decimation", surface))
                observe("repair", mesh)

            # Ensure normals and winding are consistent
            trimesh.repair.fix_normals(mesh)
            trimesh.repair.fix_winding(mesh)

            # 6. Check the final patient-space geometry after existing repair.
            patient_mesh = mesh.copy()
            patient_mesh.apply_transform(local_to_patient)
            validation = validate_mesh(patient_mesh.vertices, patient_mesh.faces)
            if reference is not None and (profile is not None or len(mesh.faces) < len(reference.faces)):
                trimesh.repair.fix_normals(reference)
                trimesh.repair.fix_winding(reference)
                checked_reference = validate_mesh(reference.vertices, reference.faces)
                reason = _prefer_reference(checked_reference, validation, check_signed_integral=profile is not None)
                if reason is None and extraction_check is not None:
                    reason = _prefer_reference(
                        extraction_check, validation, "Final surface", check_signed_integral=True,
                    )
                    if validation.face_component_count != extraction_check.face_component_count:
                        reason = "Final surface changed the extracted component count."
                if reason:
                    mesh = reference
                    patient_mesh = reference.copy()
                    patient_mesh.apply_transform(local_to_patient)
                    validation = validate_mesh(patient_mesh.vertices, patient_mesh.faces)
                    validation.warnings.append(f"{reason} Exported the reference surface without face reduction.")
            if smoothing_warning:
                validation.warnings.append(f"{smoothing_warning} Used the extracted surface as the reduction input.")
            observe("final", mesh)
            mesh_vol = validation.signed_volume_mm3 if validation.volume_measurement_status == "provisional" else None
            mesh_area = float(mesh.area) if validation.geometry_valid else None
            if mesh_area is not None and not np.isfinite(mesh_area):
                mesh_area = None

            # 7. Multi-format export: .stl, .obj, .glb
            stl_path = meshes_dir / f"{slug}.stl"
            obj_path = meshes_dir / f"{slug}.obj"
            glb_path = meshes_dir / f"{slug}.glb"

            patient_mesh.export(str(stl_path), file_type="stl")
            patient_mesh.export(str(obj_path), file_type="obj")

            # Color mesh for GLB asset rendering
            try:
                rgba = trimesh.visual.color.hex_to_rgba(color_hex)
                mesh.visual.vertex_colors = rgba
            except Exception:
                pass

            # Keep the viewer's image-axis numerics (local mm + legacy origin).
            # GLB is a display asset, not a patient-space or metre-scaled export.
            mesh.apply_translation(origin)
            mesh.export(str(glb_path), file_type="glb")

            mesh_files: Dict[str, str] = {
                "stl": f"meshes/{slug}.stl",
                "obj": f"meshes/{slug}.obj",
                "glb": f"meshes/{slug}.glb",
            }

            # 8. Optional unsmoothed Marching Cubes baseline
            if include_marching_cubes_baseline:
                mc = vtkMarchingCubes()
                mc.SetInputData(vtk_img)
                mc.SetValue(0, 0.5)
                mc.Update()

                mc_mesh = _polydata_to_trimesh(mc.GetOutput())
                try:
                    mc_mesh.visual.vertex_colors = [148, 163, 184, 255]  # Slate gray baseline
                except Exception:
                    pass
                mc_glb_path = meshes_dir / f"{slug}_mc_baseline.glb"
                mc_mesh.apply_translation(origin)
                mc_mesh.export(str(mc_glb_path), file_type="glb")
                mesh_files["mc_baseline_glb"] = f"meshes/{slug}_mc_baseline.glb"

            results.append({
                "id": struct_id,
                "name": name,
                "slug": slug,
                "volume_mm3": round(mesh_vol, 2) if mesh_vol is not None and mesh_vol >= 0.005 else mesh_vol,
                "surface_area_mm2": round(mesh_area, 2) if mesh_area is not None else None,
                "watertight": bool(validation.closed_surface),
                "manifold": bool(validation.geometry_valid and validation.closed_two_manifold),
                "vertex_count": validation.vertex_count,
                "face_count": validation.face_count,
                "mesh_validation": validation.model_dump(),
                "mesh_files": mesh_files,
            })
        except (IndexError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Mesh generation or export failed for label %d (%s).", struct_id, type(exc).__name__)
            results.append({
                "id": struct_id, "name": name, "slug": slug, "volume_mm3": None, "surface_area_mm2": None,
                "watertight": False, "manifold": False, "vertex_count": 0, "face_count": 0, "mesh_files": {},
                "mesh_validation": MeshValidationReport(
                    validation_status="not_checked",
                    warnings=["Mesh generation or export failed; regenerate this structure to inspect its geometry."],
                ).model_dump(),
            })

    return results
