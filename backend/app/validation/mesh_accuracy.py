"""Measure reconstruction stages against independent analytical surfaces in LPS mm."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from app.core.mesh import MESH_PROFILES, generate_structure_meshes
from app.core.mesh_validation import validate_mesh


FIXTURES = (
    ("sphere", (1., 1., 1.), 0., (13., 13., 13.), False),
    ("oblique-sphere", (.75, 1., 1.25), .43, (13., 13., 13.), False),
    ("oblique-box", (.75, 1.1, 1.4), -.65, (12., 9., 7.), True),
    ("holdout-small-sphere", (.65, .85, 1.1), .72, (8., 8., 8.), False),
)
SETTINGS = {"published": (20, .1, .5), "mild": (12, .1, .5), "less-decimation": (20, .1, .25)}
BACKEND_STAGES = ("extraction", "smoothing", "decimation", "repair", "final")
BOX_GRID_PHASES = (np.arange(8) + 0.5) / 8


def _distance(points, extent, box):
    if box:
        q = np.abs(points) - extent
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0)
    return np.linalg.norm(points, axis=-1) - extent[0]


def score_surface(mesh, center, basis, extent, box=False):
    """One-way point samples against the exact analytical surface.

    Sample each vertex and triangle centroid. Quantiles weight these samples
    equally. They are neither area weighted nor symmetric Hausdorff distances.
    """
    validation = validate_mesh(mesh.vertices, mesh.faces)
    points = np.vstack((mesh.vertices, mesh.triangles_center))
    errors = np.abs(_distance((points - center) @ basis, np.asarray(extent), box))
    raw = validation.signed_volume_mm3
    expected = float(8 * np.prod(extent) if box else (4 / 3) * np.pi * extent[0] ** 3)
    return {
        "vertices": len(mesh.vertices), "triangles": len(mesh.faces), "reference_volume_mm3": expected,
        "signed_volume_mm3": raw,
        "eligible_volume_mm3": raw if validation.volume_measurement_status == "provisional" else None,
        "signed_volume_error_pct": None if raw is None else 100 * (raw - expected) / expected,
        "sample_mean_mm": float(np.mean(errors)), "sample_p95_mm": float(np.percentile(errors, 95)),
        "sample_max_mm": float(np.max(errors)), "topology": validation.validation_status,
        "boundary_edges": validation.boundary_edge_count, "self_intersection": validation.self_intersection_status,
    }


def _measure_fixture(case, fixture, settings, grid_phase=0.0, use_profiles=False):
    name, spacing, angle, extent, box = fixture
    case.mkdir()
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    size = np.ceil(2 * (np.array(extent) + 5) / spacing).astype(int) + 1
    grid_origin = (grid_phase - (size - 1) / 2) * np.asarray(spacing)
    z, y, x = np.indices(size[::-1])
    xyz = np.stack((x, y, z), axis=-1) * spacing + grid_origin
    mask = _distance(xyz, np.array(extent), box) <= 0
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    center = np.array([-24., 50., 7.])
    image.SetSpacing(spacing)
    image.SetDirection(basis.ravel())
    image.SetOrigin(center + basis @ grid_origin)
    sitk.WriteImage(image, case / "labels.nii.gz")
    voxel_volume = float(np.count_nonzero(mask) * np.prod(spacing))

    for setting in settings:
        parameters = (MESH_PROFILES if use_profiles else SETTINGS)[setting]
        stages = {}

        def observe(label, stage, surface):
            assert label == 1
            stages[stage] = score_surface(surface, center, basis, extent, box)

        result, = generate_structure_meshes(
            case, *parameters, profile=setting if use_profiles else None, observe_stage=observe,
        )
        if not result["mesh_files"]:
            raise RuntimeError(f"Synthetic reconstruction failed for {name}, {setting}")
        reference_volume = stages["final"]["reference_volume_mm3"]
        recorded_stages = {stage: stages.get(stage) for stage in BACKEND_STAGES}
        if use_profiles:
            recorded_stages["smoothing_accepted"] = stages["smoothing_accepted"]
        yield {
            "fixture": name, "setting": setting, "parameters": parameters,
            "spacing_mm_xyz": spacing, "voxel_volume_mm3": voxel_volume,
            "voxel_volume_error_pct": 100 * (voxel_volume - reference_volume) / reference_volume,
            "stages": recorded_stages,
        }


def run_mesh_accuracy(*, include_profiles=False):
    with TemporaryDirectory(prefix="slicem-mesh-accuracy-") as temporary:
        root = Path(temporary)
        results = [
            row for fixture in FIXTURES
            for row in _measure_fixture(root / fixture[0], fixture, SETTINGS)
        ]
        # Keep the original box as a worst-aligned control. Move only the
        # voxel lattice through a full voxel interval along each image axis.
        box = next(fixture for fixture in FIXTURES if fixture[-1])
        phases = []
        for index, phase in enumerate(BOX_GRID_PHASES):
            row, = _measure_fixture(root / f"box-phase-{index}", box, ("published",), float(phase))
            phases.append({"grid_phase_voxels_per_axis": float(phase), **row})
        profiles = [
            row for fixture in FIXTURES
            for row in _measure_fixture(root / f"profiles-{fixture[0]}", fixture, MESH_PROFILES, use_profiles=True)
        ] if include_profiles else []
    return {
        "method": "Analytical sphere or box, LPS mm, sampled vertices and triangle centroids",
        "missing_decimation": "The optional backend did not expose a decimated surface",
        "results": results,
        "box_grid_phase_sweep": phases,
        **({"reconstruction_profiles": profiles} if include_profiles else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", action="store_true", help="Also measure the supported reconstruction presets")
    args = parser.parse_args()
    result = run_mesh_accuracy(include_profiles=args.profiles)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
