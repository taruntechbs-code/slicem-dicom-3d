"""Measure reconstruction stages against independent analytical surfaces in LPS mm."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from app.core.mesh import generate_structure_meshes
from app.core.mesh_validation import validate_mesh


FIXTURES = (
    ("sphere", (1., 1., 1.), 0., (13., 13., 13.), False),
    ("oblique-sphere", (.75, 1., 1.25), .43, (13., 13., 13.), False),
    ("oblique-box", (.75, 1.1, 1.4), -.65, (12., 9., 7.), True),
    ("holdout-small-sphere", (.65, .85, 1.1), .72, (8., 8., 8.), False),
)
SETTINGS = {"published": (20, .1, .5), "mild": (12, .1, .5), "less-decimation": (20, .1, .25)}
BACKEND_STAGES = ("extraction", "smoothing", "decimation", "repair", "final")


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


def run_mesh_accuracy():
    results = []
    with TemporaryDirectory(prefix="slicem-mesh-accuracy-") as temporary:
        for name, spacing, angle, extent, box in FIXTURES:
            case = Path(temporary) / name
            case.mkdir()
            c, s = np.cos(angle), np.sin(angle)
            basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            size = np.ceil(2 * (np.array(extent) + 5) / spacing).astype(int) + 1
            z, y, x = np.indices(size[::-1])
            xyz = np.stack((x, y, z), axis=-1) * spacing - (size - 1) * np.array(spacing) / 2
            image = sitk.GetImageFromArray((_distance(xyz, np.array(extent), box) <= 0).astype(np.uint8))
            center = np.array([-24., 50., 7.])
            image.SetSpacing(spacing)
            image.SetDirection(basis.ravel())
            image.SetOrigin(center - basis @ ((size - 1) * np.array(spacing) / 2))
            sitk.WriteImage(image, case / "labels.nii.gz")
            mask = sitk.GetArrayViewFromImage(image)
            for setting, (iterations, pass_band, reduction) in SETTINGS.items():
                stages = {}
                def observe(label, stage, surface):
                    assert label == 1
                    stages[stage] = score_surface(surface, center, basis, extent, box)

                result, = generate_structure_meshes(
                    case, iterations, pass_band, reduction, observe_stage=observe,
                )
                if not result["mesh_files"]:
                    raise RuntimeError(f"Synthetic reconstruction failed for {name}, {setting}")
                results.append({
                    "fixture": name, "setting": setting, "parameters": [iterations, pass_band, reduction],
                    "spacing_mm_xyz": spacing, "voxel_volume_mm3": float(np.count_nonzero(mask) * np.prod(spacing)),
                    "stages": {stage: stages.get(stage) for stage in BACKEND_STAGES},
                })
    return {
        "method": "Analytical sphere or box, LPS mm, sampled vertices and triangle centroids",
        "missing_decimation": "The optional backend did not expose a decimated surface",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run_mesh_accuracy(), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
