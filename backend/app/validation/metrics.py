"""Voxel-lattice segmentation metrics in a validated common patient-space grid."""

import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk

from app.core.label_alignment import discrete_label_ids, grid_from_image
from app.core.segmentation_policy import SegmentationResultError

TARGET_DICE = 0.90
TARGET_MSD_MM = 2.0
TARGET_HD95_MM = 5.0
TARGET_VOL_ERR_PCT = 3.0
TARGET_RUNTIME_SEC = 300.0

TARGETS = {
    "target_dice": TARGET_DICE,
    "target_msd_mm": TARGET_MSD_MM,
    "target_hd95_mm": TARGET_HD95_MM,
    "target_vol_err_pct": TARGET_VOL_ERR_PCT,
    "target_runtime_sec": TARGET_RUNTIME_SEC,
}
ACCURACY_METRICS = ("dice", "msd_mm", "hd95_mm", "vol_err_pct")


def validate_class_map(label_map: dict[int, str]) -> None:
    """Require unique, positive UInt16 class IDs and unique class names."""
    if (
        not isinstance(label_map, dict)
        or any(type(label) is not int or not 0 < label <= 65535 for label in label_map)
        or any(not isinstance(name, str) or not name.strip() for name in label_map.values())
        or len(set(label_map.values())) != len(label_map)
    ):
        raise ValueError("Invalid class map. Use unique labels between 1 and 65535 and unique class names.")


def _surface_distances(pred: np.ndarray, truth: np.ndarray, spacing_zyx: tuple) -> tuple[float, float]:
    """Pool both directed distances between six-connected boundary voxel centres."""
    connectivity = ndi.generate_binary_structure(3, 1)
    pred_surface = pred & ~ndi.binary_erosion(pred, structure=connectivity, border_value=0)
    truth_surface = truth & ~ndi.binary_erosion(truth, structure=connectivity, border_value=0)
    pred_to_truth = ndi.distance_transform_edt(~truth_surface, sampling=spacing_zyx)[pred_surface]
    truth_to_pred = ndi.distance_transform_edt(~pred_surface, sampling=spacing_zyx)[truth_surface]
    distances = np.concatenate((pred_to_truth, truth_to_pred))
    return float(np.mean(distances)), float(np.percentile(distances, 95, method="linear"))


def compute_segmentation_metrics(
    pred_img: sitk.Image,
    gt_img: sitk.Image,
    label_map: dict[int, str] | None = None,
) -> list[dict]:
    """Score the union of observed and explicitly required class IDs on a common grid.

    A provided map declares required classes. Unexpected predictions are scored
    separately. Both-empty classes have undefined overlap and fail if required.
    """
    if label_map is not None:
        validate_class_map(label_map)
    names = label_map or {}
    try:
        if not grid_from_image(pred_img).matches(grid_from_image(gt_img)):
            raise ValueError("Prediction and ground truth must share the validated physical grid.")
        pred = sitk.GetArrayViewFromImage(pred_img)
        truth = sitk.GetArrayViewFromImage(gt_img)
        pred_ids, truth_ids = discrete_label_ids(pred), discrete_label_ids(truth)
    except SegmentationResultError as exc:
        raise ValueError(str(exc)) from exc
    if label_map is not None and truth_ids - names.keys():
        raise ValueError("Ground truth contains an ID absent from the declared class map.")

    spacing_xyz = gt_img.GetSpacing()
    voxel_volume = float(np.prod(spacing_xyz))
    if not np.isfinite(voxel_volume) or voxel_volume <= 0:
        raise ValueError("The evaluation grid has an invalid voxel volume.")

    rows = []
    for label in sorted(pred_ids | truth_ids | names.keys()):
        pred_mask = pred == label
        truth_mask = truth == label
        pred_count = int(np.count_nonzero(pred_mask))
        truth_count = int(np.count_nonzero(truth_mask))
        pred_volume, truth_volume = pred_count * voxel_volume, truth_count * voxel_volume
        total = pred_count + truth_count
        dice = 2 * int(np.count_nonzero(pred_mask & truth_mask)) / total if total else None
        volume_error = 100 * abs(pred_count - truth_count) / truth_count if truth_count else None

        msd = hd95 = None
        misses = []
        status = "measured"
        if pred_count and truth_count:
            msd, hd95 = (0.0, 0.0) if pred_count == truth_count and dice == 1 else _surface_distances(
                pred_mask, truth_mask, spacing_xyz[::-1]
            )
        elif not total:
            status = "missing_both"
            misses.append("MISS: The required structure is absent from both masks.")
        elif not pred_count:
            status = "missing_prediction"
            misses.append("MISS: Empty prediction mask (zero foreground voxels).")
        else:
            status = "unexpected_prediction"
            misses.append("MISS: Predicted structure has no ground-truth foreground.")

        values = dict(zip(ACCURACY_METRICS, (dice, msd, hd95, volume_error)))
        if any(value is not None and not np.isfinite(value) for value in (*values.values(), pred_volume, truth_volume)):
            raise ValueError("A numerical metric could not be computed on this physical grid.")

        checks = {
            "dice": None if dice is None else dice >= TARGET_DICE,
            "msd_mm": None if msd is None else msd <= TARGET_MSD_MM,
            "hd95_mm": None if hd95 is None else hd95 <= TARGET_HD95_MM,
            "vol_err_pct": None if volume_error is None else volume_error <= TARGET_VOL_ERR_PCT,
        }
        for metric, target, relation in (
            ("dice", TARGET_DICE, "<"),
            ("msd_mm", TARGET_MSD_MM, ">"),
            ("hd95_mm", TARGET_HD95_MM, ">"),
            ("vol_err_pct", TARGET_VOL_ERR_PCT, ">"),
        ):
            if checks[metric] is False:
                name = {"dice": "Dice", "msd_mm": "MSD", "hd95_mm": "HD95", "vol_err_pct": "Volume error"}[metric]
                misses.append(f"{name} {values[metric]:.8g} {relation} target {target:g}")

        rows.append({
            "id": label,
            "name": names.get(label, f"label_{label}"),
            **values,
            "vol_gt_mm3": truth_volume,
            "vol_pred_mm3": pred_volume,
            "metric_status": status,
            "target_outcomes": checks,
            "passed_all_targets": all(outcome is True for outcome in checks.values()),
            "misses": misses,
        })
    return rows
