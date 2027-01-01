"""In-plane slice motion correction and deterministic synthetic validation."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
import SimpleITK as sitk

from app.core.geometry import intensity_background
from app.models.schemas import MotionReport


def _in_plane_slice(volume: np.ndarray, index: int, spacing_xy: Tuple[float, float]) -> sitk.Image:
    """Represent a parallel slice in its own 2D millimetre coordinates.

    Dropping a patient axis from an oblique/sagittal 3D direction can distort
    or collapse the 2D basis. The 3D patient affine is restored after joining
    slices on the same reference lattice.
    """
    plane = sitk.GetImageFromArray(volume[index])
    plane.SetSpacing(spacing_xy)
    return plane


def inject_slice_motion(
    img: sitk.Image,
    max_shift_mm: float = 5.0,
    seed: int = 42,
    *,
    calibrated_hu: bool = False,
    injected_offsets_xy_mm: list[tuple[float, float]] | None = None,
) -> Tuple[sitk.Image, List[float]]:
    """Inject deterministic in-plane translations into interior non-empty slices.

    Boundary slices (first and last non-empty slices) and empty/background slices
    are anchored (0.0 mm shift) to simulate standard clinical motion artifacts.

    Args:
        img: 3D input SimpleITK image.
        max_shift_mm: Maximum translation magnitude in mm.
        seed: Random seed for deterministic reproducibility.

    Returns:
        Tuple of (perturbed_sitk_image, list_of_true_per_slice_shift_magnitudes_mm).
    """
    rng = np.random.RandomState(seed)

    size = img.GetSize()  # (X, Y, Z)
    num_slices = size[2]

    volume = sitk.GetArrayViewFromImage(img)
    spacing_xy = img.GetSpacing()[:2]
    default_bg = intensity_background(volume, calibrated_hu)

    # Identify non-empty slices
    non_empty_indices: List[int] = []
    for z in range(num_slices):
        arr_2d = volume[z]
        if _has_slice_content(arr_2d, calibrated_hu):
            non_empty_indices.append(z)

    # Interior non-empty slices exclude the first and last non-empty anchor slices
    interior_set = set(non_empty_indices[1:-1]) if len(non_empty_indices) > 2 else set()

    shifted_slices: List[sitk.Image] = []
    shift_magnitudes_mm: List[float] = []

    for z in range(num_slices):
        slice_2d = _in_plane_slice(volume, z, spacing_xy)

        if z in interior_set and max_shift_mm > 1e-4:
            # Generate random angle and magnitude in [0.4 * max_shift, max_shift]
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            mag = float(rng.uniform(0.4 * max_shift_mm, max_shift_mm))
            dx = mag * np.cos(angle)
            dy = mag * np.sin(angle)

            # In SimpleITK Resample, T(p_out) = p_in.
            # To move image by (+dx, +dy), translation transform offset is (-dx, -dy)
            tx = sitk.TranslationTransform(2, (-float(dx), -float(dy)))
            shifted_slice = sitk.Resample(
                slice_2d,
                slice_2d,
                tx,
                sitk.sitkLinear,
                default_bg,
            )
            shift_magnitudes_mm.append(round(mag, 4))
            if injected_offsets_xy_mm is not None:
                injected_offsets_xy_mm.append((float(dx), float(dy)))
            shifted_slices.append(shifted_slice)
        else:
            shift_magnitudes_mm.append(0.0)
            if injected_offsets_xy_mm is not None:
                injected_offsets_xy_mm.append((0., 0.))
            shifted_slices.append(slice_2d)

    perturbed_img = sitk.JoinSeries(shifted_slices)
    perturbed_img.CopyInformation(img)

    return perturbed_img, shift_magnitudes_mm


def _has_slice_content(values: np.ndarray, calibrated_hu: bool) -> bool:
    return float(np.std(values)) > 15.0 and (not calibrated_hu or float(np.max(values)) > -500.0)


def _correct_sequential(
    img: sitk.Image,
    known_initial_shifts_mm: Optional[List[float]] = None,
    case_dir: Optional[Path] = None,
    max_expected_shift: float = 8.0,
    *,
    calibrated_hu: bool = False,
) -> Tuple[sitk.Image, Dict[str, Any]]:
    """Perform slice-by-slice 2D rigid registration along Z to correct motion artifacts.

    Args:
        img: 3D input SimpleITK image.
        known_initial_shifts_mm: Optional list of true injected shift magnitudes for testing.
        case_dir: Optional path to save volume_corrected.nii.gz.

    Returns:
        Tuple of (corrected_sitk_image, motion_metrics_dict).
    """
    size = img.GetSize()  # (X, Y, Z)
    num_slices = size[2]
    spacing = img.GetSpacing()
    min_voxel_spacing = float(min(spacing))

    volume = sitk.GetArrayViewFromImage(img)
    default_bg = intensity_background(volume, calibrated_hu)

    aligned_slices: List[sitk.Image] = []
    initial_shifts_mm: List[float] = []
    residual_shifts_mm: List[float] = []

    reference_slice: Optional[sitk.Image] = None

    for z in range(num_slices):
        slice_2d = _in_plane_slice(volume, z, spacing[:2])
        arr = volume[z]
        has_content = _has_slice_content(arr, calibrated_hu)

        known_init = known_initial_shifts_mm[z] if known_initial_shifts_mm and z < len(known_initial_shifts_mm) else 0.0

        if not has_content:
            # Empty / air slice: keep unchanged
            aligned_slices.append(slice_2d)
            initial_shifts_mm.append(known_init)
            residual_shifts_mm.append(0.0)
            continue

        if reference_slice is None:
            # First slice with valid anatomical content becomes the coordinate anchor
            reference_slice = slice_2d
            aligned_slices.append(slice_2d)
            initial_shifts_mm.append(known_init)
            residual_shifts_mm.append(0.0)
            continue

        # Register slice_2d (moving) to reference_slice (fixed)
        arr_ref = sitk.GetArrayViewFromImage(reference_slice)
        mask_ref = arr_ref > (-200.0 if calibrated_hu else np.mean(arr_ref))
        mask_mov = arr > (-200.0 if calibrated_hu else np.mean(arr))

        if np.any(mask_ref) and np.any(mask_mov):
            y_r, x_r = np.where(mask_ref)
            y_m, x_m = np.where(mask_mov)
            com_shift = float(np.hypot(
                (np.mean(x_m) - np.mean(x_r)) * spacing[0],
                (np.mean(y_m) - np.mean(y_r)) * spacing[1],
            ))
            if com_shift <= max_expected_shift:
                dx_init = float(np.mean(x_m) - np.mean(x_r)) * spacing[0]
                dy_init = float(np.mean(y_m) - np.mean(y_r)) * spacing[1]
            else:
                dx_init, dy_init = 0.0, 0.0
        else:
            dx_init, dy_init = 0.0, 0.0

        tx = sitk.TranslationTransform(2)
        tx.SetOffset((dx_init, dy_init))

        reg_method = sitk.ImageRegistrationMethod()
        reg_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg_method.SetInterpolator(sitk.sitkLinear)
        reg_method.SetOptimizerAsRegularStepGradientDescent(
            learningRate=0.002,
            minStep=1e-4,
            numberOfIterations=5,
        )
        reg_method.SetInitialTransform(tx, inPlace=True)

        try:
            reg_method.Execute(reference_slice, slice_2d)
        except Exception:
            pass

        ox, oy = tx.GetOffset()
        rec_mag = float(np.hypot(ox, oy))
        if rec_mag > max_expected_shift:
            # Shift exceeded physical threshold (likely anatomical variance between slices, not motion artifact)
            # Revert to identity (0 shift) for this slice
            tx.SetOffset((0.0, 0.0))
            rec_mag = 0.0

        # Resample moving slice with the recovered transformation
        aligned_slice = sitk.Resample(
            slice_2d,
            reference_slice,
            tx,
            sitk.sitkLinear,
            default_bg,
        )
        aligned_slices.append(aligned_slice)

        # Compute residual error
        if known_initial_shifts_mm is not None:
            res_mag = round(float(abs(known_init - rec_mag)), 4)
            initial_shifts_mm.append(known_init)
            residual_shifts_mm.append(res_mag)
        else:
            initial_shifts_mm.append(round(rec_mag, 4))
            arr_al = sitk.GetArrayViewFromImage(aligned_slice)
            mask_al = arr_al > (-200.0 if calibrated_hu else np.mean(arr_al))
            if np.any(mask_ref) and np.any(mask_al):
                y_a, x_a = np.where(mask_al)
                res_shift = float(np.hypot(
                    (np.mean(x_a) - np.mean(x_r)) * spacing[0],
                    (np.mean(y_a) - np.mean(y_r)) * spacing[1],
                ))
            else:
                res_shift = 0.0
            residual_shifts_mm.append(round(res_shift, 4))

        # Update running reference to maintain continuous inter-slice coherence
        reference_slice = aligned_slice

    corrected_img = sitk.JoinSeries(aligned_slices)
    corrected_img.CopyInformation(img)

    max_residual = float(max(residual_shifts_mm)) if residual_shifts_mm else 0.0
    flagged = max_residual > min_voxel_spacing
    status = "WARN" if flagged else "PASS"

    # Save volume_corrected.nii.gz if case_dir is supplied
    if case_dir:
        case_dir = Path(case_dir)
        case_dir.mkdir(parents=True, exist_ok=True)
        out_path = case_dir / "volume_corrected.nii.gz"
        sitk.WriteImage(corrected_img, str(out_path))

    metrics = {
        "applied": True,
        "per_slice_initial_shift_mm": initial_shifts_mm,
        "per_slice_residual_shift_mm": residual_shifts_mm,
        "max_residual_shift_mm": round(max_residual, 4),
        "flagged": flagged,
        "status": status,
    }

    return corrected_img, metrics


def _centers_in_plane(volume, spacing_xy, background):
    """Measure weighted centroids of fully contained signals."""
    centers = np.full((len(volume), 2), np.nan)
    for index, plane in enumerate(volume):
        low, high = np.percentile(plane, 10), np.max(plane)
        if high <= low or not np.isfinite(high - low):
            continue
        mask = plane > low + 0.2 * (high - low)
        if np.count_nonzero(mask) < 9 or any(
            np.any(edge) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])
        ):
            continue
        # Continuous weights retain subpixel shifts better than binary centers.
        weights = np.maximum(plane.astype(np.float64) - max(background, low), 0)
        y_weights, x_weights = weights.sum(axis=1), weights.sum(axis=0)
        mass = x_weights.sum()
        if mass > 0:
            centers[index] = [
                np.dot(np.arange(len(x_weights)), x_weights) * spacing_xy[0] / mass,
                np.dot(np.arange(len(y_weights)), y_weights) * spacing_xy[1] / mass,
            ]
    return centers


def _robust_trend(observed, spacing_z):
    """Estimate low-frequency anatomical drift without a running reference."""
    sigma = max(1.5, 6.0 / spacing_z)
    trend = gaussian_filter1d(observed, sigma, axis=0, mode="nearest")
    for _ in range(3):
        lengths = np.linalg.norm(observed - trend, axis=1)
        cutoff = max(0.5, 1.5 * float(np.median(lengths)))
        weights = np.minimum(1.0, cutoff / np.maximum(lengths, 1e-6))[:, None]
        trend = (
            gaussian_filter1d(observed * weights, sigma, axis=0, mode="nearest")
            / gaussian_filter1d(weights, sigma, axis=0, mode="nearest")
        )
    return trend


def correct_slice_motion(
    img: sitk.Image,
    known_initial_shifts_mm: Optional[List[float]] = None,
    case_dir: Optional[Path] = None,
    max_expected_shift: float = 8.0,
    *,
    calibrated_hu: bool = False,
    injected_offsets_xy_mm: list[tuple[float, float]] | None = None,
    method: str = "robust",
) -> Tuple[sitk.Image, Dict[str, Any]]:
    """Correct impulsive in-plane drift, preserving the patient lattice.

    Synthetic truth affects reported residuals only. Real-data residuals are
    deviations from a fitted trajectory rather than independent ground truth.
    """
    if method == "sequential":
        corrected, metrics = _correct_sequential(
            img, known_initial_shifts_mm, case_dir, max_expected_shift, calibrated_hu=calibrated_hu,
        )
        metrics.update(method="sequential", residual_metric="legacy_estimate")
        return corrected, metrics
    if method != "robust":
        raise ValueError("Unknown slice motion correction method.")
    if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Motion correction requires a scalar 3D image.")

    volume = sitk.GetArrayViewFromImage(img)
    truth = None
    if injected_offsets_xy_mm is not None:
        truth = np.asarray(injected_offsets_xy_mm, dtype=float)
        if truth.shape != (len(volume), 2) or not np.isfinite(truth).all():
            raise ValueError("Synthetic translation truth must supply a finite XY vector per slice.")
    if known_initial_shifts_mm is not None:
        magnitudes = np.asarray(known_initial_shifts_mm, dtype=float)
        if magnitudes.shape != (len(volume),) or not np.isfinite(magnitudes).all() or np.any(magnitudes < 0):
            raise ValueError("Synthetic shift magnitudes must supply one finite nonnegative value per slice.")
    sx, sy, sz = img.GetSpacing()
    floor = intensity_background(volume, calibrated_hu)
    centers = _centers_in_plane(volume, (sx, sy), floor)
    offsets = np.zeros_like(centers)
    deviation = np.zeros_like(centers)
    usable = np.flatnonzero(np.isfinite(centers).all(axis=1))
    measured = np.zeros(len(volume), dtype=bool)
    for indices in np.split(usable, np.flatnonzero(np.diff(usable) > 1) + 1):
        if len(indices) < 6:
            continue
        observed = centers[indices]
        residual = observed - _robust_trend(observed, sz)
        deviation[indices] = residual
        measured[indices] = True
        magnitudes = np.linalg.norm(residual, axis=1)
        if np.median(magnitudes) <= 0.35 * min(sx, sy):
            continue
        valid = (magnitudes >= 0.35 * min(sx, sy)) & (magnitudes <= max_expected_shift)
        offsets[indices[valid]] = residual[valid]

    output = []
    for index, shift in enumerate(offsets):
        plane = _in_plane_slice(volume, index, (sx, sy))
        if np.any(shift):
            transform = sitk.TranslationTransform(2, shift.tolist())
            plane = sitk.Resample(plane, plane, transform, sitk.sitkLinear, floor)
        output.append(plane)
    corrected = sitk.JoinSeries(output)
    corrected.CopyInformation(img)
    if case_dir is not None:
        case_dir.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(corrected, str(case_dir / "volume_corrected.nii.gz"))

    initial = np.linalg.norm(deviation, axis=1)
    residual = np.linalg.norm(deviation - offsets, axis=1)
    residual_metric = "trajectory_estimate"
    if truth is not None:
        initial = np.linalg.norm(truth, axis=1)
        residual = np.linalg.norm(truth - offsets, axis=1)
        residual_metric = "synthetic_vector_error"
    elif known_initial_shifts_mm is not None:
        initial = magnitudes
        residual = np.abs(initial - np.linalg.norm(offsets, axis=1))
        residual_metric = "synthetic_magnitude_difference"
    has_measurement = residual_metric != "trajectory_estimate" or bool(np.any(measured))
    maximum = float(residual.max()) if has_measurement else None
    flagged = maximum is None or maximum > min(sx, sy)
    return corrected, {
        "applied": bool(np.any(offsets)),
        "method": method, "residual_metric": residual_metric,
        "per_slice_initial_shift_mm": initial.round(4).tolist() if has_measurement else [],
        "per_slice_residual_shift_mm": residual.round(4).tolist() if has_measurement else [],
        "max_residual_shift_mm": round(maximum, 4) if maximum is not None else None,
        "flagged": flagged, "status": "WARN" if flagged else "PASS",
        "evaluated_slices": int(measured.sum()),
    }


class MotionCorrector:
    """Wrapper class for motion artifact estimation and correction."""

    def __init__(self, max_shift_threshold_mm: float = 2.0) -> None:
        self.max_shift_threshold_mm = max_shift_threshold_mm

    def estimate_and_correct(self, volume: Any) -> MotionReport:
        """Run motion correction pipeline."""
        if isinstance(volume, sitk.Image):
            _, metrics = correct_slice_motion(volume)
            return MotionReport.model_validate(metrics)

        return MotionReport(
            status="PENDING",
            applied=False,
            per_slice_initial_shift_mm=[],
            per_slice_residual_shift_mm=[],
            max_residual_shift_mm=None,
            flagged=False,
        )
