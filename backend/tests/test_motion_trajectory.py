"""Independent synthetic validation of in-plane correction without truth inputs."""

import numpy as np
import pytest
import SimpleITK as sitk

from app.core.motion import correct_slice_motion, inject_slice_motion
from app.validation.run_benchmark import run_phantom_benchmark


def _ellipsoid(spacing):
    shape = (47, 90, 96)
    z, y, x = [(axis - (n - 1) / 2) * step for axis, n, step in zip(
        np.ogrid[tuple(slice(0, n) for n in shape)], shape, spacing[::-1],
    )]
    inside = (z / 20)**2 + ((x - .14*z) / 24)**2 + ((y + .06*z) / 22)**2 <= 1
    reference = sitk.GetImageFromArray(np.where(inside, 400., -1000.).astype(np.float32))
    reference.SetSpacing(spacing)
    reference.SetOrigin((22., -39., 3.))
    reference.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    return reference, inside


@pytest.mark.parametrize(("seed", "spacing"), [(17, (.75, 1.2, 1.6)), (123, (1.4, .85, 1.2))])
def test_held_out_anisotropic_motion_improves_overlap_and_vector_error(seed, spacing):
    reference, inside = _ellipsoid(spacing)
    vectors = []
    moved, magnitudes = inject_slice_motion(reference, 5., seed, calibrated_hu=True, injected_offsets_xy_mm=vectors)
    corrected, stats = correct_slice_motion(moved, calibrated_hu=True, injected_offsets_xy_mm=vectors)
    blind, _ = correct_slice_motion(moved, calibrated_hu=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(corrected), sitk.GetArrayFromImage(blind))

    def overlap(image):
        mask = sitk.GetArrayViewFromImage(image) > -200
        return 2 * (mask & inside).sum() / (mask.sum() + inside.sum())

    assert overlap(corrected) > .95 and overlap(corrected) > overlap(moved) + .04
    active = np.asarray(magnitudes) > 0
    errors = np.asarray(stats["per_slice_residual_shift_mm"])[active]
    assert np.sqrt(np.mean(errors**2)) < 1.4
    assert stats["residual_metric"] == "synthetic_vector_error"
    assert corrected.GetDirection() == reference.GetDirection()
    assert corrected.GetOrigin() == reference.GetOrigin()
    assert corrected.GetSpacing() == reference.GetSpacing()


def test_unperturbed_drift_and_unmeasurable_input_are_not_resampled():
    reference, _ = _ellipsoid((.75, 1.2, 1.6))
    result, info = correct_slice_motion(reference, calibrated_hu=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(reference), sitk.GetArrayFromImage(result))
    assert not info["applied"]
    flat = sitk.Image([10, 10, 12], sitk.sitkFloat32)
    result, info = correct_slice_motion(flat)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(flat), sitk.GetArrayFromImage(result))
    assert not info["applied"] and info["max_residual_shift_mm"] is None
    assert info["flagged"] and info["evaluated_slices"] == 0


def test_current_phantom_method_meets_unchanged_targets():
    summary = run_phantom_benchmark(save_in_workspace=False)
    assert summary["targets"]["target_dice"] == .90
    assert summary["evaluated_cases"] == summary["passed_cases"] == 3
    assert summary["rows"][0]["dice"] == 0.9886936920820065
    assert summary["rows"][1]["dice"] == 0.9876796714579056
    assert summary["rows"][2]["dice"] >= .90
    assert summary["cases"][2]["motion"]["residual_metric"] == "synthetic_vector_error"
