"""Validate discrete model labels and map their NIfTI grid into patient LPS."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from app.core.geometry import resample_label_to_reference
from app.core.segmentation_policy import SegmentationResultError

# NIfTI-1 stores affine coefficients in float32. Check local coefficients and
# full-domain displacement separately so small errors cannot accumulate unnoticed.
ORIGIN_ATOL_MM = 1e-4
SPACING_ATOL_MM = 1e-5
DIRECTION_ATOL = 1e-5
DOMAIN_ATOL_MM = 1e-3
RAS_TO_LPS = np.diag([-1, -1, 1, 1])


def _alignment_error(reason: str) -> SegmentationResultError:
    return SegmentationResultError(f"Label alignment failed: {reason}.")


@dataclass(frozen=True)
class Grid:
    size: tuple[int, int, int]
    origin: np.ndarray
    spacing: np.ndarray
    direction: np.ndarray
    space_codes: frozenset[int] = frozenset()

    @property
    def support_corners(self) -> np.ndarray:
        return np.array(list(product(*[(-0.5, n - 0.5) for n in self.size])))

    def physical_points(self, indices: np.ndarray) -> np.ndarray:
        return (indices * self.spacing) @ self.direction.T + self.origin

    def covers(self, reference: "Grid") -> bool:
        return self.contains(reference.physical_points(reference.support_corners))

    def contains(self, points: np.ndarray) -> bool:
        # Express each physical point in this grid's oriented axes.
        local = np.linalg.solve(self.direction, (points - self.origin).T).T
        return bool(np.all(local >= -0.5 * self.spacing - DOMAIN_ATOL_MM)
                    and np.all(local <= (np.array(self.size) - 0.5) * self.spacing + DOMAIN_ATOL_MM))

    def matches(self, other: "Grid") -> bool:
        if self.size != other.size:
            return False
        corners = self.support_corners
        return (
            np.allclose(self.origin, other.origin, atol=ORIGIN_ATOL_MM, rtol=0)
            and np.allclose(self.spacing, other.spacing, atol=SPACING_ATOL_MM, rtol=0)
            and np.allclose(self.direction, other.direction, atol=DIRECTION_ATOL, rtol=0)
            and np.max(np.linalg.norm(self.physical_points(corners) - other.physical_points(corners), axis=1))
            <= DOMAIN_ATOL_MM
        )


def _grid_from_affine(size: tuple[int, int, int], affine: np.ndarray) -> Grid:
    if not np.isfinite(affine).all():
        raise _alignment_error("the affine contains non-finite values")
    axes = affine[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise _alignment_error("the affine has invalid spacing")
    direction = axes / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=DIRECTION_ATOL, rtol=0):
        raise _alignment_error("the affine has non-orthogonal axes")
    if np.linalg.det(direction) <= 0:
        raise _alignment_error("the affine has reflected coordinates")
    return Grid(size, affine[:3, 3], spacing, direction)


def _nifti_grid(image: nib.Nifti1Image | nib.Nifti2Image) -> Grid:
    if len(image.shape) != 3 or min(image.shape) <= 0:
        raise SegmentationResultError("Invalid external output or reference: expected a scalar 3D NIfTI image.")
    if image.header.get_xyzt_units()[0] != "mm":
        raise _alignment_error("the affine does not declare millimetres")
    forms = [(affine, code) for affine, code in (image.get_sform(coded=True), image.get_qform(coded=True)) if code > 0]
    if any(code not in (1, 2) for _, code in forms):
        raise _alignment_error("the NIfTI affine declares a non-patient template space")
    grids = [_grid_from_affine(image.shape, RAS_TO_LPS @ affine) for affine, _ in forms]
    if not grids:
        raise _alignment_error("the NIfTI has no coded spatial affine")
    if len(grids) == 2 and not grids[0].matches(grids[1]):
        raise _alignment_error("the NIfTI qform and sform disagree")
    grid = grids[0]
    return Grid(grid.size, grid.origin, grid.spacing, grid.direction, frozenset(code for _, code in forms))


def read_nifti_grid(path: Path) -> tuple[nib.Nifti1Image | nib.Nifti2Image, Grid]:
    try:
        image = nib.load(path)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise SegmentationResultError("Invalid external output or reference: expected a NIfTI image.")
        return image, _nifti_grid(image)
    except SegmentationResultError:
        raise
    except Exception:
        raise _alignment_error("the NIfTI spatial metadata could not be read") from None


def grid_from_image(image: sitk.Image) -> Grid:
    """Validate the in-memory SimpleITK physical grid."""
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or min(image.GetSize()) <= 0:
        raise _alignment_error("the image is not scalar 3D")
    spacing = np.asarray(image.GetSpacing())
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise _alignment_error("the image has invalid spacing")
    affine = np.eye(4)
    affine[:3, :3] = np.reshape(image.GetDirection(), (3, 3)) * spacing
    affine[:3, 3] = image.GetOrigin()
    return _grid_from_affine(image.GetSize(), affine)


def validate_reference_grid(reference_path: Path, reference: sitk.Image) -> Grid:
    """Check the corrected image's coded transform against its SimpleITK LPS grid."""
    _, header_grid = read_nifti_grid(reference_path)
    ref_grid = grid_from_image(reference)
    if not ref_grid.matches(header_grid):
        raise _alignment_error("the corrected reference affine disagrees with its patient-LPS image grid")
    return Grid(ref_grid.size, ref_grid.origin, ref_grid.spacing, ref_grid.direction, header_grid.space_codes)


def align_external_labels(
    label_path: Path, reference: sitk.Image, ref_grid: Grid, class_map: dict[int, str]
) -> sitk.Image:
    """Return a discrete label image on the validated reference grid."""
    labels, _ = align_nifti_labels(label_path, reference, ref_grid, class_map=class_map, allow_resampling=True)
    return labels


def discrete_label_ids(labels: np.ndarray) -> set[int]:
    """Validate the representation and return foreground class IDs."""
    if labels.dtype.kind not in "iuf" or not np.isfinite(labels).all():
        raise SegmentationResultError("Invalid external output: labels must be real and finite.")
    if np.min(labels) < 0 or np.max(labels) > np.iinfo(np.uint16).max:
        raise SegmentationResultError("Invalid external output: label IDs must be between 0 and 65535.")
    ids = np.unique(labels)
    if ids.dtype.kind == "f" and np.any(ids != np.rint(ids)):
        raise SegmentationResultError("Invalid external output: labels must be integer values.")
    return {int(label) for label in ids if label != 0}


def align_nifti_labels(
    label_path: Path,
    reference: sitk.Image,
    ref_grid: Grid,
    *,
    class_map: dict[int, str] | None,
    allow_resampling: bool,
    require_common_space: bool = False,
) -> tuple[sitk.Image, bool]:
    """Read discrete NIfTI labels, using physical nearest-neighbor alignment when justified."""
    image, label_grid = read_nifti_grid(label_path)
    if require_common_space and not label_grid.space_codes.intersection(ref_grid.space_codes):
        raise _alignment_error("the NIfTI images declare different coordinate spaces")
    try:
        labels = np.asanyarray(image.dataobj)
    except Exception:
        raise SegmentationResultError("Invalid external output: label pixels could not be read.") from None
    ids = discrete_label_ids(labels)
    if class_map is not None and ids - class_map.keys():
        raise SegmentationResultError("Invalid external output: a label ID is absent from the selected task class map.")

    matching_grid = label_grid.matches(ref_grid)
    if not matching_grid and not allow_resampling:
        raise _alignment_error("the grids differ and shared-frame resampling was not authorized")
    if not matching_grid and not label_grid.covers(ref_grid):
        raise _alignment_error("the label grid does not cover the corrected reference domain")
    if require_common_space and not matching_grid:
        # Evaluate actual annotation centres, including foreground outside a
        # smaller image grid that would otherwise be cropped during resampling.
        for x in np.flatnonzero(np.any(labels, axis=(1, 2))):
            yz = np.argwhere(labels[x] != 0)
            indices = np.column_stack((np.full(len(yz), x), yz))
            if not ref_grid.contains(label_grid.physical_points(indices)):
                raise _alignment_error("ground-truth foreground extends outside the reference domain")
    # nibabel arrays are XYZ in NIfTI RAS; SimpleITK arrays are ZYX in LPS.
    output = sitk.GetImageFromArray(labels.T.astype(np.uint16), isVector=False)
    if matching_grid:
        # Canonicalize header round-off only after proving grid equivalence.
        output.CopyInformation(reference)
        return output, False
    output.SetOrigin(label_grid.origin.tolist())
    output.SetSpacing(label_grid.spacing.tolist())
    output.SetDirection(label_grid.direction.ravel().tolist())
    aligned = resample_label_to_reference(output, reference)
    if require_common_space and discrete_label_ids(sitk.GetArrayViewFromImage(aligned)) != ids:
        raise _alignment_error("ground-truth resampling would discard a foreground class")
    return aligned, True
