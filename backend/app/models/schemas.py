"""Strict Pydantic v2 models for the SliceM CaseReport and shared data contract."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

CaseStatus = Literal["pending", "running", "pass", "warn", "fail"]
StageStatus = Literal["PASS", "WARN", "FAIL", "PENDING"]
ScanModality = str
IntensityUnit = Literal["HU", "generic"]


class ScanReport(BaseModel):
    """Metadata and dimensions extracted from the DICOM series."""

    model_config = ConfigDict(extra="forbid")

    modality: ScanModality = Field(default="UNKNOWN", description="Modality of the scan")
    intensity_unit: Optional[IntensityUnit] = Field(
        default=None, description="HU when supported by DICOM calibration, generic otherwise; null for legacy cases"
    )
    slice_count: int = Field(..., ge=0, description="Total number of 2D slices in the volume")
    rows: int = Field(..., ge=0, description="Matrix height in pixels")
    cols: int = Field(..., ge=0, description="Matrix width in pixels")
    pixel_spacing_mm: List[float] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="In-plane voxel spacing [row_spacing, col_spacing] in millimeters",
    )
    declared_thickness_mm: Optional[float] = Field(
        default=None,
        description="Nominal slice thickness declared in DICOM header (0018,0050)",
    )


class GeometryReport(BaseModel):
    """Validation report for slice spacing, ordering, gantry tilt, and continuity."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus = Field(..., description="Stage status for geometry verification")
    slices_reordered: bool = Field(..., description="Whether slices required sorting along acquisition normal")
    measured_spacing_mm: Optional[float] = Field(
        default=None,
        description="Physical slice-to-slice spacing measured from ImagePositionPatient differences",
    )
    spacing_mismatch_mm: Optional[float] = Field(
        default=None,
        description="Delta between measured slice spacing and declared thickness",
    )
    missing_slice_indices: List[int] = Field(
        default_factory=list,
        description="Detected gaps or missing slice indices along the volume axis",
    )
    gantry_tilt_deg: float = Field(
        default=0.0,
        description="Calculated gantry tilt angle in degrees",
    )
    isotropic_spacing_mm: Optional[float] = Field(
        default=None,
        description="Target voxel spacing for isotropic resampled volume",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Geometric warnings (e.g. non-uniform spacing, large tilt, missing slices)",
    )


class MotionReport(BaseModel):
    """Metrics and verification for slice-to-volume motion correction."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus = Field(..., description="Stage status for motion correction")
    applied: bool = Field(..., description="Whether motion correction registration was executed")
    method: Optional[str] = None
    residual_metric: Optional[str] = None
    evaluated_slices: Optional[int] = Field(default=None, ge=0)
    per_slice_initial_shift_mm: List[float] = Field(
        default_factory=list,
        description="Initial estimated translation shift magnitude per slice",
    )
    per_slice_residual_shift_mm: List[float] = Field(
        default_factory=list,
        description="Residual shift magnitude per slice after registration",
    )
    max_residual_shift_mm: Optional[float] = Field(
        default=None,
        description="Maximum residual displacement across all slices in mm",
    )
    flagged: bool = Field(
        ...,
        description="True if the residual exceeded the engineering tolerance or could not be evaluated",
    )


class SegmentationReport(BaseModel):
    """Execution status and hardware telemetry for anatomical segmentation."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus = Field(..., description="Stage status for anatomical segmentation")
    model_used: Optional[str] = Field(
        default=None,
        description="Identifier of segmentation model/checkpoint used",
    )
    task: Optional[str] = Field(default=None, description="Model task or cardiac checkpoint actually used")
    requested_engine: Optional[str] = Field(default=None, description="Requested engine when automatic fallback was used")
    runtime_sec: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Wall-clock inference time in seconds",
    )
    peak_vram_mb: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Peak GPU / unified memory allocated in megabytes",
    )
    device: Optional[str] = Field(
        default=None,
        description="Compute execution device (mps, gpu, cpu)",
    )
    device_used: Optional[str] = Field(
        default=None,
        description="Alias for compute execution device (mps, gpu, cpu)",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Segmentation warnings or caveats",
    )
    fallback_reason: Optional[str] = Field(
        default=None,
        description="Explanation if an automatic fallback engine was chosen",
    )


class MeshComponentReport(BaseModel):
    """Invariants of one edge-connected component of the indexed triangles."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    vertex_count: int = Field(ge=1)
    edge_count: int = Field(ge=1)
    face_count: int = Field(ge=1)
    euler_characteristic: int
    genus: Optional[int] = Field(default=None, ge=0)
    signed_volume_mm3: Optional[float] = None
    orientation: Literal["outward", "inward", "undetermined"] = "undetermined"


class MeshValidationReport(BaseModel):
    """Final indexed mesh checks. Null diagnostics were not established."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    validation_version: Literal["1"] = "1"
    validation_status: Literal["passed", "failed", "not_checked"]
    geometry_valid: Optional[bool] = None
    vertex_count: int = Field(default=0, ge=0)
    face_count: int = Field(default=0, ge=0)
    unique_edge_count: Optional[int] = Field(default=None, ge=0)
    boundary_edge_count: Optional[int] = Field(default=None, ge=0)
    non_manifold_edge_count: Optional[int] = Field(default=None, ge=0)
    non_manifold_vertex_count: Optional[int] = Field(default=None, ge=0)
    invalid_index_face_count: Optional[int] = Field(default=None, ge=0)
    repeated_index_face_count: Optional[int] = Field(default=None, ge=0)
    zero_area_face_count: Optional[int] = Field(default=None, ge=0)
    near_degenerate_face_count: Optional[int] = Field(default=None, ge=0)
    duplicate_face_count: Optional[int] = Field(default=None, ge=0)
    reversed_duplicate_face_count: Optional[int] = Field(default=None, ge=0)
    unreferenced_vertex_count: Optional[int] = Field(default=None, ge=0)
    coincident_vertex_count: Optional[int] = Field(default=None, ge=0)
    edge_manifold: Optional[bool] = None
    vertex_manifold: Optional[bool] = None
    closed_surface: Optional[bool] = None
    closed_two_manifold: Optional[bool] = None
    winding_consistent: Optional[bool] = None
    winding_conflict_edge_count: Optional[int] = Field(default=None, ge=0)
    face_component_count: Optional[int] = Field(default=None, ge=0)
    vertex_component_count: Optional[int] = Field(default=None, ge=0)
    euler_characteristic: Optional[int] = None
    components: List[MeshComponentReport] = Field(default_factory=list)
    signed_volume_mm3: Optional[float] = None
    shell_relationship: Literal["single", "separated_bounds", "undetermined"] = "undetermined"
    self_intersection_status: Literal["not_checked", "not_detected", "detected"] = "not_checked"
    self_intersection_count: Optional[int] = Field(default=None, ge=0)
    volume_measurement_status: Literal["unavailable", "provisional"] = "unavailable"
    warnings: List[str] = Field(default_factory=list)


class StructureReport(BaseModel):
    """Quantitative morphological and topological metrics for an isolated segmented organ/structure."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(..., description="Integer label identifier")
    name: str = Field(..., description="Stable structure identifier used in mesh paths and APIs")
    display_name: Optional[str] = Field(default=None, description="Scientific display label when different from the identifier")
    color: Optional[str] = Field(
        default=None,
        description="Canonical hex color code for visualization and rendering (e.g. #38BDF8)",
    )
    volume_mm3: Optional[float] = Field(
        ..., ge=0.0, description="Voxel volume before meshing or eligible surface-integral estimate after meshing"
    )
    surface_area_mm2: Optional[float] = Field(..., ge=0.0, description="Sum of valid triangle areas in square millimeters")
    voxel_volume_mm3: Optional[float] = Field(default=None, ge=0.0, description="Independent segmentation voxel count times voxel volume")
    mean_thickness_mm: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Estimated mean cortical/wall thickness in millimeters",
    )
    intensity_mean: float = Field(..., description="Mean voxel intensity in the scan intensity unit")
    intensity_std: float = Field(..., ge=0.0, description="Standard deviation of voxel intensity")
    watertight: bool = Field(..., description="Legacy flag for edge closure on newly checked meshes")
    manifold: bool = Field(..., description="Legacy flag for basic geometry and closed indexed 2-manifold checks")
    mesh_validation: Optional[MeshValidationReport] = Field(default=None, description="Null for legacy or unmeshed reports")
    vertex_count: int = Field(..., ge=0, description="Total vertices in final reconstructed mesh")
    face_count: int = Field(..., ge=0, description="Total triangular faces in reconstructed mesh")
    topology_components: int = Field(..., ge=1, description="Number of connected components")
    mesh_files: Dict[str, str] = Field(
        default_factory=dict,
        description="Relative file paths keyed by format (e.g. {'stl': 'meshes/liver.stl', 'obj': 'meshes/liver.obj'})",
    )
    sphericity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Sphericity estimate from eligible provisional mesh volume and triangle surface area",
    )
    tissue_composition: Optional[Dict[str, float]] = Field(
        default=None,
        description="Percentage of organ voxels in calibrated HU bands (air_lung, fat, soft_tissue, bone_calcification)",
    )


class CaseReport(BaseModel):
    """Shared single-source-of-truth data contract for a SliceM case report.
    Stored at workspace/{case_id}/report.json.
    """

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., description="Unique case identifier")
    created_at: str = Field(..., description="ISO 8601 timestamp string when the case was initialized")
    status: CaseStatus = Field(..., description="Overall pipeline execution status")
    scan: ScanReport = Field(..., description="DICOM scan acquisition properties")
    geometry: GeometryReport = Field(..., description="Geometric integrity and spacing verification report")
    motion: MotionReport = Field(..., description="Motion detection and correction report")
    segmentation: SegmentationReport = Field(..., description="Anatomical segmentation execution report")
    structures: List[StructureReport] = Field(
        default_factory=list,
        description="Individual segmented anatomical structures and reconstructed mesh metrics",
    )
    stage_timings_sec: Dict[str, float] = Field(
        default_factory=dict,
        description="Execution time breakdown per pipeline stage in seconds",
    )


class HealthResponse(BaseModel):
    """Health check payload."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok")
    service: str = Field(default="slicem-backend")
    version: str = Field(default="0.1.0")
