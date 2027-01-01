"""Read-only validation of indexed triangle meshes in physical coordinates."""

from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from app.models.schemas import MeshComponentReport, MeshValidationReport

# Area relative to squared longest edge, after removing position and scale.
ZERO_AREA_REL_TOL = 32 * np.finfo(np.float64).eps
NEAR_DEGENERATE_REL_TOL = 1e-8
# Distance relative to the input mesh's largest bounding-box extent.
COINCIDENT_REL_TOL = 1e-9
MAX_SHELLS_FOR_BOX_TEST = 128


def _groups(count: int, first: np.ndarray, second: np.ndarray) -> tuple[int, np.ndarray]:
    graph = csr_matrix((np.ones(len(first), dtype=np.uint8), (first, second)), shape=(count, count))
    return connected_components(graph, directed=False)


def _edge_groups(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts = faces.ravel()
    ends = faces[:, [1, 2, 0]].ravel()
    lo, hi = np.minimum(starts, ends), np.maximum(starts, ends)
    order = np.lexsort((hi, lo))
    boundaries = np.r_[True, (lo[order[1:]] != lo[order[:-1]]) | (hi[order[1:]] != hi[order[:-1]])]
    first = np.flatnonzero(boundaries)
    counts = np.diff(np.r_[first, len(order)])
    return order, first, counts, np.column_stack((lo[order[first]], hi[order[first]])), starts < ends


def _vertex_links(
    faces: np.ndarray,
    forward: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    edges: np.ndarray,
    counts: np.ndarray,
    duplicated: np.ndarray,
    vertex_count: int,
) -> np.ndarray:
    """Walk links via incident triangle corners joined across their radial edges."""
    # For each shared edge, pair the corners representing each of its two
    # endpoints. Each resulting connected corner group is one link component.
    left_next = 3 * (left // 3) + (left + 1) % 3
    right_next = 3 * (right // 3) + (right + 1) % 3
    aligned = forward[left] == forward[right]
    _, groups = _groups(
        faces.size, np.r_[left, left_next],
        np.r_[np.where(aligned, right, right_next), np.where(aligned, right_next, right)],
    )
    _, first_corner = np.unique(groups, return_index=True)
    neighborhoods = np.bincount(faces.ravel()[first_corner], minlength=vertex_count)
    boundary_degree = np.bincount(edges[counts == 1].ravel(), minlength=vertex_count)
    invalid = (neighborhoods > 1) | ((boundary_degree != 0) & (boundary_degree != 2))
    invalid[edges[counts > 2].ravel()] = True
    # Duplicate opposite edges would make the link a multigraph.
    invalid[faces[duplicated].ravel()] = True
    return invalid


def _shell_relationship(points: np.ndarray, shell_vertices: np.ndarray, shell_count: int) -> str:
    if shell_count == 1:
        return "single"
    if shell_count > MAX_SHELLS_FOR_BOX_TEST:
        return "undetermined"
    lower = np.full((shell_count, 3), np.inf)
    upper = np.full((shell_count, 3), -np.inf)
    shell, vertex = shell_vertices.T
    np.minimum.at(lower, shell, points[vertex])
    np.maximum.at(upper, shell, points[vertex])
    i, j = np.triu_indices(shell_count, k=1)
    separated = (upper[i] + COINCIDENT_REL_TOL < lower[j]) | (upper[j] + COINCIDENT_REL_TOL < lower[i])
    return "separated_bounds" if np.all(np.any(separated, axis=1)) else "undetermined"


def _measure_components(
    points: np.ndarray,
    scale: float,
    faces: np.ndarray,
    face_group: np.ndarray,
    shell_vertices: np.ndarray,
    face_counts: np.ndarray,
    edge_counts: np.ndarray,
    eligible: np.ndarray,
) -> list[MeshComponentReport]:
    component_count = len(face_counts)
    vertex_counts = np.bincount(shell_vertices[:, 0], minlength=component_count)
    vertex_anchor = np.full(component_count, len(points), dtype=np.intp)
    np.minimum.at(vertex_anchor, shell_vertices[:, 0], shell_vertices[:, 1])
    triangles = points[faces] - points[vertex_anchor[face_group], None, :]
    triple_products = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]))
    volumes = np.bincount(face_group, weights=triple_products, minlength=component_count) / 6
    extents = np.zeros(component_count)
    np.maximum.at(extents, face_group, np.max(np.abs(triangles), axis=(1, 2)))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        signed_mm3 = volumes * scale * scale * scale

    components = []
    for i in range(component_count):
        chi = int(vertex_counts[i] - edge_counts[i] + face_counts[i])
        oriented_closed = bool(eligible[i])
        genus = (2 - chi) // 2 if oriented_closed and chi <= 2 and chi % 2 == 0 else None
        signed = float(signed_mm3[i]) if oriented_closed and np.isfinite(signed_mm3[i]) else None
        orientation = "undetermined"
        if signed and abs(volumes[i]) > ZERO_AREA_REL_TOL * extents[i] ** 3:
            orientation = "outward" if signed > 0 else "inward"
        components.append(MeshComponentReport(
            vertex_count=int(vertex_counts[i]), edge_count=int(edge_counts[i]), face_count=int(face_counts[i]),
            euler_characteristic=chi, genus=genus, signed_volume_mm3=signed, orientation=orientation,
        ))
    return components


def validate_mesh(
    vertices: np.ndarray, faces: np.ndarray, *, timings: dict[str, float] | None = None,
) -> MeshValidationReport:
    """Check indexed triangles as supplied, without welding, repair or reorientation."""
    began = perf_counter()
    try:
        points, triangles = np.asarray(vertices), np.asarray(faces)
    except (TypeError, ValueError):
        return MeshValidationReport(validation_status="failed", geometry_valid=False, warnings=["Invalid mesh arrays."])
    nv = len(points) if points.ndim else 0
    nf = len(triangles) if triangles.ndim else 0
    base = dict(vertex_count=nv, face_count=nf)
    if not (
        nv and nf and points.shape == (nv, 3) and triangles.shape == (nf, 3)
        and points.dtype.kind in "iuf" and triangles.dtype.kind in "iu"
    ):
        return MeshValidationReport(
            **base, validation_status="failed", geometry_valid=False,
            warnings=["Expected nonempty XYZ vertices and indexed triangle faces."],
        )

    invalid_indices = int(np.count_nonzero(np.any((triangles < 0) | (triangles >= nv), axis=1)))
    base["invalid_index_face_count"] = invalid_indices
    if invalid_indices or not np.isfinite(points).all():
        warnings = []
        if invalid_indices:
            warnings.append("Face indices are outside the vertex array.")
        if not np.isfinite(points).all():
            warnings.append("Vertex coordinates contain non-finite values.")
        return MeshValidationReport(**base, validation_status="failed", geometry_valid=False, warnings=warnings)

    triangles = triangles.astype(np.intp, copy=False)
    sorted_faces = np.sort(triangles, axis=1)
    repeats = int(np.count_nonzero(np.any(np.diff(sorted_faces, axis=1) == 0, axis=1)))
    base["repeated_index_face_count"] = repeats
    if repeats:
        # A face with a loop edge does not define a triangle link.
        return MeshValidationReport(
            **base, validation_status="failed", geometry_valid=False, warnings=["Triangle faces repeat a vertex index."],
        )

    points = points.astype(np.float64, copy=False)
    referenced = np.unique(triangles)
    surface_points = points[referenced]
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.max(np.ptp(surface_points, axis=0)))
    if not np.isfinite(scale):
        return MeshValidationReport(
            **base, validation_status="failed", geometry_valid=False, warnings=["Vertex extent is not numerically finite."],
        )
    unit = np.zeros_like(points)
    if scale > 0:
        unit[referenced] = (surface_points - surface_points[0]) / scale
    a = unit[triangles[:, 1]] - unit[triangles[:, 0]]
    b = unit[triangles[:, 2]] - unit[triangles[:, 0]]
    longest_sq = np.maximum.reduce([np.einsum("ij,ij->i", e, e) for e in (a, b, b - a)])
    twice_area = np.linalg.norm(np.cross(a, b), axis=1)
    zero = twice_area <= ZERO_AREA_REL_TOL * longest_sq
    near = ~zero & (twice_area <= NEAR_DEGENERATE_REL_TOL * longest_sq)
    _, first_face, duplicates, multiplicity = np.unique(
        sorted_faces, axis=0, return_index=True, return_inverse=True, return_counts=True,
    )
    duplicate_members = multiplicity[duplicates] > 1
    parity = (triangles[:, 0] > triangles[:, 1]) ^ (triangles[:, 0] > triangles[:, 2]) ^ (
        triangles[:, 1] > triangles[:, 2]
    )
    reversed_duplicates = np.count_nonzero(parity != parity[first_face[duplicates]])
    unit_surface = unit[referenced]
    distances, _ = cKDTree(unit_surface).query(unit_surface, k=2, distance_upper_bound=COINCIDENT_REL_TOL)
    coincident = int(np.count_nonzero(distances[:, 1] < COINCIDENT_REL_TOL))
    geometry_valid = not (np.any(zero) or np.any(duplicate_members))

    edge_started = perf_counter()
    order, first, counts, edges, forward = _edge_groups(triangles)
    ordinary = first[counts == 2]
    left, right = order[ordinary], order[ordinary + 1]
    conflicts = forward[left] == forward[right]
    boundary_count = int(np.count_nonzero(counts == 1))
    non_manifold_edges = int(np.count_nonzero(counts > 2))
    link_started = perf_counter()
    bad_links = _vertex_links(triangles, forward, left, right, edges, counts, duplicate_members, nv)
    non_manifold_vertices = int(np.count_nonzero(bad_links))
    component_started = perf_counter()

    # Connect each face to one representative across each indexed edge,
    # including edges with >2 incident faces. This avoids all-pairs adjacency.
    edge_to_face = order[first] // 3
    _, face_group = _groups(nf, order // 3, np.repeat(edge_to_face, counts))
    face_counts = np.bincount(face_group)
    ns = len(face_counts)
    edge_group = face_group[edge_to_face]
    edge_counts = np.bincount(edge_group, minlength=ns)
    shell_vertices = np.unique(np.column_stack((np.repeat(face_group, 3), triangles.ravel())), axis=0)
    _, vertex_groups = _groups(nv, edges[:, 0], edges[:, 1])
    vertex_component_count = len(np.unique(vertex_groups[referenced]))
    eligible = np.ones(ns, dtype=bool)
    eligible[edge_group[counts != 2]] = False
    eligible[face_group[left[conflicts] // 3]] = False
    eligible[shell_vertices[bad_links[shell_vertices[:, 1]], 0]] = False
    eligible[face_group[zero | duplicate_members]] = False
    components = _measure_components(unit, scale, triangles, face_group, shell_vertices, face_counts, edge_counts, eligible)
    shell_relationship = _shell_relationship(unit, shell_vertices, ns)
    finished = perf_counter()

    closed = boundary_count == 0 and non_manifold_edges == 0
    closed_manifold = closed and non_manifold_vertices == 0
    topology_passed = geometry_valid and closed_manifold
    winding_conflicts = int(np.count_nonzero(conflicts))
    signed = None
    if closed_manifold and all(c.signed_volume_mm3 is not None for c in components):
        total = sum(c.signed_volume_mm3 for c in components)
        if np.isfinite(total):
            signed = total

    volume_eligible = (
        topology_passed and signed is not None and all(c.orientation == "outward" for c in components)
        and shell_relationship != "undetermined" and not coincident and not np.any(near)
    )
    warnings = []
    for condition, message in (
        (np.any(zero), "Zero-area triangles are present."),
        (np.any(near), "Near-degenerate triangles make volume eligibility uncertain."),
        (np.any(duplicate_members), "Duplicate indexed triangles are present."),
        (len(referenced) != nv, "Unreferenced vertices are excluded from topology counts."),
        (coincident, "Distinct vertex IDs share nearby coordinates; geometric contact or a crack is possible."),
        (boundary_count, "Boundary edges leave the indexed surface open."),
        (non_manifold_edges, "Some edges have more than two incident faces."),
        (non_manifold_vertices, "Some vertex links are neither one cycle nor one boundary path."),
        (winding_conflicts, "Adjacent triangles traverse some shared edges in the same direction."),
        (any(c.orientation == "inward" for c in components), "One or more closed shells have inward signed orientation."),
        (shell_relationship == "undetermined", "Shell nesting, cavity interpretation and separation were not established."),
    ):
        if condition:
            warnings.append(message)
    if timings is not None:
        timings.update(
            basic_geometry=edge_started - began, edge_incidence=link_started - edge_started,
            vertex_links=component_started - link_started, components=finished - component_started,
            total=perf_counter() - began,
        )
    return MeshValidationReport(
        **base, validation_status="passed" if topology_passed else "failed", geometry_valid=geometry_valid,
        unique_edge_count=len(edges), boundary_edge_count=boundary_count, non_manifold_edge_count=non_manifold_edges,
        non_manifold_vertex_count=non_manifold_vertices, zero_area_face_count=int(np.count_nonzero(zero)),
        near_degenerate_face_count=int(np.count_nonzero(near)), duplicate_face_count=nf - len(first_face),
        reversed_duplicate_face_count=int(reversed_duplicates), unreferenced_vertex_count=nv - len(referenced),
        coincident_vertex_count=coincident, edge_manifold=non_manifold_edges == 0,
        vertex_manifold=non_manifold_vertices == 0, closed_surface=closed, closed_two_manifold=closed_manifold,
        winding_consistent=False if winding_conflicts else None if non_manifold_edges else True,
        winding_conflict_edge_count=winding_conflicts, face_component_count=ns,
        vertex_component_count=vertex_component_count, euler_characteristic=len(referenced) - len(edges) + nf,
        components=components, signed_volume_mm3=signed, shell_relationship=shell_relationship,
        volume_measurement_status="provisional" if volume_eligible else "unavailable", warnings=warnings,
    )
