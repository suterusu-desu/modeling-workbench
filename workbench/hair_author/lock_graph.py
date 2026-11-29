"""Geodesic bands and anisotropic surface watersheds on a registered hair mesh."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ..strand_binding import triangle_feet, unit
from ..strand_clearance import Probe


def average(keys, values, size):
    counts = np.maximum(1, np.bincount(keys, minlength=size))
    return np.column_stack(
        [np.bincount(keys, weights=c, minlength=size) / counts for c in values.T]
    )


def adjacency(i, j, weight, n):
    return csr_matrix((np.r_[weight, weight], (np.r_[i, j], np.r_[j, i])), shape=(n, n))


@dataclass
class SurfaceGraph:
    points: np.ndarray
    normal: np.ndarray
    vertex_nodes: np.ndarray
    edges: np.ndarray
    distance: np.ndarray
    outward: np.ndarray
    origin: np.ndarray
    bridges: int
    cell: float
    measure_vertices: np.ndarray
    seedable: np.ndarray


def exterior_nodes(points, vertices, faces, scalp, origin, cell):
    from ..skin_transfer import EmbreeScene, TriangleMesh, cast

    ray = unit(points - origin)
    # Look inward from a bounding sphere. A welded volume may include a second
    # shell, cap or cut plane entirely inside the signed LOD0 head.
    radius = np.linalg.norm(vertices - origin, axis=1).max() + cell * 5
    eye = origin + ray * radius
    scene = EmbreeScene()
    handle = TriangleMesh(
        scene, np.ascontiguousarray(vertices, "f4"), np.ascontiguousarray(faces, "i4")
    )
    hit, _, dist = cast(scene, eye, -ray)
    radial = np.linalg.norm(points - origin, axis=1)
    exposed = (hit >= 0) & (radial >= radius - dist - cell * 2)
    # Exclude the signed head interior from measurement while still attributing
    # every source face below to the exterior that covers it.
    scalp_tri = scalp.t
    use = scalp_tri[:, :, 2].min(1) > vertices[:, 2].min() - cell * 5
    skin = EmbreeScene()
    native = TriangleMesh(
        skin,
        np.ascontiguousarray(scalp.vertices, "f4"),
        np.ascontiguousarray(scalp.faces[use], "i4"),
    )
    head, _, head_depth = cast(skin, eye, -ray)
    exposed &= (head < 0) | (radial >= radius - head_depth - cell * 0.12)
    # A downward radial ray may see inside the open collar. An independent
    # closest-surface signed test rejects undersides or scanned cuts in the neck.
    rows = np.flatnonzero(exposed)
    if not len(rows):
        raise ValueError("No exterior hair surface overlaps the registered scalp")
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    owners = probe.query(scalp.vertices, scalp.faces, points[rows, None])[:, 0]
    feet, _ = triangle_feet(points[rows], scalp.t[owners])
    delta = points[rows] - feet
    exposed[rows] &= np.sum(delta * scalp.normals[owners], axis=1) >= -cell * 0.12
    # Keep upper and circumferential relief; a visible cut surface looking up
    # through the bust opening has no hair silhouette in any authoring view.
    below = points[:, 2] < origin[2]
    side = np.column_stack((ray[:, :2], np.zeros(len(ray))))
    side = unit(side)
    entry, _, d = cast(scene, points + side * radius, -side)
    exposed &= ~below | ((entry >= 0) & (d >= radius - cell * 2))
    del handle, native
    return exposed


def surface_graph(vertices, faces, part, cell=None, scalp=None):
    """Contract short mesh edges on a metric grid, retaining mapping to all source triangles."""
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, int)
    part = np.asarray(part, dtype=float)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Invalid registered hair triangle mesh")
    if (
        part.ndim != 2
        or part.shape[1] != 3
        or not len(part)
        or not np.isfinite(part).all()
    ):
        raise ValueError("A measured 3-D parting ridge is required")
    cell = cell or np.ptp(vertices, axis=0).max() / 102
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError("Hair surface has no measurable spatial extent")
    voxels = np.floor((vertices - vertices.min(0)) / cell).astype(np.int64)
    keys = np.ravel_multi_index(voxels.T, voxels.max(0) + 1)
    _, group = np.unique(keys, return_inverse=True)
    n = group.max() + 1
    xyz = average(group, vertices, n)
    mapped = group[faces]
    edge_keys = []
    for j in range(3):
        a, b = mapped[:, j], mapped[:, (j + 1) % 3]
        take = a != b
        edge_keys.append(
            np.minimum(a[take], b[take]) * n + np.maximum(a[take], b[take])
        )
    edges = np.column_stack(np.divmod(np.unique(np.concatenate(edge_keys)), n))
    origin = (
        np.quantile(vertices, 0.02, axis=0) + np.quantile(vertices, 0.98, axis=0)
    ) / 2
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    cross *= np.where(np.sum(cross * (a - origin), axis=1) >= 0, 1.0, -1.0)[:, None]
    normal = unit(sum(average(mapped[:, k], cross, n) for k in range(3)))
    missing = np.linalg.norm(normal, axis=1) < 0.5
    normal[missing] = unit(xyz[missing] - origin)
    measure = (
        np.ones(n, bool)
        if scalp is None
        else exterior_nodes(xyz, vertices, faces, scalp, origin, cell)
    )
    measure_vertices = measure[group]
    if not np.all(measure):
        outer = np.flatnonzero(measure)
        if not len(outer):
            raise ValueError(
                "Registered hair has no measurable surface outside the signed head"
            )
        i, j = edges.T
        graph = adjacency(i, j, np.linalg.norm(xyz[i] - xyz[j], axis=1), n)
        _, _, source = dijkstra(
            graph, indices=outer, min_only=True, return_predecessors=True
        )
        unreachable = source < 0
        if unreachable.any():
            source[unreachable] = outer[cKDTree(xyz[outer]).query(xyz[unreachable])[1]]
        ids = np.full(n, -1, int)
        ids[outer] = np.arange(len(outer))
        edges = ids[edges[measure[edges].all(1)]]
        group = ids[source[group]]
        xyz = xyz[outer]
        normal = normal[outer]
        n = len(outer)
    i, j = edges.T
    length = np.linalg.norm(xyz[j] - xyz[i], axis=1)
    graph = adjacency(i, j, length, n)
    components, labels = connected_components(graph)
    seedable = np.bincount(labels)[labels] >= min(48, max(4, n // 100))
    bridges = []
    if components > 1:
        main = np.argmax(np.bincount(labels))
        large = np.flatnonzero(labels == main)
        tree = cKDTree(xyz[large])
        for label in range(components):
            if label == main:
                continue
            island = np.flatnonzero(labels == label)
            dist, at = tree.query(xyz[island])
            pick = np.argmin(dist)
            bridges.append([island[pick], large[at[pick]]])
        edges = np.vstack((edges, bridges))
        i, j = edges.T
        length = np.linalg.norm(xyz[j] - xyz[i], axis=1)
        graph = adjacency(i, j, length, n)
    # Prefer the exposed side of a fused volume for the crown ridge starts.
    tree = cKDTree(xyz)
    candidates = tree.query(part, k=min(80, n))[1].reshape(len(part), -1)
    offset = xyz[candidates] - part[:, None]
    ray = unit(part - origin)
    lateral = offset - np.einsum("nki,ni->nk", offset, ray)[:, :, None] * ray[:, None]
    score = np.linalg.norm(lateral, axis=2) - 0.28 * np.einsum(
        "nki,ni->nk", offset, ray
    )
    seeds = np.unique(candidates[np.arange(len(part)), np.argmin(score, axis=1)])
    bands = dijkstra(graph, indices=seeds, min_only=True)
    direction = unit(xyz[j] - xyz[i])
    signed = (bands[j] - bands[i]) / np.maximum(length, 1.0e-12)
    grad = average(
        np.r_[i, j], np.vstack((direction, direction)) * np.tile(signed, 2)[:, None], n
    )
    grad -= normal * np.sum(grad * normal, axis=1, keepdims=True)
    return SurfaceGraph(
        xyz,
        normal,
        group,
        edges,
        bands,
        unit(grad),
        origin,
        len(bridges),
        cell,
        measure_vertices,
        seedable,
    )


def projected_bins(x, m, h, w, cell):
    col, row = np.rint(x @ m[:, :3].T + m[:, 3]).astype(int).T
    i, j = col.clip(0, w - 1), row.clip(0, h - 1)
    return (
        i,
        j,
        (j // cell) * ((w - 1) // cell + 1) + i // cell,
        (i == col) & (j == row),
    )


def photo_tensor(mesh, fields):
    """Accumulate hair tangent dyads lifted from visible fitted reference fields."""
    xyz, norm = mesh.points, mesh.normal
    tensor = np.zeros((len(xyz), 3, 3))
    support = np.zeros(len(xyz))
    for cam, angle, confidence, mask in fields:
        m = np.asarray(cam["projection"], float)
        view = unit(np.asarray(cam["toward_camera"], float))
        h, w = mask.shape
        bin_size = max(3, int(np.linalg.norm(m[0, :3]) * mesh.cell * 1.5))
        cols, rows, bins, ok = projected_bins(xyz, m, h, w, bin_size)
        z = xyz @ view
        zmax = np.full(bins.max() + 1, -np.inf)
        np.maximum.at(zmax, bins, z)
        local = np.maximum(0.0, norm @ view)
        weight = (
            ok
            * mask[rows, cols]
            * confidence[rows, cols]
            * local**2
            * (z > zmax[bins] - mesh.cell * 3)
        )
        theta = angle[rows, cols]
        # Image normal back-projects to a plane; its intersection with the local
        # tangent plane is the unique 3-D axial direction with that image angle.
        plane = -np.sin(theta)[:, None] * m[0, :3] + np.cos(theta)[:, None] * m[1, :3]
        tangent = unit(np.cross(plane, norm))
        tensor += tangent[:, :, None] * tangent[:, None, :] * weight[:, None, None]
        support += weight
    return tensor, support


def flow_metric(mesh, fields, guided):
    xyz, normal, edges = mesh.points, mesh.normal, mesh.edges
    i, j = edges.T
    n = len(xyz)
    delta = xyz[j] - xyz[i]
    length = np.linalg.norm(delta, axis=1)
    direction = unit(delta)
    tangent = mesh.outward.copy()
    # Signed dihedral is measured with the local surface normal orientation.
    bend = np.einsum("ij,ij->i", normal[j] - normal[i], direction)
    dip = np.clip(-bend, 0, 1)
    if guided:
        # Surface normal variations along an edge measure the curvature across
        # ridges. The tangent perpendicular to that edge follows the ridge.
        across = unit(np.cross(unit(normal[i] + normal[j]), direction))
        dyads = (
            across[:, :, None]
            * across[:, None, :]
            * np.clip(np.abs(bend), 0, 0.7)[:, None, None]
        )
        ridge = average(np.r_[i, j], np.tile(dyads.reshape(-1, 9), (2, 1)), n).reshape(
            -1, 3, 3
        )
        window = adjacency(i, j, np.exp(-((length / (mesh.cell * 2)) ** 2)), n)
        den = np.maximum(np.asarray(window.sum(1)).ravel(), 1.0e-9)
        for _ in range(3):
            ridge = (
                0.45 * ridge.reshape(-1, 9)
                + 0.55 * (window @ ridge.reshape(-1, 9)) / den[:, None]
            ).reshape(-1, 3, 3)
        photo, support = photo_tensor(mesh, fields)
        base = tangent[:, :, None] * tangent[:, None, :]
        matrix = (
            0.30 * base + 2.4 * ridge + 2.0 * photo / (0.22 + support[:, None, None])
        )
        tangent = np.linalg.eigh(matrix)[1][:, :, -1]
        tangent = unit(
            tangent - normal * np.sum(tangent * normal, axis=1, keepdims=True)
        )
    alignment = 0.5 * (
        np.abs(np.sum(direction * tangent[i], axis=1))
        + np.abs(np.sum(direction * tangent[j], axis=1))
    )
    perpendicular = np.sqrt(np.maximum(0, 1 - np.minimum(alignment, 1) ** 2))
    # Longitudinal flow is traversed cheaply; a valley is a watershed barrier.
    cost = length * (0.18 + 4.6 * perpendicular**2 + (3 * dip if guided else 0))
    return adjacency(i, j, np.maximum(cost, 1.0e-12), n), tangent


def ridge_seed(mesh, graph, tangent, start, nearest):
    """Trace a connected arc on native edges in both signs of the measured axial field."""
    initial = tangent[start]
    visited = {start}
    path = [start]
    span = np.ptp(mesh.points, axis=0).max()
    for sign in (-1, 1):
        node = start
        forward = sign * initial
        length = 0.0
        while length < 0.38 * span:
            ids = graph.indices[graph.indptr[node] : graph.indptr[node + 1]]
            delta = mesh.points[ids] - mesh.points[node]
            distance = np.linalg.norm(delta, axis=1)
            axis = tangent[node]
            axis = axis if np.dot(axis, forward) >= 0 else -axis
            aim = unit(0.65 * axis + 0.35 * forward)
            alignment = unit(delta) @ aim
            viable = (
                np.array([j not in visited for j in ids])
                & (distance < mesh.cell * 2.7)
                & (nearest[ids] > mesh.cell * 1.6)
            )
            score = np.where(viable, alignment, -1)
            if len(score) == 0 or score.max() < 0.48:
                break
            pick = int(np.argmax(score))
            node = int(ids[pick])
            path.append(node)
            visited.add(node)
            forward = unit(0.65 * forward + 0.35 * unit(delta[pick]))
            length += distance[pick]
    return path


def watershed(mesh, fields, count, guided, trace=False):
    """Intrinsic metric farthest seeds followed by a multi-source geodesic watershed."""
    graph, tangent = flow_metric(mesh, fields, guided)
    if np.count_nonzero(mesh.seedable) < count:
        raise ValueError(
            "Too few connected exterior samples for the requested macro lock count"
        )
    first = int(np.argmax(np.where(mesh.seedable, mesh.distance, -1)))
    nearest = np.full(len(mesh.points), np.inf)
    owners = np.full(len(mesh.points), -1, int)
    for lock in range(min(count, np.count_nonzero(mesh.seedable))):
        seed = (
            first if lock == 0 else int(np.argmax(np.where(mesh.seedable, nearest, -1)))
        )
        path = ridge_seed(mesh, graph, tangent, seed, nearest) if trace else [seed]
        distance = dijkstra(graph, indices=path, min_only=True)
        closer = distance < nearest
        owners[closer] = lock
        nearest = np.minimum(nearest, distance)
    return owners


def border_alignment(mesh, fields, owners):
    """Measure fitted-photo tangents along the actual boundaries between lock pairs."""
    a, b = mesh.edges.T
    crossed = owners[a] != owners[b]
    a, b = a[crossed], b[crossed]
    centres = 0.5 * (mesh.points[a] + mesh.points[b])
    keys = np.minimum(owners[a], owners[b]) * (owners.max() + 1) + np.maximum(
        owners[a], owners[b]
    )
    samples, axes = [], []
    # Regress the local seam on the *same* adjacent segments, which removes
    # tessellator sawtooth yet does not mix a T junction or a parallel groove.
    for key in np.unique(keys):
        p = centres[keys == key]
        if len(p) < 8:
            continue
        tree = cKDTree(p)
        _, neighbors = tree.query(p, k=min(18, len(p)))
        local = p[neighbors]
        u = local - local.mean(axis=1, keepdims=True)
        cov = u.transpose(0, 2, 1) @ u
        eigen, vec = np.linalg.eigh(cov)
        reliable = eigen[:, -1] > 3 * np.maximum(eigen[:, -2], 1.0e-13)
        samples.extend(p[reliable])
        axes.extend(vec[reliable, :, -1])
    if not samples:
        return None, 0
    p = np.array(samples)
    axis = np.array(axes)
    errors = []
    for cam, theta, confidence, mask in fields:
        m = np.asarray(cam["projection"])
        view = np.asarray(cam["toward_camera"])
        h, w = mask.shape
        sc = np.linalg.norm(m[0, :3])
        cell = max(2, int(sc * mesh.cell * 1.5))

        _, _, source, _ = projected_bins(mesh.points, m, h, w, cell)
        col, row, q, inside = projected_bins(p, m, h, w, cell)
        depth = np.full(((h - 1) // cell + 1) * ((w - 1) // cell + 1), -np.inf)
        np.maximum.at(depth, source, mesh.points @ view)
        valid = (
            inside
            & mask[row, col]
            & (confidence[row, col] > 0.2)
            & (p @ view >= depth[q] - mesh.cell * 2)
        )
        tangent = axis @ m[:, :3].T
        valid &= np.linalg.norm(tangent, axis=1) > 0.3 * sc
        angle = np.arctan2(tangent[:, 1], tangent[:, 0])
        error = np.rad2deg(
            np.arccos(np.abs(np.cos(angle - theta[row, col])).clip(0, 1))
        )
        errors.extend(error[valid])
    return (float(np.median(errors)) if errors else None), len(errors)
