"""Author rooted fibres in an aligned sculpted volume. Coordinates are Z-up metres."""

import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .. import strand_binding, strand_clearance
from ..mesh_untangle import MeshData, weld_vertex_positions
from ..skin_transfer import cast
from ..strand_binding import GROUPS, unit
from .edits import resample
from .projection import Mesh
from .synthesis import allocation, guide_bindings, sample_faces


class Solid(Mesh):
    """Oriented closed triangle boundary and a CPU ray scene."""

    def __init__(self, mesh):
        self.v = np.asarray(mesh.vertices, dtype=float)
        self.t = np.asarray(mesh.faces, dtype=int)
        super().__init__(self.v, self.t)
        tri = self.v[self.t]
        self.area_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.normal = unit(self.area_normal)

    def ray(self, points, direction):
        return cast(self.scene, points, np.broadcast_to(direction, points.shape))

    def contains(self, points):
        direction = unit(np.array([0.173, 0.291, 1.0]))
        face, _, _ = self.ray(points, direction)
        return (face >= 0) & ((self.normal[face] @ direction) > 0)


def grid_for(vertices, resolution):
    if not 16 <= resolution <= 160:
        raise ValueError("Grid resolution must be in [16, 160]")
    pitch = np.ptp(vertices, axis=0).max() / (resolution - 5)
    origin = vertices.min(0) - 2 * pitch
    shape = np.ceil(np.ptp(vertices, axis=0) / pitch).astype(int) + 5
    return origin, pitch, tuple(shape)


def voxelize(solid, origin, pitch, shape):
    inside = np.empty(np.prod(shape), dtype=bool)
    for start in range(0, len(inside), 65536):
        ids = np.arange(start, min(start + 65536, len(inside)))
        points = origin + pitch * np.array(np.unravel_index(ids, shape)).T
        inside[ids] = solid.contains(points)
    return inside.reshape(shape)


def sample_grid(field, points, origin, pitch):
    coords = ((points - origin) / pitch).T
    if field.ndim == 3:
        return ndimage.map_coordinates(field, coords, order=1, mode="nearest")
    return np.column_stack(
        [
            ndimage.map_coordinates(axis, coords, order=1, mode="nearest")
            for axis in field.transpose(3, 0, 1, 2)
        ]
    )


def crown_centres(vertices, axis, eligible, pitch):
    """Find full turns of the axial curvature field with coherent spiral handedness.

    Sample a physical ring on the upper shell. Doubling tangent angles removes
    the arbitrary sign of each eigenvector. A spiral turns twice in this lifted
    field and maintains a consistent pitch relative to the radial direction.
    """
    ids = np.flatnonzero(eligible)
    if len(ids) < 12:
        return np.empty(0, dtype=int)
    xy = vertices[ids, :2]
    _, representatives = np.unique(np.floor(xy / pitch), axis=0, return_index=True)
    theta = np.arange(16) * (2 * np.pi / 16)
    ring = np.column_stack((np.cos(theta), np.sin(theta))) * (4 * pitch)
    tree = cKDTree(xy)
    centres = []
    for batch in np.array_split(
        representatives, max(1, int(np.ceil(len(representatives) / 1024)))
    ):
        dist, hits = tree.query(xy[batch, None] + ring)
        tangent = axis[ids[hits], :2]
        angle = np.arctan2(tangent[..., 1], tangent[..., 0])
        step = 2 * (np.roll(angle, -1, axis=1) - angle)
        winding = np.arctan2(np.sin(step), np.cos(step)).sum(1) / (2 * np.pi)
        handedness = np.sin(2 * (angle - theta)).mean(1)
        valid = (dist.max(1) < 1.6 * pitch) & (winding > 1.5) & (abs(handedness) > 0.55)
        centres.extend(ids[batch[valid]])
    return np.asarray(centres, dtype=int)


def fused_tangents(vertices, normal, ridge, observations, anterior, shell):
    """Lift unoriented image lines into the sculpt tangent plane at visible vertices."""
    from .projection import project

    up = np.array([0.0, 0.0, 1.0])
    back = -unit(np.asarray(anterior, float))
    # Frontal growth climbs away from the hairline, crown growth combs back,
    # and posterior growth falls to the nape.
    facing = normal @ -back
    comb = back + (1.5 * facing - 0.3)[:, None] * up
    comb = unit(comb - normal * (comb * normal).sum(1)[:, None])
    ridge = np.where((ridge * comb).sum(1)[:, None] < 0, -ridge, ridge)
    anchor = unit(1.5 * comb + 0.5 * ridge)
    tensor = np.zeros((len(vertices), 3, 3))
    for view in observations.values():
        cam = view["camera"]
        h, w = view["alpha"].shape
        uv = np.rint(project(cam, vertices)).astype(int)
        x, y = np.clip(uv.T, 0, np.array([[w - 1], [h - 1]]))
        visible = np.all(uv == np.column_stack((x, y)), axis=1)
        toward = np.asarray(cam["toward_camera"])
        _, depth = shell.raster(cam, (0, 0, w, h))
        matrix = np.array(cam["projection"])[:, :3]
        visible &= vertices @ toward >= depth[y, x] - 2 / np.linalg.norm(matrix[0])
        weight = visible * view["alpha"][y, x] * view["confidence"][y, x]
        weight *= np.maximum(0, normal @ toward)
        axis = view["axial"][y, x]
        angle = 0.5 * np.arctan2(axis[:, 1], axis[:, 0])
        plane = -np.sin(angle)[:, None] * matrix[0] + np.cos(angle)[:, None] * matrix[1]
        direction = unit(np.cross(normal, plane))
        tensor += weight[:, None, None] * direction[:, :, None] * direction[:, None, :]
    tensor += 0.14 * anchor[:, :, None] * anchor[:, None, :]
    line = np.linalg.eigh(tensor)[1][:, :, -1]
    return unit(
        line * np.where((line * anchor).sum(1) < 0, -1, 1)[:, None] + 0.15 * anchor
    )


def surface_flow(shell, scalp_centres, pitch, head, observations=None, anterior=None):
    """Fit the normal derivative in each vertex tangent plane, then orient the line field."""
    v, t = shell.v, shell.t
    normal = np.zeros_like(v)
    for column in t.T:
        np.add.at(normal, column, shell.area_normal)
    normal = unit(normal)
    axes = np.eye(3)[np.argmin(abs(normal), axis=1)]
    tangent_x = unit(np.cross(axes, normal))
    basis = np.stack((tangent_x, np.cross(normal, tangent_x)), axis=1)
    edges = np.unique(np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    i, j = np.vstack((edges, edges[:, ::-1])).T
    dx = v[j] - v[i]
    length = np.linalg.norm(dx, axis=1)
    local = np.einsum("nij,nj->ni", basis[i], dx) / length[:, None]
    dn = np.einsum("nij,nj->ni", basis[i], normal[j] - normal[i]) / length[:, None]
    metric = np.tile(np.eye(2) * 1e-8, (len(v), 1, 1))
    deriv = np.zeros_like(metric)
    np.add.at(metric, i, local[:, :, None] * local[:, None, :])
    np.add.at(deriv, i, local[:, :, None] * dn[:, None, :])
    shape = np.linalg.solve(metric, deriv)
    curvature, vectors = np.linalg.eigh((shape + shape.transpose(0, 2, 1)) * 0.5)
    axis = np.einsum("ni,nij->nj", vectors[:, :, 0], basis)
    # Concavity across the valley, relative to both longitudinal curvature and mesh scale.
    valley = -curvature[:, 0]
    eligible = (normal[:, 2] > 0.25) & ~head.contains(v)
    strong = eligible & (
        valley > np.maximum(1 / np.ptp(v, axis=0).max(), abs(curvature[:, 1]) * 1.5)
    )
    peak = valley.copy()
    across = abs((unit(dx) * axis[i]).sum(1)) > 0.6
    np.maximum.at(peak, i[across], valley[j[across]])
    crease = strong & (valley >= 0.92 * peak)
    whorls = crown_centres(v, axis, eligible & (normal[:, 2] > 0.65), pitch)
    # A transverse groove lower on a side lock is a direction cue, not another
    # follicle part. Select sources along the upper envelope of the crease network.
    crown_band = np.max(v[crease, 2]) - 3 * pitch if crease.any() else np.inf
    seeds = np.union1d(np.flatnonzero(crease & (v[:, 2] >= crown_band)), whorls)
    if not len(seeds):
        # The high point above the active scalp is the source on unparted shells.
        score = v[:, 2] - cKDTree(scalp_centres).query(v)[0]
        seeds = np.flatnonzero(score >= score.max() - pitch)
    graph = sparse.csr_matrix((length, (i, j)), shape=(len(v), len(v)))
    distance = dijkstra(graph, indices=seeds, min_only=True)
    if not np.isfinite(distance).all():
        raise ValueError("Supply disconnected hair shells as separate layers")
    rhs = np.zeros((len(v), 2))
    np.add.at(rhs, i, local * ((distance[j] - distance[i]) / length)[:, None])
    grad = np.einsum(
        "ni,nij->nj", np.linalg.solve(metric, rhs[..., None])[..., 0], basis
    )
    gravity = np.array([0, 0, -1.0])
    target = grad + 0.45 * (gravity - normal * (normal @ gravity)[:, None])
    # The larger absolute principal curvature runs across a raised ridge or
    # recessed groove. Follow the other principal direction along the lock.
    longitudinal = np.argmin(np.abs(curvature), axis=1)
    along = np.einsum("ni,nij->nj", vectors[np.arange(len(v)), :, longitudinal], basis)
    aligned = along * (target * along).sum(1)[:, None]
    anisotropy = np.diff(curvature, axis=1) / (abs(curvature).sum(1)[:, None] + 1e-8)
    tangent = unit(target + 2 * anisotropy * aligned)
    if observations is not None:
        tangent = fused_tangents(v, normal, tangent, observations, anterior, shell)
    return tangent, whorls, crease


class FlowVolume:
    def __init__(
        self,
        shell,
        head,
        scalp_centres,
        resolution,
        *,
        observations=None,
        anterior=None,
        ridge_shell=None,
    ):
        self.shell = shell
        self.origin, self.pitch, shape = grid_for(shell.v, resolution)
        inside = voxelize(shell, self.origin, self.pitch, shape)
        skull = voxelize(head, self.origin, self.pitch, shape)
        domain = inside & ~skull
        if not domain.any():
            raise ValueError("Empty shell minus head at this resolution")
        self.depth = ndimage.distance_transform_edt(inside) * self.pitch
        signed = self.depth - self.pitch * ndimage.distance_transform_edt(~inside)
        self.wall_distance = ndimage.gaussian_filter(signed, 0.8)
        self.inward = unit(np.stack(np.gradient(self.wall_distance), axis=-1))
        skin_dist = ndimage.distance_transform_edt(
            ~skull
        ) - ndimage.distance_transform_edt(skull)
        skin_n = unit(np.stack(np.gradient(skin_dist), axis=-1))
        outer = domain & ~ndimage.binary_erosion(inside)
        inner = domain & ndimage.binary_dilation(skull)
        outer_sculpt = shell if ridge_shell is None else ridge_shell
        self.combed = observations is not None
        tangent, whorls, crease = surface_flow(
            outer_sculpt, scalp_centres, self.pitch, head, observations, anterior
        )
        self.part_vertices = outer_sculpt.v[crease]
        boundary = self.origin + np.argwhere(outer) * self.pitch
        if not len(boundary):
            raise ValueError("Hair volume lacks an exposed outer boundary")
        # A nearest triangle query on the actual sculpt preserves grooves between vertices.
        probe = clearance_probe()
        face = probe.query(outer_sculpt.v, outer_sculpt.t, boundary[:, None])[:, 0]
        _, bary = strand_binding.triangle_feet(
            boundary, outer_sculpt.v[outer_sculpt.t[face]]
        )
        values = unit(np.einsum("ij,ijk->ik", bary, tangent[outer_sculpt.t[face]]))
        ids = np.full(shape, -1, dtype=np.int32)
        ids[domain] = np.arange(domain.sum())
        cell = np.argwhere(domain)
        neighbours = cell[:, None] + np.vstack(
            (np.eye(3, dtype=int), -np.eye(3, dtype=int))
        )
        edges = ids[tuple(neighbours.transpose(2, 0, 1))]
        row, side = np.where(edges >= 0)
        degree = np.maximum(1, (edges >= 0).sum(1))
        average = sparse.csr_matrix(
            (1 / degree[row], (row, edges[row, side])), shape=(len(cell), len(cell))
        )
        fixed, wall = outer[domain], inner[domain]
        if inner.any():
            skin_points = self.origin + np.argwhere(inner) * self.pitch
            wall_face = probe.query(head.v, head.t, skin_points[:, None])[:, 0]
            skin_n[inner] = head.normal[wall_face]
        normals = skin_n[inner]
        field = np.zeros((len(cell), 3))
        field[fixed] = values
        # Red-black SOR on the six-neighbour stencil. Missing neighbours impose zero flux.
        # At the skull project each update onto the admissible outward half-space.
        parity = cell.sum(1) % 2
        ops = []
        for colour in (0, 1):
            rows = np.flatnonzero(~fixed & (parity == colour))
            ops.append((rows, average[rows], wall[rows], skin_n[tuple(cell[rows].T)]))
        field[wall] -= normals * np.minimum(0, (normals * field[wall]).sum(1))[:, None]
        for iteration in range(1, 1801):
            residual = 0.0
            for rows, operator, touching, n in ops:
                update = field[rows] + 1.65 * (operator @ field - field[rows])
                dot = (update[touching] * n[touching]).sum(1)
                update[touching] -= n[touching] * np.minimum(0, dot)[:, None]
                residual = max(residual, abs(update - field[rows]).max(initial=0))
                field[rows] = update
            if residual < 2e-5:
                break
        else:
            raise ValueError("Harmonic field failed to converge")
        self.stats = {
            "voxels": int(domain.sum()),
            "iterations": iteration,
            "residual": float(residual),
            "part_vertices": int(crease.sum()),
            "crown_samples": len(whorls),
            "min_wall_normal_flow": float(
                (field[wall] * normals).sum(1).min(initial=0)
            ),
        }
        nearest = ndimage.distance_transform_edt(
            ~domain, return_distances=False, return_indices=True
        )
        self.field = field[ids[tuple(nearest)]]
        self.skin_normal = skin_n
        self.skin_distance = skin_dist * self.pitch

    def sample(self, field, points):
        return sample_grid(field, points, self.origin, self.pitch)


def collision_mesh(rest):
    faces = rest["triangles"]
    if "cap_triangles" in rest:
        faces = np.concatenate((faces, rest["cap_triangles"]))
    return MeshData("Head", rest["xyz"], faces)


def audited_solid(mesh):
    from ..hero_qa import audit_hero_parts

    thresholds = {
        "max_open_boundary_edges": 0,
        "allow_hair_card_self_intersections": False,
    }
    report = audit_hero_parts([mesh], strict_qa=True, thresholds=thresholds)
    if (
        report["summary"]["non_orientable_components"]
        or report["summary"]["inconsistent_manifold_edges"]
    ):
        raise ValueError("Solid requires consistent outward winding")
    return Solid(mesh)


def closed_isosurface(occupied, origin, pitch):
    """Extract the outward isosurface of the principal connected occupied region."""
    from skimage.measure import marching_cubes

    # A sub-voxel Gaussian regularizes the isosurface at touching cells. Keep
    # disconnected scan debris out of the registered principal layer.
    smooth = ndimage.gaussian_filter(occupied.astype("f4"), 0.8)
    labels, count = ndimage.label(smooth > 0.5)
    if not count:
        raise ValueError("No occupied volume at this voxel pitch")
    sizes = np.bincount(labels.ravel())[1:]
    largest = np.argmax(sizes) + 1
    smooth[(labels != largest) & (labels != 0)] = 0
    occupied = labels == largest
    cavities = ndimage.binary_fill_holes(occupied) & ~occupied
    smooth[cavities] = 1
    # Keep isovertex feet clear of lattice corners. At metric scale tiny
    # corner slivers otherwise collapse under the interchange weld tolerance.
    smooth = np.where(smooth > 0.5, np.maximum(smooth, 0.52), np.minimum(smooth, 0.48))
    v, t, _, _ = marching_cubes(
        smooth, 0.5, spacing=(pitch,) * 3, allow_degenerate=False
    )
    v = (v + origin).astype("f4")
    a, b, c = v[t].transpose(1, 0, 2)
    if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
        t = t[:, ::-1].copy()
    return (
        v,
        t,
        {
            "pitch_m": pitch,
            "grid": list(map(int, occupied.shape)),
            "components": int(count),
            "retained_voxels": int(sizes.max()),
            "omitted_voxels": int(sizes.sum() - sizes.max()),
        },
    )


def shell_coverage(shell, rest, observations):
    """Measure exact visible, concept-supported scalp and collect uncovered native faces."""
    head = Mesh(rest["xyz"], rest["triangles"])
    missing = np.zeros(len(head.tri), bool)
    report = {}
    for name, view in observations.items():
        camera, target = view["camera"], view["alpha"]
        box = (0, 0, target.shape[1], target.shape[0])
        faces, depth = head.raster(camera, box)
        material, outer = shell.raster(camera, box)
        supported = (faces >= 0) & rest["scalp_mask"][faces] & (target > 0.5)
        uncovered = supported & ((material < 0) | (outer < depth))
        count = int(supported.sum())
        if not count:
            raise ValueError(f"No visible concept-supported scalp in {name}")
        missing[faces[uncovered]] = True
        report[name] = {
            "supported_pixels": count,
            "uncovered_pixels": int(uncovered.sum()),
            "exposed_percent": 100 * float(uncovered.sum()) / count,
        }
    return report, missing


def complete_scalp_margin(mesh, rest, observations, pitch, threshold=2.0):
    """Union a thin scalp-following layer with the shell where calibrated views expose follicles."""
    if not np.isfinite(pitch) or pitch <= 0 or not 0 <= threshold <= 100:
        raise ValueError("Expected positive metric pitch and percentage in [0,100]")
    shell = audited_solid(welded(mesh))
    before, missing = shell_coverage(shell, rest, observations)
    if max(v["exposed_percent"] for v in before.values()) <= threshold:
        return mesh, {"before": before, "after": before, "completed_faces": 0}
    triangles = rest["xyz"][rest["triangles"][missing]]
    vertices = np.vstack((shell.v, triangles.reshape(-1, 3)))
    # Allow a four-voxel tracing corridor outside skin, including oblique silhouettes.
    margin = 4 * pitch
    origin = vertices.min(0) - margin - 3 * pitch
    shape = tuple(np.ceil((vertices.max(0) + margin - origin) / pitch).astype(int) + 4)
    if np.prod(shape) > 32_000_000:
        raise ValueError("Margin completion exceeds CPU grid budget")
    volume = voxelize(shell, origin, pitch, shape)
    near = np.zeros(shape, bool)
    for tri in triangles:
        a, b, c = tri
        divisions = max(
            1,
            int(
                np.ceil(
                    np.linalg.norm(tri - np.roll(tri, 1, axis=0), axis=1).max() / pitch
                )
            )
            * 2,
        )
        i, j = np.tril_indices(divisions + 1)
        points = (
            a
            + (i - j)[:, None] * (b - a) / divisions
            + j[:, None] * (c - a) / divisions
        )
        near[tuple(np.rint((points - origin) / pitch).astype(int).T)] = True
    volume |= ndimage.distance_transform_edt(~near) <= margin / pitch
    xyz, faces, grid = closed_isosurface(volume, origin, pitch)
    completed = MeshData("Completed shell", xyz, faces)
    after, _ = shell_coverage(audited_solid(completed), rest, observations)
    if max(v["exposed_percent"] for v in after.values()) > threshold:
        raise ValueError(
            f"Completed shell still misses concept-supported scalp: {after}"
        )
    return completed, {
        "before": before,
        "after": after,
        "completed_faces": int(missing.sum()),
        "grid": grid,
    }


def prepare_head_exterior(rest, pitch):
    """Build a neutral solver domain while preserving native face IDs for clearance."""
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Exterior pitch must be positive")
    mesh = collision_mesh(rest)
    origin = mesh.vertices.min(0) - 3 * pitch
    shape = np.ceil(np.ptp(mesh.vertices, axis=0) / pitch).astype(int) + 7
    if np.prod(shape) > 32_000_000:
        raise ValueError("Exterior pitch exceeds the CPU grid budget")
    mask = voxelize(Solid(mesh), origin, pitch, tuple(shape))
    # A native open neck can see an outward first hit from below the body.
    # End the volume at the lowest measured section and keep a background collar.
    for axis in range(3):
        np.swapaxes(mask, 0, axis)[:3] = False
        np.swapaxes(mask, 0, axis)[-3:] = False
    return closed_isosurface(mask, origin, pitch)


def domain_head(rest):
    """Use an audited solver surface; all physical checks keep native triangle order."""
    keys = {"exterior_xyz", "exterior_triangles"}
    if keys.intersection(rest):
        if not keys.issubset(rest):
            raise ValueError("Supply both exterior vertices and faces")
        return audited_solid(
            MeshData("Head exterior", rest["exterior_xyz"], rest["exterior_triangles"])
        )
    return audited_solid(collision_mesh(rest))


def clearance_probe():
    return strand_clearance.Probe(
        Path(tempfile.gettempdir()) / "workbench-strand-probe"
    )


def certify(data, rest, *, repair, groups=GROUPS):
    """Use the same physical follicle exception and swept segment test as deployment."""
    probe = clearance_probe()
    mesh = collision_mesh(rest)
    counts = {}
    for name in groups:
        p = data[name]
        roots = p[:, 0].copy()
        args = (data[name + "_radius"], data[name + "_host"], mesh.vertices, mesh.faces)
        for iteration in range(7):
            bad, stats = strand_clearance.check(probe, p, *args)
            if not bad.any():
                break
            if not repair or iteration == 6:
                raise ValueError(f"{name} fails swept clearance: {stats}")
            if iteration >= 4:
                from ..hair_engine.capillary_fibres import _trim_before_contact

                p = p.copy()
                _trim_before_contact(p, bad)
            else:
                p = strand_clearance.adjust(
                    probe, p, *args, bad, 0.00012 * 1.55**iteration
                )
        if not np.array_equal(roots, p[:, 0]):
            raise ValueError("Clearance moved a follicle")
        data[name] = p
        counts[name] = stats
    return counts


def root_candidates(rest, mask, shell, head, flow, count, rng):
    tri = rest["xyz"][rest["triangles"]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    region = (tri.max(1) >= shell.v.min(0)).all(1) & (tri.min(1) <= shell.v.max(0)).all(
        1
    )
    area = np.linalg.norm(normal, axis=1) * mask * region
    if area.sum() <= 0:
        raise ValueError("Shell misses the scalp cap")
    faces = rest["triangles"][mask]
    edges, counts = np.unique(
        np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )
    rim = rest["xyz"][edges[counts == 1]]
    rim_tree = None
    if len(rim):
        samples = [
            np.linspace(a, b, max(2, int(np.linalg.norm(a - b) / flow.pitch) + 2))
            for a, b in rim
        ]
        rim_tree = cKDTree(np.concatenate(samples))
    pool = []
    accepted = 0
    draws = 0
    while accepted < count:
        batch = min(65536, max(1024, 2 * (count - accepted)))
        host, bar = sample_faces(area, batch, rng)
        p = np.einsum("ni,nij->nj", bar, tri[host])
        n = unit(normal[host])
        launch = 0.65 * flow.pitch
        hit, _, to_shell = shell.ray(p, n)
        valid = shell.contains(p) & (hit >= 0) & (to_shell > launch + 2e-6)
        valid &= ~head.contains(p + n * launch)
        p, n = p[valid], n[valid]
        depth = flow.sample(flow.depth, p)
        if rim_tree is not None:
            depth = np.minimum(depth, rim_tree.query(p)[0])
        pool.append(np.column_stack((p, n, np.clip(depth / (3 * flow.pitch), 0, 1))))
        accepted += len(p)
        draws += batch
        if draws > max(100000, count * 150) and accepted < count:
            raise ValueError("Insufficient active scalp inside this shell layer")
    return np.vstack(pool), area.sum() * accepted / (2 * draws)


def blue_roots(pool, count, area, name, rng, anterior=(0, -1, 0)):
    """Random sequential inhibition on area-uniform proposals."""
    feather = pool[:, 6]
    weight = 0.12 + 0.88 * feather
    if name.startswith("Baby"):
        coordinate = pool[:, :3] @ anterior
        front = coordinate >= np.median(coordinate)
        weight = (1.05 - feather) * (front if name.endswith("Front") else ~front)
    order = np.argsort(
        -np.log(rng.uniform(1e-12, 1, len(pool))) / np.maximum(weight, 1e-30)
    )
    ids = order[weight[order] > 0]
    if len(ids) < count:
        raise ValueError("Inadequate scalp area for requested root group")
    xyz = pool[ids, :3]
    # KD-tree radius suppression enforces an actual Euclidean exclusion distance.
    tree = cKDTree(xyz)
    spacing = 0.62 * np.sqrt(area / count)
    for _ in range(12):
        available = np.ones(len(ids), bool)
        chosen = []
        for i in range(len(ids)):
            if available[i]:
                chosen.append(i)
                if len(chosen) == count:
                    return ids[chosen]
                available[tree.query_ball_point(xyz[i], spacing)] = False
        spacing *= 0.75
    raise ValueError("Unable to separate sampled follicles")


def advance_in_layer(flow, head, current, velocity, stride, clearance):
    """Advect along an interior offset of the sculpt, reprojecting grazing steps."""
    inward = unit(flow.sample(flow.inward, current))
    depth = flow.sample(flow.wall_distance, current)
    # Fade the normal component as a strand approaches its own outer layer.
    tangent = velocity - inward * (velocity * inward).sum(1)[:, None]
    weight = np.clip(1 - (depth - clearance) / (2 * flow.pitch), 0, 1)
    velocity = unit(
        (1 - weight[:, None]) * velocity
        + weight[:, None]
        * (
            tangent
            + inward * np.clip((clearance - depth) / flow.pitch, -0.4, 0.8)[:, None]
        )
    )
    hit, _, distance = flow.shell.ray(current, velocity)
    crossed = (hit >= 0) & (distance <= stride + 1e-6)
    if crossed.any():
        # The exact first hit supplies the tangent plane at a subgrid ridge.
        outward = flow.shell.normal[hit[crossed]]
        slide = velocity[crossed]
        slide -= outward * (np.maximum(0, (slide * outward).sum(1)) + 0.18)[:, None]
        velocity[crossed] = unit(slide)
    hit, _, distance = flow.shell.ray(current, velocity)
    travel = np.where(
        hit >= 0, np.minimum(stride, np.maximum(0, distance - 3e-6)), stride
    )
    proposal = current + velocity * travel[:, None]
    collided = head.contains(proposal)
    if collided.any():
        skin = unit(flow.sample(flow.skin_normal, current[collided]))
        slide = velocity[collided]
        slide += skin * (0.35 - np.minimum(0, (slide * skin).sum(1)))[:, None]
        slide = unit(slide)
        hit, _, distance = flow.shell.ray(current[collided], slide)
        length = np.where(
            hit >= 0,
            np.minimum(stride[collided], np.maximum(0, distance - 3e-6)),
            stride[collided],
        )
        proposal[collided] = current[collided] + slide * length[:, None]
    good = ~head.contains(proposal) & flow.shell.contains(proposal)
    return np.where(good[:, None], proposal, current)


def crossing_chords(shell, points):
    edge = np.diff(points, axis=1)
    length = np.linalg.norm(edge, axis=2)
    direction = unit(edge).reshape(-1, 3)
    origin = points[:, :-1].reshape(-1, 3)
    hits = np.zeros(length.size, bool)
    for shift in (0.0, 1e-6):
        face, _, distance = shell.ray(origin + shift * direction, direction)
        hits |= (face >= 0) & (distance + shift < length.ravel())
    return hits.reshape(length.shape)


def sample_lock_paths(paths, steps, shell):
    """Retain bend stations where a regular arc-length chord cuts across a fold."""
    sampled = np.stack([resample(p, steps) for p in paths]).astype("f4")
    affected = crossing_chords(shell, sampled).any(1)
    if not affected.any():
        return sampled
    dense = paths[affected].astype("f4")
    arc = np.pad(
        np.linalg.norm(np.diff(dense, axis=1), axis=2).cumsum(1), ((0, 0), (1, 0))
    )
    rows = np.arange(len(dense))[:, None]
    nodes = np.arange(dense.shape[1])
    last = np.argmax(arc, axis=1)
    indices = np.column_stack((np.zeros_like(last), last))
    for _ in range(steps - 2):
        selected = dense[rows, indices]
        bad = crossing_chords(shell, selected)
        # Map every traced station to the two retained endpoints of its interval.
        owner = np.zeros(arc.shape, dtype=int)
        owner[rows, indices] = np.arange(indices.shape[1])
        owner = np.minimum(np.maximum.accumulate(owner, axis=1), indices.shape[1] - 2)
        left, right = indices[rows, owner], indices[rows, owner + 1]
        span = arc[rows, right] - arc[rows, left]
        fraction = (arc - arc[rows, left]) / np.maximum(span, 1e-20)
        interp = dense[rows, left] + fraction[..., None] * (
            dense[rows, right] - dense[rows, left]
        )
        error = np.linalg.norm(dense - interp, axis=2)
        # In a safe interval split for curvature and even spacing. In an
        # intersecting interval first spend a station at the greatest bend.
        priority = error + 0.25 * span * np.minimum(fraction, 1 - fraction)
        priority += bad[rows, owner] * (arc[:, -1:] + 8 * error)
        interior = (nodes > left) & (nodes < right)
        split = np.argmax(np.where(interior, priority, -np.inf), axis=1)
        indices = np.sort(np.column_stack((indices, split)), axis=1)
    curves = dense[rows, indices]
    for row in np.flatnonzero(last + 1 < steps):
        curve = dense[row, : last[row] + 1]
        while len(curve) < steps:
            i = np.linalg.norm(np.diff(curve, axis=0), axis=1).argmax()
            curve = np.insert(curve, i + 1, 0.5 * (curve[i] + curve[i + 1]), axis=0)
        curves[row] = curve
    sampled[affected] = curves
    return sampled


class LockLengths:
    """Optional measured arc budget from registered reference follicles in metres."""

    def __init__(self, xyz, counts):
        counts = np.asarray(counts)
        xyz = np.asarray(xyz)
        if (
            counts.ndim != 1
            or counts.dtype.kind not in "iu"
            or not len(counts)
            or np.any(counts < 2)
            or xyz.shape != (int(counts.sum()), 3)
            or not np.isfinite(xyz).all()
        ):
            raise ValueError(
                "Expected packed finite XYZ curves and integer station counts"
            )
        end = np.cumsum(counts, dtype=np.intp)
        start = np.r_[0, end[:-1]]
        segment = np.linalg.norm(np.diff(xyz, axis=0, append=xyz[-1:]), axis=1)
        segment[end - 1] = 0
        self.lengths = np.add.reduceat(segment, start)
        if not np.all(self.lengths > 0):
            raise ValueError("Reference curves must have positive arc length")
        self.roots = cKDTree(xyz[start])

    def at(self, roots):
        k = min(5, len(self.lengths))
        _, ids = self.roots.query(roots, k=np.arange(1, k + 1))
        return np.median(self.lengths[ids], axis=1)


def trace(flow, head, samples, steps, rng, name, guides=None, lock_lengths=None):
    points, normals, feather = samples[:, :3], samples[:, 3:6], samples[:, 6]
    step = flow.pitch * 0.65
    _, _, thickness = flow.shell.ray(points, normals)
    depth = np.minimum(thickness * rng.uniform(0.12, 0.92, len(points)), 12 * step)
    launch = normals
    if flow.combed:
        initial = flow.sample(flow.field, points)
        flat = unit(initial - normals * (initial * normals).sum(1)[:, None])
        angle = np.deg2rad(rng.uniform(25, 35, len(points)))[:, None]
        launch = unit(flat * np.cos(angle) + normals * np.sin(angle))
    path = [points.copy(), points + launch * step]
    length = np.ptp(flow.shell.v, axis=0)
    clearance = np.clip(
        thickness * rng.uniform(0.05, 0.32, len(points)), step, 5 * step
    )
    # Allow travel to the fall or the distal rim, including shallow horizontal locks.
    fall = points[:, 2] - np.quantile(flow.shell.v[:, 2], 0.04)
    limit = np.maximum(
        (length.max() - 0.6 * min(length[2], length.max())), 1.25 * fall
    ) * (0.8 + 0.4 * feather)
    if lock_lengths is not None and name in ("HairMain", "Guides"):
        limit = np.minimum(limit, lock_lengths.at(points))
    if name.startswith("Baby"):
        limit *= rng.uniform(0.06, 0.18, len(points))
    moved = np.full(len(points), step)
    live = np.ones(len(points), bool)
    if guides is not None:
        nearest = cKDTree(guides[:, 0]).query(points)[1]
        guide = guides[nearest]
        guide_arc = np.c_[
            np.zeros(len(guide)),
            np.linalg.norm(np.diff(guide, axis=1), axis=2).cumsum(1),
        ]
    for _ in range(int(limit.max() / step) + 2):
        current = path[-1]
        direction = unit(flow.sample(flow.field, current))
        # Lift through a sampled fraction of the local thickness before following the
        # harmonic field. Different streamlines then occupy different depths.
        lift = np.exp(-moved / np.maximum(depth, 1e-6))
        if flow.combed:
            direction = unit(direction * (1 - lift[:, None]) + launch * lift[:, None])
        else:
            direction += normals * (2.4 * lift[:, None])
        if guides is not None:
            col = np.minimum((guide_arc < (moved + step)[:, None]).sum(1), steps - 1)
            toward = guide[np.arange(len(guide)), col] - current
            direction += 0.35 * unit(toward) * (1 - lift[:, None])
        n = unit(flow.sample(flow.skin_normal, current))
        near = flow.sample(flow.skin_distance, current) < 1.8 * step
        direction -= n * np.minimum(0, (direction * n).sum(1) * near)[:, None]
        direction = unit(direction)
        stride = np.minimum(step, np.maximum(0, limit - moved))
        previous = unit(path[-1] - path[-2])
        # Parallel transport the previous heading into the local tangent plane.
        # This prevents voxel-scale ridge features from reversing a growing lock.
        inward = unit(flow.sample(flow.inward, current))
        previous -= inward * (previous * inward).sum(1)[:, None]
        follow = np.clip(
            1 - flow.sample(flow.wall_distance, current) / (4 * step), 0, 1
        )
        direction = unit(direction + 1.6 * follow[:, None] * previous)
        proposal = advance_in_layer(flow, head, current, direction, stride, clearance)
        travelled = np.linalg.norm(proposal - current, axis=1)
        live &= (travelled > 1e-7) & (stride > 1e-7)
        path.append(np.where(live[:, None], proposal, current))
        moved += live * travelled
        if not np.any(live):
            break
    paths = np.stack(path, axis=1)
    return sample_lock_paths(paths, steps, flow.shell)


def stop_at_shell_exit(strands, shell):
    """Clip the first exiting chord, including chords spanning a concave fold."""
    trimmed = 0
    for start in range(0, len(strands), 1024):
        batch = strands[start : start + 1024]
        rows = np.arange(len(batch))
        for _ in range(batch.shape[1]):
            p = batch[rows]
            edge = np.diff(p, axis=1)
            length = np.linalg.norm(edge, axis=2)
            direction = unit(edge)
            origin = p[:, :-1].reshape(-1, 3)
            rays = direction.reshape(-1, 3)
            # Match both the boundary ray and the deployment intersection probe.
            # At grazing incidence a float32 origin offset changes the first hit.
            hit, _, distance = shell.ray(origin, rays)
            shifted_hit, _, shifted = shell.ray(origin + rays * 1e-6, rays)
            distance = np.minimum(
                np.where(hit >= 0, distance, np.inf),
                np.where(shifted_hit >= 0, shifted + 1e-6, np.inf),
            ).reshape(length.shape)
            outside = distance < length
            affected = np.flatnonzero(outside.any(1))
            if not len(affected):
                break
            rows = rows[affected]
            trimmed += len(rows)
            exits = outside[affected].argmax(1)
            for row, curve, col in zip(rows, affected, exits, strict=True):
                tip = p[curve, col] + direction[curve, col] * max(
                    0, distance[curve, col] - 2e-6
                )
                prefix = np.vstack((p[curve, : col + 1], tip))
                batch[row] = resample(prefix, batch.shape[1])
        else:
            raise ValueError("Unable to retain an interior shell prefix")
    return trimmed


def welded(mesh):
    ids = weld_vertex_positions(mesh.vertices)
    first = np.unique(ids, return_index=True)[1]
    return MeshData(mesh.name, mesh.vertices[first], ids[mesh.faces])


def from_shell(
    rest,
    shells,
    *,
    counts=(50000, 1000, 1000, 1500),
    points=24,
    resolution=96,
    seed=715,
    lock_lengths=None,
):
    """Return a standard bound groom plus CPU field and clearance measurements."""
    mask = np.asarray(rest["scalp_mask"])
    if mask.dtype != bool or mask.shape != (len(rest["triangles"]),) or not mask.any():
        raise ValueError("scalp_mask must be a nonempty boolean per native triangle")
    if (
        not shells
        or len(counts) != 4
        or min(counts) < len(shells)
        or counts[3] < 3 * len(shells)
        or not 16 <= points <= 32
    ):
        raise ValueError(
            "Need a positive budget per layer, three guides and 16–32 samples"
        )
    anterior = np.asarray(rest.get("anterior", (0, -1, 0)), dtype=float)
    if (
        anterior.shape != (3,)
        or not np.isfinite(anterior).all()
        or np.linalg.norm(anterior) == 0
    ):
        raise ValueError("anterior must be a finite nonzero rest-frame direction")
    # Audit each solid separately: the overlap of shell and scalp is intentional.
    head = domain_head(rest)
    centres = rest["xyz"][rest["triangles"][mask]].mean(1)
    rng = np.random.default_rng(seed)
    layers = []
    for mesh in shells:
        mesh = welded(mesh)
        shell = audited_solid(mesh)
        flow = FlowVolume(shell, head, centres, resolution)
        pool, area = root_candidates(
            rest, mask, shell, head, flow, max(1024, 5 * max(counts)), rng
        )
        layers.append((flow, pool, area))
    weights = [layer[2] for layer in layers]
    budgets = {
        name: allocation(n, weights, minimum=3 if name == "Guides" else 1)
        for name, n in zip(GROUPS, counts, strict=True)
    }
    groups = {name: [] for name in GROUPS}
    for layer, (flow, pool, area) in enumerate(layers):
        guides = None
        for name in ("Guides", *GROUPS[:-1]):
            selected = blue_roots(pool, budgets[name][layer], area, name, rng, anterior)
            roots = pool[selected]
            pool = np.delete(pool, selected, axis=0)
            strands = np.concatenate(
                [
                    trace(flow, head, part, points, rng, name, guides, lock_lengths)
                    for part in np.array_split(
                        roots, max(1, int(np.ceil(len(roots) / 512)))
                    )
                ]
            )
            groups[name].append(strands)
            if name == "Guides":
                guides = strands
    data, _ = strand_binding.bind_groups(
        {n: np.concatenate(p) for n, p in groups.items()}, rest, seed
    )
    for name in GROUPS:
        host, bind = data[name + "_host"], data[name + "_bind"]
        if not mask[host].all():
            raise ValueError("Binding left the follicle mask")
        data[name][:, 0] = strand_binding.rooted(
            rest["xyz"], rest["triangles"], host, bind
        )
    clearance = certify(data, rest, repair=True)
    if len(layers) > 1:
        for name in GROUPS:
            layer_id = np.repeat(np.arange(len(layers), dtype="u4"), budgets[name])
            data[name + "_layer"] = layer_id
            data[name + "_lock"] = layer_id
            data[name + "_subclump"] = np.zeros_like(layer_id)
        data.update(guide_bindings(data))
    trims = dict.fromkeys(GROUPS, 0)
    for _ in range(4):
        clipped = 0
        for name in GROUPS:
            for strands, (flow, _, _) in zip(
                np.split(data[name], np.cumsum(budgets[name])[:-1]), layers, strict=True
            ):
                count = stop_at_shell_exit(strands, flow.shell)
                trims[name] += count
                clipped += count
                if (
                    not flow.shell.contains(strands.reshape(-1, 3)).all()
                    or strand_binding.contacts(
                        strands, flow.shell.v, flow.shell.t
                    ).any()
                ):
                    raise ValueError("A cleared shaft left its assigned shell")
        if not clipped:
            break
        # Resampling a clipped arc can introduce a head chord. Recheck both
        # surfaces after a repair, including the final float32 curve stations.
        clearance = certify(data, rest, repair=True)
    else:
        raise ValueError("Head and shell clearance did not converge")
    return data, {
        "exit_clips": trims,
        "layers": [flow.stats for flow, _, _ in layers],
        "clearance": clearance,
    }


def shell_guides(
    rest,
    domain_mesh,
    ridge_mesh,
    observations,
    *,
    count=2200,
    points=28,
    resolution=96,
    seed=715,
    lengths=None,
):
    """Trace and fair only sculpt guides. Child follicles are planted separately."""
    if count < 4 or not 16 <= points <= 32:
        raise ValueError("Expected at least four guides and 16–32 stations")
    if set(observations) != {"front", "back", "left", "right"}:
        raise ValueError("Supply the four calibrated guide observations")
    mask = rest["scalp_mask"]
    head = domain_head(rest)
    shell = audited_solid(welded(domain_mesh))
    sculpt = audited_solid(welded(ridge_mesh))
    centres = rest["xyz"][rest["triangles"][mask]].mean(1)
    flow = FlowVolume(
        shell,
        head,
        centres,
        resolution,
        observations=observations,
        anterior=rest["anterior"],
        ridge_shell=sculpt,
    )
    rng = np.random.default_rng(seed)
    pool, area = root_candidates(
        rest, mask, shell, head, flow, max(4096, count * 8), rng
    )
    ids = blue_roots(pool, count, area, "Guides", rng, rest["anterior"])
    curves = np.concatenate(
        [
            trace(flow, head, roots, points, rng, "Guides", lock_lengths=lengths)
            for roots in np.array_split(pool[ids], max(1, int(np.ceil(count / 512))))
        ]
    )
    # Pin launch and tip. Only accept smoothing where both adjoining chords
    # stay inside the sculpted volume.
    for _ in range(3):
        smooth = curves.copy()
        smooth[:, 2:-1] += 0.30 * (
            0.5 * (curves[:, 1:-2] + curves[:, 3:]) - curves[:, 2:-1]
        )
        safe = ~crossing_chords(shell, smooth).any(1)
        curves[safe] = smooth[safe]
    data, _ = strand_binding.bind_groups(
        {"Guides": curves}, rest, seed, names=("Guides",)
    )
    data["Guides"][:, 0] = strand_binding.rooted(
        rest["xyz"], rest["triangles"], data["Guides_host"], data["Guides_bind"]
    )
    audit = certify(data, rest, repair=True, groups=("Guides",))
    return data, {"harmonic": flow.stats, "neutral": audit, "guides": count}
