"""Weight-free four-camera inverse rendering on CPU. Image coordinates are pixel centres."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .. import strand_clearance
from ..strand_binding import GROUPS, rooted, unit
from .hair_shell import (
    certify,
    clearance_probe,
    collision_mesh,
    domain_head,
    grid_for,
    sample_grid,
    voxelize,
)
from .projection import Mesh, project

VIEWS = ("front", "back", "left", "right")


class Splatter:
    """Integrate segment opacity and depth-weighted shaft direction in each pixel."""

    def __init__(self, camera, shape, head):
        self.diameter = None
        self.camera = camera
        self.shape = shape
        self.matrix = np.asarray(camera["projection"], dtype=float)
        self.toward = np.asarray(camera["toward_camera"], dtype=float)
        if self.matrix.shape != (2, 4) or self.toward.shape != (3,):
            raise ValueError(
                "Expected a 2x4 orthographic projection and a view direction"
            )
        if (
            not np.isfinite(self.matrix).all()
            or np.linalg.matrix_rank(self.matrix[:, :3]) != 2
            or not np.isclose(np.linalg.norm(self.toward), 1)
            or not np.allclose(unit(self.matrix[:, :3]) @ self.toward, 0, atol=1e-5)
        ):
            raise ValueError("Invalid orthographic calibration")
        self.head_z = head.raster(camera, (0, 0, shape[1], shape[0]))[1].ravel()
        self.depth_band = 0.5 / np.linalg.norm(self.matrix[:, :3], axis=1).max()

    def fragments(self, uv, depth, ends, zbuffer=None):
        """Bilinear footprint and soft nearest-depth weights for the visible orientation."""
        height, width = self.shape
        for start in range(0, len(ends), 8192):
            first = ends[start : start + 8192]
            delta = uv[first + 1] - uv[first]
            length = np.linalg.norm(delta, axis=1)
            count = np.maximum(1, np.ceil(length * 1.5).astype(int))
            if count.max(initial=0) > 4 * max(self.shape):
                raise ValueError(
                    "Projected segment exceeds the calibrated image extent"
                )
            local = np.repeat(np.arange(len(first)), count)
            along = (
                np.arange(len(local)) - np.repeat(count.cumsum() - count, count) + 0.5
            ) / count[local]
            seg = first[local]
            xy = uv[seg] + along[:, None] * delta[local]
            z = depth[seg] + along * (depth[seg + 1] - depth[seg])
            cell = np.floor(xy).astype(int)
            frac = xy - cell
            for ox, oy in ((0, 0), (0, 1), (1, 0), (1, 1)):
                x, y = cell[:, 0] + ox, cell[:, 1] + oy
                index = np.clip(y * width + x, 0, width * height - 1)
                fx = frac[:, 0] if ox else 1 - frac[:, 0]
                fy = frac[:, 1] if oy else 1 - frac[:, 1]
                weight = fx * fy
                keep = (
                    (x >= 0)
                    & (x < width)
                    & (y >= 0)
                    & (y < height)
                    & (weight > 1e-10)
                    & (length[local] > 1e-7)
                    & (z >= self.head_z[index] - 1e-6)
                )
                if zbuffer is None:
                    yield index[keep], z[keep]
                    continue
                visibility = np.exp(
                    np.minimum(0, (z[keep] - zbuffer[index[keep]]) / self.depth_band)
                )
                row = local[keep]
                derivative = np.column_stack(
                    ((2 * ox - 1) * fy[keep], (2 * oy - 1) * fx[keep])
                )
                tangent = delta[row] / length[row, None]
                tx, ty = tangent.T
                axial = np.column_stack((tx * tx - ty * ty, 2 * tx * ty))
                yield (
                    index[keep],
                    seg[keep],
                    along[keep],
                    weight[keep],
                    derivative,
                    length[row],
                    count[row],
                    tangent,
                    axial,
                    visibility,
                )

    def forward(self, xyz, ends):
        uv = project(self.camera, xyz)
        depth = xyz @ self.toward
        zbuffer = np.full(self.head_z.shape, -np.inf)
        for pix, z in self.fragments(uv, depth, ends):
            np.maximum.at(zbuffer, pix, z)
        accum = np.zeros((len(zbuffer), 4))
        for pix, seg, _, w, _, length, count, _, axial, vis in self.fragments(
            uv, depth, ends, zbuffer
        ):
            width = 1 if self.diameter is None else self.diameter[seg]
            mass = width * w * length / count
            visible = mass * vis
            for channel, contribution in enumerate(
                (mass, visible, visible * axial[:, 0], visible * axial[:, 1])
            ):
                np.add.at(accum[:, channel], pix, contribution)
        mass = accum[:, 0]
        alpha = -np.expm1(-mass)
        visible = np.maximum(accum[:, 1], 1e-15)
        orient = accum[:, 2:] / visible[:, None]
        return (
            alpha.reshape(self.shape),
            orient.reshape(*self.shape, 2),
            (uv, depth, ends, zbuffer, visible),
        )

    def backward(self, state, alpha, orient, da, do):
        uv, depth, ends, zbuffer, visible = state
        moment_grad = do.reshape(-1, 2) / visible[:, None]
        mass_grad = da.ravel() * (1 - alpha.ravel())
        grad = np.zeros_like(uv)
        depth_grad = np.zeros(len(uv))
        for pix, seg, t, w, dw, length, count, tangent, axial, vis in self.fragments(
            uv, depth, ends, zbuffer
        ):
            visible_gain = vis * (
                moment_grad[pix] * (axial - orient.reshape(-1, 2)[pix])
            ).sum(1)
            width = 1 if self.diameter is None else self.diameter[seg]
            gain = width * (mass_grad[pix] + visible_gain)
            dz = width * visible_gain * w * length / (count * self.depth_band)
            np.add.at(depth_grad, seg, dz * (1 - t))
            np.add.at(depth_grad, seg + 1, dz * t)
            position = dw * (gain * length / count)[:, None]
            # d(cos 2a, sin 2a)/da and da/d(projected segment).
            angular = (
                2
                * width
                * vis
                * (
                    moment_grad[pix, 1] * axial[:, 0]
                    - moment_grad[pix, 0] * axial[:, 1]
                )
            )
            perp = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            direction = (gain[:, None] * tangent + angular[:, None] * perp) * (
                w / count
            )[:, None]
            np.add.at(grad, seg, (1 - t[:, None]) * position - direction)
            np.add.at(grad, seg + 1, t[:, None] * position + direction)
        return grad @ self.matrix[:, :3] + depth_grad[:, None] * self.toward


def image_loss(alpha, orient, target):
    mask, axis, confidence = (target[k] for k in ("alpha", "axial", "confidence"))
    den = max(1.0, mask.sum())
    diff = alpha - mask
    coverage_weight = target.get("coverage_weight", 1)
    coverage = np.sum(coverage_weight * diff**2) / den
    # A low-pass silhouette supplies gradients across small gaps between projected shafts.
    blur = ndimage.gaussian_filter(diff, 2)
    silhouette = np.sum(blur**2) / den
    da = 2 * (coverage_weight * diff + ndimage.gaussian_filter(blur, 2)) / den
    weight = mask * confidence
    scale = max(weight.sum(), 1.0)
    residual = orient - axis
    angular = (residual**2).sum(2)
    orientation = (weight * alpha * angular).sum() / scale
    da += 0.25 * weight * angular / scale
    do = (0.5 * weight * alpha / scale)[..., None] * residual
    return (
        {
            "silhouette": float(silhouette),
            "coverage": float(coverage),
            "orientation": float(orientation),
        },
        da,
        do,
    )


class Layout:
    def __init__(self, data):
        self.xyz = np.concatenate([data[n].reshape(-1, 3) for n in GROUPS]).astype(
            float
        )
        roots, ends, owners, ramps = [], [], [], []
        offset = nroot = 0
        for name in GROUPS:
            p = data[name]
            n, k = p.shape[:2]
            roots.extend(offset + np.arange(n) * k)
            owners.append(np.repeat(np.arange(nroot, nroot + n), k))
            if name != "Guides":
                ends.append(
                    (offset + np.arange(n)[:, None] * k + np.arange(k - 1)).ravel()
                )
            arc = np.c_[
                np.zeros(n), np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1)
            ]
            ramps.append((-np.expm1(-4 * arc / np.maximum(arc[:, -1:], 1e-12))).ravel())
            nroot += n
            offset += n * k
        self.roots, self.ends = np.asarray(roots), np.concatenate(ends)
        self.owner, self.ramp = np.concatenate(owners), np.concatenate(ramps)
        self.offsets = self.xyz - self.xyz[self.roots[self.owner]]


def lattice(xyz, size):
    if not 2 <= size <= 16:
        raise ValueError("Deformation grid side must be in [2, 16]")
    low, high = xyz.min(0), xyz.max(0)
    grid = (xyz - low) / np.maximum(high - low, 1e-9) * (size - 1)
    base = np.minimum(np.floor(grid).astype(int), size - 2)
    frac = grid - base
    indices, weights = [], []
    for corner in np.ndindex(2, 2, 2):
        indices.append(np.ravel_multi_index((base + corner).T, (size,) * 3))
        weights.append(np.prod(np.where(corner, frac, 1 - frac), axis=1))
    return sparse.csr_matrix(
        (
            np.column_stack(weights).ravel(),
            np.column_stack(indices).ravel(),
            np.arange(0, len(xyz) * 8 + 1, 8),
        ),
        shape=(len(xyz), size**3),
    )


def root_graph(rest, data, roots):
    """Scalp neighbours within a connected host component; no smoothing across detached meshes."""
    from scipy.sparse.csgraph import connected_components

    faces = rest["triangles"]
    graph = sparse.coo_matrix(
        (np.ones(3 * len(faces)), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
        shape=(len(rest["xyz"]),) * 2,
    )
    labels = connected_components(graph, directed=False)[1]
    hosts = np.concatenate([data[n + "_host"] for n in GROUPS])
    component = labels[faces[hosts, 0]]
    edges = []
    for group in np.unique(component):
        ids = np.flatnonzero(component == group)
        if len(ids) >= 2:
            idx = cKDTree(roots[ids]).query(roots[ids], k=min(5, len(ids)))[1]
            edges.extend(
                zip(np.repeat(ids, idx.shape[1]), ids[idx.ravel()], strict=True)
            )
    return np.unique(
        np.sort(np.asarray(edges, dtype=int).reshape(-1, 2), axis=1), axis=0
    ).T


def orientation_displacement(layout, data, cameras, views, groups=GROUPS):
    """Integrate a length-preserving tangent adjustment inferred from visible image axes."""
    out = np.zeros_like(layout.xyz)
    offset = 0
    for name in groups:
        curves = data[name]
        group = out[offset : offset + curves.size // 3].reshape(curves.shape)
        offset += curves.size // 3
        for first in range(0, len(curves), 2048):
            p = curves[first : first + 2048].astype(float)
            midpoint = (p[:, 1:] + p[:, :-1]) * 0.5
            xyz = midpoint.reshape(-1, 3)
            edge = np.diff(p, axis=1)
            system = np.broadcast_to(np.eye(3), (len(xyz), 3, 3)).copy()
            for cam, target in zip(cameras, views, strict=True):
                uv = np.rint(project(cam.camera, xyz)).astype(int)
                h, w = cam.shape
                x, y = uv.T
                valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
                x, y = x.clip(0, w - 1), y.clip(0, h - 1)
                valid &= xyz @ cam.toward >= cam.head_z[y * w + x] - cam.depth_band
                axial = target["axial"][y, x]
                angle = np.arctan2(axial[:, 1], axial[:, 0]) * 0.5
                # Orthographic back-projection of the normal to the image ridge.
                n = unit(
                    -np.sin(angle)[:, None] * cam.matrix[0, :3]
                    + np.cos(angle)[:, None] * cam.matrix[1, :3]
                )
                weight = 8 * valid * target["alpha"][y, x] * target["confidence"][y, x]
                system += weight[:, None, None] * n[:, :, None] * n[:, None, :]
            tangent = np.linalg.solve(system, edge.reshape(-1, 3, 1))[..., 0].reshape(
                edge.shape
            )
            tangent = unit(tangent) * np.linalg.norm(edge, axis=2, keepdims=True)
            delta = tangent - edge
            delta[:, 0] = 0
            group[first : first + len(p), 1:] = np.cumsum(delta, axis=1)
    return out


def project_native_step(points, original, radius, host, mesh, probe):
    """Project contacted endpoints onto the exterior side of native triangles.

    The analytic swept test includes the follicle seat and pinnae. The local
    projection is repeated at joins since moving one endpoint changes two tubes.
    """
    vertices, faces = mesh.vertices, mesh.faces
    rows = np.arange(len(points))
    affected = np.zeros(len(points), bool)
    affected_stations = np.zeros(points.shape[:2], bool)
    for iteration in range(8 + points.shape[1]):
        p = points[rows]
        bad, _ = strand_clearance.check(
            probe, p, radius[rows], host[rows], vertices, faces
        )
        touching = bad.any(1)
        if not touching.any():
            break
        rows = rows[touching]
        affected[rows] = True
        p, bad = p[touching], bad[touching]
        stations = np.zeros(p.shape[:2], bool)
        stations[:, 1:] |= bad
        stations[:, :-1] |= bad
        stations[:, 0] = False
        affected_stations[rows] |= stations
        if iteration >= 7:
            # Restore only endpoints involved in a stubborn contact island. If
            # doing so introduces another join contact, its endpoints enter on
            # the next check. The certified input bounds this finite process.
            points[rows] = np.where(affected_stations[rows, :, None], original[rows], p)
            continue
        lifted = strand_clearance.adjust(
            probe,
            p,
            radius[rows],
            host[rows],
            vertices,
            faces,
            bad,
            0.00012 * 1.5**iteration,
        )
        ids = probe.query(vertices, faces, lifted)
        triangles = vertices[faces[ids]]
        normal = unit(
            np.cross(
                triangles[:, :, 1] - triangles[:, :, 0],
                triangles[:, :, 2] - triangles[:, :, 0],
            )
        )
        smooth = 0.12 * (0.5 * (lifted[:, :-2] + lifted[:, 2:]) - lifted[:, 1:-1])
        n = normal[:, 1:-1]
        lifted[:, 1:-1] += smooth - n * (smooth * n).sum(2, keepdims=True)
        points[rows] = np.where(stations[:, :, None], lifted, p)
    else:
        raise ValueError("Local contact projection did not converge")
    return int(affected.sum())


def refine(data, rest, views, *, grid_size=5, iterations=35, seconds=120):
    """Fit image tangents, a displacement lattice and follicle lengths under local clearance."""
    if (
        set(views) != set(VIEWS)
        or iterations < 1
        or not np.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError(
            "Supply four calibrated orthographic views and a positive CPU budget"
        )
    start = monotonic()
    layout = Layout(data)
    head = domain_head(rest)
    occluder = Mesh(rest["xyz"], rest["triangles"])
    cameras = []
    views = {name: dict(item) for name, item in views.items()}
    for name in VIEWS:
        view = views[name]
        mask, axial, conf = (
            np.asarray(view[k]) for k in ("alpha", "axial", "confidence")
        )
        if (
            mask.ndim != 2
            or axial.shape != (*mask.shape, 2)
            or conf.shape != mask.shape
            or not np.isfinite(axial).all()
            or not np.isfinite(mask).all()
            or not np.isfinite(conf).all()
            or mask.min() < 0
            or mask.max() > 1
            or not mask.any()
            or conf.min() < 0
            or conf.max() > 1
        ):
            raise ValueError(f"Invalid observations for {name}")
        cameras.append(Splatter(view["camera"], mask.shape, occluder))
        cam = cameras[-1]
        if view.get("physical_opacity", False):
            radii = np.concatenate([data[g + "_radius"].ravel() for g in GROUPS])
            cam.diameter = (radii + np.roll(radii, -1)) * np.linalg.norm(
                cam.matrix[0, :3]
            )
            if "scalp_mask" in rest:
                face, _ = occluder.raster(
                    cam.camera, (0, 0, mask.shape[1], mask.shape[0])
                )
                view["coverage_weight"] = (
                    1 + 3 * (face >= 0) * rest["scalp_mask"][face] * mask
                )
    f, b, l, r = (cam.toward for cam in cameras)
    if f @ b > -0.9 or l @ r > -0.9 or abs(f @ l) > 0.3:
        raise ValueError("Expected opposite front/back and left/right camera pairs")
    for name in GROUPS:
        p = data[name]
        attached = rooted(
            rest["xyz"], rest["triangles"], data[name + "_host"], data[name + "_bind"]
        )
        if (
            not np.isfinite(p).all()
            or not np.isfinite(attached).all()
            or np.any(data[name + "_bind"][:, 2] != 0)
            or np.linalg.norm(attached - p[:, 0], axis=1).max() >= 1e-6
        ):
            raise ValueError(f"{name} requires a registered scalp binding")
    before_clearance = certify(dict(data), rest, repair=False)
    op = lattice(layout.xyz, grid_size)
    pitch_scale = np.linalg.norm(np.ptp(layout.xyz, axis=0)) * 0.12
    a, b = root_graph(rest, data, layout.xyz[layout.roots])
    origin, pitch, shape = grid_for(head.v, 96)
    inside = voxelize(head, origin, pitch, shape)
    sdf = (
        ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)
    ) * pitch
    ngrid = grid_size**3 * 3
    orientation = orientation_displacement(
        layout, data, cameras, [views[n] for n in VIEWS]
    )
    history = []
    best_loss, best_params, best_xyz = np.inf, None, None

    native = collision_mesh(rest)
    probe = clearance_probe()

    def warp(params):
        grid = params[:ngrid].reshape(-1, 3)
        scale = np.exp(params[ngrid:-1])[layout.owner, None]
        xyz = layout.xyz + layout.ramp[:, None] * (
            pitch_scale * (op @ grid) + (scale - 1) * layout.offsets
        )
        return xyz + params[-1] * orientation, grid, scale

    def evaluate(params, *, stored=None):
        nonlocal best_loss, best_params, best_xyz
        xyz, grid, scale = warp(params)
        projected = 0
        if stored is not None:
            xyz = stored
        elif np.any(params):
            start_row = 0
            for name in GROUPS:
                source = data[name]
                end_row = start_row + source.size // 3
                curves = (
                    xyz[start_row:end_row].reshape(source.shape).astype(source.dtype)
                )
                projected += project_native_step(
                    curves,
                    source,
                    data[name + "_radius"],
                    data[name + "_host"],
                    native,
                    probe,
                )
                xyz[start_row:end_row] = curves.reshape(-1, 3)
                start_row = end_row
        grad = np.zeros_like(xyz) if stored is None else None
        scores = {}
        cost = 0.0

        def photo_term(pair):
            name, cam = pair
            alpha, axis, state = cam.forward(xyz, layout.ends)
            terms, da, do = image_loss(alpha, axis, views[name])
            derivative = (
                cam.backward(state, alpha, axis, da, do) if grad is not None else None
            )
            return name, terms, derivative

        pairs = list(zip(VIEWS, cameras, strict=True))
        if len(layout.ends) > 100_000:
            # Each camera owns its own splat buffers. Sum results in view order.
            with ThreadPoolExecutor(max_workers=len(pairs)) as executor:
                terms_by_view = list(executor.map(photo_term, pairs))
        else:
            terms_by_view = map(photo_term, pairs)
        for name, terms, derivative in terms_by_view:
            scores[name] = terms
            cost += (
                terms["silhouette"] + terms["coverage"] + 0.25 * terms["orientation"]
            ) / 4
            if grad is not None:
                grad += derivative / 4
        penetration = np.minimum(0, sample_grid(sdf, xyz, origin, pitch) + 0.00005)
        penetration[layout.roots] = 0
        norm = 1 / (len(xyz) * pitch_scale**2)
        cost += 8 * norm * penetration @ penetration
        grid4 = grid.reshape(grid_size, grid_size, grid_size, 3)
        lap = np.stack(
            [
                ndimage.laplace(col, mode="reflect")
                for col in grid4.transpose(3, 0, 1, 2)
            ],
            axis=-1,
        )
        cost += 0.01 * np.mean(lap**2)
        diff = params[ngrid + a] - params[ngrid + b]
        cost += 0.03 * (diff @ diff) / max(1, len(diff))
        if stored is not None:
            return {"objective": float(cost), "views": scores}
        active = penetration < 0
        # Differentiate the same trilinear SDF reconstruction used in the barrier.
        coords = ((xyz[active] - origin) / pitch).T
        for axis in range(3):
            low = coords.copy()
            low[axis] = np.floor(coords[axis])
            high = low.copy()
            high[axis] += 1
            derivative = (
                ndimage.map_coordinates(sdf, high, order=1, mode="nearest")
                - ndimage.map_coordinates(sdf, low, order=1, mode="nearest")
            ) / pitch
            grad[active, axis] += (16 * norm) * penetration[active] * derivative
        orientation_grad = np.einsum("ij,ij->", grad, orientation)
        grad *= layout.ramp[:, None]
        grid_grad = pitch_scale * (op.T @ grad)
        length_grad = np.bincount(
            layout.owner,
            weights=(grad * layout.offsets * scale).sum(1),
            minlength=len(layout.roots),
        )
        for axis in range(3):
            grid_grad[:, axis] += (0.02 / grid.size) * ndimage.laplace(
                lap[..., axis], mode="reflect"
            ).ravel()
        np.add.at(length_grad, a, 0.06 * diff / max(1, len(diff)))
        np.add.at(length_grad, b, -0.06 * diff / max(1, len(diff)))
        history.append(
            {"objective": float(cost), "views": scores, "projected_strands": projected}
        )
        if cost < best_loss:
            best_loss, best_params, best_xyz = cost, params.copy(), xyz.copy()
        return cost, np.r_[grid_grad.ravel(), length_grad, orientation_grad]

    zero = np.zeros(ngrid + len(layout.roots) + 1)

    def bounded(params):
        if history and monotonic() - start >= seconds:
            raise TimeoutError
        return evaluate(params)

    try:
        result = minimize(
            bounded,
            zero,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1, 1)] * (len(zero) - 1) + [(0, 1)],
            options={"maxiter": iterations, "maxls": 12, "ftol": 1e-9, "gtol": 1e-7},
        )
        reason = str(result.message)
    except TimeoutError:
        reason = "CPU time budget"
    # Score and publish the same projected float32 geometry that was optimized.
    candidate = dict(data)
    offset = 0
    for name in GROUPS:
        size = data[name].size // 3
        candidate[name] = (
            best_xyz[offset : offset + size]
            .reshape(data[name].shape)
            .astype(data[name].dtype)
        )
        offset += size
    after_clearance = certify(candidate, rest, repair=False)
    final = evaluate(best_params, stored=best_xyz)
    root_error = max(
        np.linalg.norm(candidate[n][:, 0] - data[n][:, 0], axis=1).max() for n in GROUPS
    )
    return candidate, {
        "history": history,
        "initial": history[0],
        "final": final,
        "evaluations": len(history),
        "stop": reason,
        "seconds": float(monotonic() - start),
        "budget_seconds": seconds,
        "accepted_fraction": 1.0,
        "image_tangent_weight": float(best_params[-1]),
        "root_max_mm": float(root_error * 1000),
        "before_clearance": before_clearance,
        "after_clearance": after_clearance,
    }


def projected_guide_direction(points, camera, view):
    """Confidence-weighted axial residual at visible guide segment midpoints.

    Weight by projected length so almost end-on segments contribute little.
    The local derivative holds pixel correspondences fixed for a solver step.
    """
    matrix = camera.matrix[:, :3]
    starts, ends = points[:, :-1], points[:, 1:]
    mid = (starts + ends) * 0.5
    pixel = np.rint(project(camera.camera, mid.reshape(-1, 3))).astype(int)
    h, w = camera.shape
    x, y = pixel.T
    visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    visible &= (
        mid.reshape(-1, 3) @ camera.toward
        >= camera.head_z[y * w + x] - camera.depth_band
    )
    weight = visible * view["alpha"][y, x] * view["confidence"][y, x]
    target = view["axial"][y, x]
    theta = 0.5 * np.arctan2(target[:, 1], target[:, 0])
    normal = np.column_stack((-np.sin(theta), np.cos(theta)))
    edge = (ends - starts).reshape(-1, 3) @ matrix.T
    length = np.sqrt(np.sum(edge**2, axis=1) + 0.25)
    signed = (edge * normal).sum(1)
    # Quotient of integrated perpendicular energy and visible arc length.
    denom = max(float(weight @ length), 1e-9)
    ratio = signed / length
    cost = float(weight @ (signed * ratio)) / denom
    derivative = (
        2 * ratio[:, None] * normal
        - (ratio**2 + cost)[:, None] * edge / length[:, None]
    )
    force = ((weight[:, None] / denom * derivative) @ matrix).reshape(starts.shape)
    grad = np.zeros_like(points, dtype=float)
    grad[:, :-1] -= force
    grad[:, 1:] += force
    return cost, grad


def guide_basis(k):
    t = np.linspace(0, 1, k)
    # A pinned launch and four free Bernstein controls per guide. No shared spatial lattice.
    t = np.maximum(0, (t - t[1]) / (1 - t[1]))
    return np.stack(
        [4 * t * (1 - t) ** 3, 6 * t**2 * (1 - t) ** 2, 4 * t**3 * (1 - t), t**4],
        axis=1,
    )


def refine_guides(data, rest, observations, *, iterations=15, seconds=150):
    """Fit independent quartic guide curves, sharing displacement across adjacent follicles."""
    from types import SimpleNamespace

    if set(observations) != set(VIEWS) or iterations < 1 or seconds <= 0:
        raise ValueError("Supply four calibrated views and a positive solver budget")
    source = data["Guides"]
    n, k = source.shape[:2]
    if n < 2 or k < 5:
        raise ValueError("Guide refinement needs multiple sampled guides")
    native = collision_mesh(rest)
    head = Mesh(native.vertices, native.faces)
    certify(data, rest, repair=False, groups=("Guides",))
    roots = rooted(
        rest["xyz"], rest["triangles"], data["Guides_host"], data["Guides_bind"]
    )
    if not np.array_equal(roots, source[:, 0]):
        raise ValueError("Guide roots must match the native binding exactly")
    neighbors = cKDTree(roots).query(roots, k=min(n, 5))[1][:, 1:]
    tails = (np.arange(n)[:, None] * k + np.arange(k - 1)).ravel()
    basis = guide_basis(k)
    extent = np.linalg.norm(np.ptp(source.reshape(-1, 3), axis=0))
    scale = 0.09 * extent
    views = [dict(observations[name]) for name in VIEWS]
    cams = [Splatter(v["camera"], v["alpha"].shape, head) for v in views]
    scalp_faces = np.zeros(len(native.faces), dtype=bool)
    scalp_faces[: len(rest["triangles"])] = rest["scalp_mask"]
    for cam, v in zip(cams, views, strict=True):
        h, w = v["alpha"].shape
        face, _ = head.raster(cam.camera, (0, 0, w, h))
        v["coverage_weight"] = 1 + 3 * (face >= 0) * scalp_faces[face] * v["alpha"]
    target = orientation_displacement(
        SimpleNamespace(xyz=source.reshape(-1, 3)),
        data,
        cams,
        views,
        groups=("Guides",),
    ).reshape(source.shape)
    comb = np.einsum("bk,nkd->nbd", np.linalg.pinv(basis), target) / scale
    probe = clearance_probe()
    best = [np.inf, source.copy(), None]
    history = []
    started = monotonic()

    def evaluate(flat):
        controls = flat.reshape(n, 4, 3)
        trial = (source + scale * np.einsum("kb,nbd->nkd", basis, controls)).astype(
            source.dtype
        )
        projected = project_native_step(
            trial, source, data["Guides_radius"], data["Guides_host"], native, probe
        )
        xyz = trial.reshape(-1, 3)
        cost = 0.0
        grad = np.zeros_like(xyz, dtype=float)
        scores = {}
        for key, cam, view in zip(VIEWS, cams, views, strict=True):
            alpha, axis, state = cam.forward(xyz, tails)
            loss, da, do = image_loss(alpha, axis, view)
            angular, local_grad = projected_guide_direction(trial, cam, view)
            loss["visible_segment_direction"] = angular
            cost += 8 * angular / len(cams)
            grad += 8 * local_grad.reshape(xyz.shape) / len(cams)
            scores[key] = loss
            cost += (
                loss["silhouette"] + loss["coverage"] + 0.25 * loss["orientation"]
            ) / 4
            grad += cam.backward(state, alpha, axis, da, do) / 4
        g = scale * np.einsum("kb,nkd->nbd", basis, grad.reshape(source.shape))
        # A guide is a section of an eventual lock. The image-line prior supplies
        # a direction even where a sparse guide has no silhouette gradient.
        residual = controls - comb
        cost += 0.16 * np.mean(residual**2)
        g += (0.32 / residual.size) * residual
        diff = controls[:, None] - controls[neighbors]
        cost += 0.12 * np.mean(diff**2)
        dg = (0.24 / diff.size) * diff
        g += dg.sum(1)
        np.add.at(g, neighbors, -dg)
        history.append(
            {"loss": float(cost), "views": scores, "contacted_guides": projected}
        )
        if cost < best[0]:
            best[:] = [cost, trial.copy(), flat.copy()]
        return cost * n, g.ravel() * n

    zero = np.zeros_like(comb)
    evaluate(zero.ravel())
    evaluate(np.clip(0.60 * comb, -1, 1).ravel())

    def bounded(x):
        if monotonic() - started > seconds:
            raise TimeoutError
        return evaluate(x)

    try:
        minimize(
            bounded,
            best[2],
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1, 1)] * zero.size,
            options={"maxiter": iterations, "maxls": 8, "ftol": 1e-8},
        )
    except TimeoutError:
        pass
    result = dict(data, Guides=best[1])
    certify(result, rest, repair=False, groups=("Guides",))
    delta = np.linalg.norm(best[1] - source, axis=2) * 1000
    return result, {
        "history": history,
        "best_loss": float(best[0]),
        "root_mm": float(delta[:, 0].max()),
        "max_mm": float(delta.max()),
        "p95_mm": float(np.percentile(delta, 95)),
        "seconds": monotonic() - started,
    }


def fit_measured_contours(data, rest, views, mattes):
    """Transfer a measured child silhouette residual to root-pinned guide controls."""
    if set(views) != set(VIEWS) or set(mattes) != set(VIEWS):
        raise ValueError(
            "Supply four calibrated target views and matching measured opacity"
        )
    points = data["Guides"]
    count, knots = points.shape[:2]
    if count < 4 or knots < 5:
        raise ValueError("Contour feedback requires at least four sampled guides")
    expected = rooted(
        rest["xyz"], rest["triangles"], data["Guides_host"], data["Guides_bind"]
    )
    if not np.array_equal(points[:, 0], expected):
        raise ValueError("Measured guides belong to a different native binding")
    certify(data, rest, repair=False, groups=("Guides",))
    basis = guide_basis(knots)
    native = collision_mesh(rest)
    mesh = Mesh(native.vertices, native.faces)
    # Four displacement vectors (metres) per guide. Each visible camera
    # constrains only motion in its image plane.
    lhs = np.tile(0.15 * np.eye(12), (count, 1, 1))
    rhs = np.zeros((count, 12))
    observations = {}
    for name in VIEWS:
        view = views[name]
        target = np.asarray(view["alpha"]) >= 0.5
        measured = np.asarray(mattes[name], dtype=float)
        if (
            measured.shape != target.shape
            or not np.isfinite(measured).all()
            or np.any((measured < 0) | (measured > 1))
        ):
            raise ValueError(
                "Measured opacity and target must share a calibrated image"
            )
        h, w = target.shape
        scale = max(1, np.ptp(np.where(target)[1])) if target.any() else 1
        # Estimate the envelope at lock scale, suppressing single-strand holes.
        blur = max(1.0, 0.007 * scale)
        source = ndimage.gaussian_filter(measured, blur) >= 0.45
        target = ndimage.gaussian_filter(target.astype(float), blur) >= 0.45
        if not source.any() or not target.any():
            raise ValueError("Empty calibrated hair silhouette")
        if np.array_equal(source, target):
            observations[name] = 0.0
            continue
        boundary = source & ~ndimage.binary_erosion(source)
        distance, near = ndimage.distance_transform_edt(~boundary, return_indices=True)
        signed = ndimage.gaussian_filter(
            ndimage.distance_transform_edt(target)
            - ndimage.distance_transform_edt(~target),
            blur,
        )
        dy, dx = np.gradient(signed)
        normal = unit(np.stack((dx, dy), axis=-1))
        shift = -np.clip(signed, -0.13 * scale, 0.13 * scale)[..., None] * normal
        # Average only boundary correspondences, avoiding attraction to arbitrary
        # interior texture or independent hairs in a sparse section.
        mass = np.maximum(ndimage.gaussian_filter(boundary.astype(float), blur), 1e-9)
        edge_shift = np.stack(
            [
                ndimage.gaussian_filter(s * boundary, blur) / mass
                for s in shift.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        cam = Splatter(view["camera"], target.shape, mesh)
        uv = np.rint(project(cam.camera, points)).astype(int)
        x, y = uv.transpose(2, 0, 1)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        weight = inside * (
            points @ cam.toward >= cam.head_z[y * w + x] - cam.depth_band
        )
        weight = weight * np.exp(-0.5 * (distance[y, x] / (0.07 * scale)) ** 2)
        delta = edge_shift[near[0, y, x], near[1, y, x]]
        pixels_per_m = np.linalg.norm(cam.matrix[0, :3])
        projection = cam.matrix[:, :3] / pixels_per_m
        design = np.einsum("kb,ac->kabc", basis, projection).reshape(knots, 2, 12)
        lhs += np.einsum("nk,kai,kaj->nij", weight, design, design, optimize=True)
        rhs += np.einsum(
            "nk,kai,nka->ni", weight, design, delta / pixels_per_m, optimize=True
        )
        observations[name] = float(np.mean(np.linalg.norm(shift[boundary], axis=1)))
    controls = np.linalg.solve(lhs, rhs[..., None])[..., 0].reshape(count, 4, 3)
    neighbors = cKDTree(points[:, 0]).query(points[:, 0], k=min(4, count))[1]
    controls = 0.85 * controls + 0.15 * controls[neighbors].mean(1)
    trial = (points + np.einsum("kb,nbd->nkd", basis, controls)).astype(points.dtype)
    contacts = project_native_step(
        trial,
        points,
        data["Guides_radius"],
        data["Guides_host"],
        native,
        clearance_probe(),
    )
    result = dict(data, Guides=trial)
    certify(result, rest, repair=False, groups=("Guides",))
    return result, {
        "mean_contour_residual_px": observations,
        "contacted_guides": contacts,
        "max_station_shift_mm": float(
            np.linalg.norm(trial - points, axis=2).max() * 1000
        ),
    }
