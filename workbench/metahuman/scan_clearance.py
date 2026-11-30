"""Serialize rest and full-blink lid clearance against each posed DNA globe."""

import json
from pathlib import Path

import numpy as np

from .calibration import NativePerformer
from .dna_bake import write_native


def socket_chart(surface, head, eye):
    """Find the small eye-pocket UV island by connectivity and proximity to this globe."""
    from collections import defaultdict

    uv, corners = np.unique(np.round(surface.uv, 6), axis=0, return_inverse=True)
    edges = defaultdict(set)
    vertices = np.empty(len(uv), int)
    cursor = 0
    for face in surface.faces:
        ids = corners[cursor : cursor + len(face)]
        vertices[ids] = face
        cursor += len(face)
        for i, j in zip(ids, np.roll(ids, -1)):
            edges[i].add(j)
            edges[j].add(i)
    remaining = set(edges)
    while remaining:
        stack = [remaining.pop()]
        component = set(stack)
        while stack:
            adjacent = edges[stack.pop()] & remaining
            remaining.difference_update(adjacent)
            component.update(adjacent)
            stack.extend(adjacent)
        ix = np.array(sorted(component))
        radius = np.max(np.linalg.norm(eye - eye.mean(0), axis=1))
        if (
            len(ix) < 5
            or np.max(np.linalg.norm(head[vertices[ix]] - eye.mean(0), axis=1))
            > radius * 1.65
        ):
            continue
        boundary_edges = {}
        cursor = 0
        for face in surface.faces:
            ids = corners[cursor : cursor + len(face)]
            cursor += len(face)
            if ids[0] in component:
                for i, j in zip(ids, np.roll(ids, -1)):
                    edge = tuple(sorted((i, j)))
                    boundary_edges[edge] = boundary_edges.get(edge, 0) + 1
        boundary = np.array([k for k, count in boundary_edges.items() if count == 1])
        return uv, vertices, ix, boundary
    raise ValueError("Could not identify a separate native eye-pocket chart")


def conform_socket(points, center, radius, chart):
    uv, vertices, ids, boundary = chart
    perimeter = np.unique(boundary)
    origin = uv[perimeter].mean(0)
    a, b = uv[boundary[:, 0]] - origin, uv[boundary[:, 1]] - origin
    edge = b - a
    cross = lambda x, y: x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    for i in np.setdiff1d(ids, perimeter):
        ray = uv[i] - origin
        if np.linalg.norm(ray) < 1e-7:
            points[vertices[i]] = center + [-radius - 0.001, 0, 0]
            continue
        den = cross(ray, edge)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cross(a, edge) / den
            u = cross(a, ray) / den
        hits = np.flatnonzero((t > 0.98) & (u >= -0.0001) & (u <= 1.0001))
        if not len(hits):
            raise ValueError("Eye-pocket UV boundary is not star shaped")
        j = hits[np.argmin(t[hits])]
        v0, v1 = vertices[boundary[j]]
        local = (1 - u[j]) * points[v0] + u[j] * points[v1] - center
        angle = np.arccos(np.clip(-local[0] / np.linalg.norm(local), -1, 1)) / t[j]
        yz = local[1:] / max(1e-8, np.linalg.norm(local[1:]))
        points[vertices[i]] = (
            center + (radius + 0.0013) * np.r_[-np.cos(angle), np.sin(angle) * yz]
        )


def separate(points, triangles, eye, globe_tri, chart=None):
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import closest_point_on_tri

    tree = BVHTree.FromPolygons(eye.tolist(), globe_tri.tolist(), all_triangles=True)
    center = (eye.min(0) + eye.max(0)) / 2
    radius = np.linalg.norm(eye - center, axis=1).max()
    fixed = points.copy()
    # MH's blind socket cap occupies the globe centre. Its interior return must
    # pass behind the globe. Projecting that cap forward would cover the iris.
    if chart is not None:
        conform_socket(fixed, center, radius, chart)
    for step in range(32):
        skin = BVHTree.FromPolygons(
            fixed.tolist(), triangles.tolist(), all_triangles=True
        )
        contacts = np.array(skin.overlap(tree), int).reshape(-1, 2)
        if not len(contacts):
            return fixed
        # On the first iteration move interior vertices as well as intersecting
        # triangles. An untouched vertex behind the globe would pull its neighbors back in.
        rays = fixed - center
        length = np.linalg.norm(rays, axis=1)
        if step == 0:
            selected = np.flatnonzero((length < radius * 1.08) & (length > 1e-7))
        else:
            # A sparse interior triangle can chord through the globe even when
            # every vertex is outside. Separate its support plane from the
            # actual convex globe, accumulating the strongest vertex constraint.
            correction = np.zeros_like(fixed)
            for face in np.unique(contacts[:, 0]):
                ids = triangles[face]
                closest = np.asarray(closest_point_on_tri(center, *fixed[ids])) - center
                axis = closest / max(1e-10, np.linalg.norm(closest))
                support = np.max((eye - center) @ axis) + 0.00012
                lift = np.clip(support - (fixed[ids] - center) @ axis, 0, 0.0015)
                update = lift > np.linalg.norm(correction[ids], axis=1)
                correction[ids[update]] = lift[update, None] * axis
            fixed += correction
            continue
        for i in selected:
            direction = rays[i] / max(length[i], 1e-10)
            hit = tree.ray_cast(center + direction * (radius * 2), -direction)[0]
            if hit is None:
                continue
            # Reserve a chord allowance for the actual intersecting triangle.
            # The neutral and closed posing margins use the same meter units.
            depth = (
                np.linalg.norm(np.asarray(hit) - center)
                + (0.00020 + 0.00032 * step)
                - length[i]
            )
            if depth > 0:
                fixed[i] += direction * depth
    raise ValueError("Unable to separate native eye pocket and posed globe")


def sweep(root):
    """Fit the inner socket envelope over the sampled closure arc in bind space."""
    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    path = root / "veteran_head.dna"
    p = NativePerformer(cfg["bindings"], path, root)
    head = p.parts["head"]
    original = head.rest.copy()
    inverse = np.linalg.inv(p.basis)
    mesh = next(
        i
        for i in p.rt.reader.getMeshIndicesForLOD(0)
        if p.rt.reader.getMeshName(i) == head.name
    )
    for attempt in range(8):
        envelope = np.zeros_like(head.rest)
        for weight in np.linspace(0, 1, 21):
            raw = {f"CTRL_expressions.eyeBlink{side}": weight for side in "LR"}
            geo, values, _ = p.evaluate(raw)
            rotations = None
            for eye in ("eyeLeft", "eyeRight"):
                adjusted = separate(geo["head"], p.tri["head"], geo[eye], p.tri[eye])
                delta = (adjusted - geo["head"]) @ inverse
                moved = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-8)
                if not len(moved):
                    continue
                if rotations is None:
                    transforms = p.rt.global_joints(values[0]) @ p.inverse
                    rotations = np.zeros((len(head.rest), 3, 3))
                    np.add.at(
                        rotations,
                        head.vertices,
                        head.weights[:, None, None] * transforms[head.joints, :3, :3],
                    )
                rest_delta = np.linalg.solve(rotations[moved], delta[moved, :, None])[
                    :, :, 0
                ]
                use = np.linalg.norm(rest_delta, axis=1) > np.linalg.norm(
                    envelope[moved], axis=1
                )
                envelope[moved[use]] = rest_delta[use]
        if not np.any(envelope):
            break
        head.rest = head.rest + envelope
    else:
        raise ValueError("Native blink sweep failed to clear the eye globes")
    pending = path.with_suffix(".pending.dna")
    write_native(pending, p.rt.reader, {mesh: head.rest}, p.rt.neutral[:, :3], [], {})
    pending.replace(path)
    extent = 1000 * np.linalg.norm((head.rest - original) @ p.basis, axis=1)
    (root / "blink-envelope.json").write_text(
        json.dumps(
            dict(
                weights=21,
                passes=attempt,
                corrected_vertices=int((extent > 0).sum()),
                max_rest_adjustment_mm=float(extent.max()),
            ),
            indent=2,
        )
    )


def fit_lining(points, triangles, globe, globe_tri, chart):
    """Keep the blind eye-pocket lining behind the posed external lid surface."""
    from mathutils.bvhtree import BVHTree

    _, vertex, island, boundary = chart
    lining = np.all(np.isin(triangles, vertex[island]), axis=1)
    mobile = np.isin(
        np.arange(len(points)), vertex[np.setdiff1d(island, np.unique(boundary))]
    )
    exterior = BVHTree.FromPolygons(
        points.tolist(), triangles[~lining].tolist(), all_triangles=True
    )
    segments = triangles[lining]
    result = points.copy()
    subdivisions = 8
    bary = (
        np.array(
            [
                (a, b, subdivisions - a - b)
                for a in range(subdivisions + 1)
                for b in range(subdivisions + 1 - a)
            ]
        )
        / subdivisions
    )
    front = globe[:, 0].mean()
    eye_tree = BVHTree.FromPolygons(
        globe.tolist(), globe_tri.tolist(), all_triangles=True
    )
    limit = np.maximum(points[:, 0] - 0.0018, front)
    for i in np.flatnonzero(mobile & (points[:, 0] > front)):
        hit = eye_tree.ray_cast((0.5, *points[i, 1:]), (-1, 0, 0))[0]
        if hit is not None:
            limit[i] = max(limit[i], hit.x + 0.00022)
    for _ in range(12):
        shift = np.zeros(len(points))
        for ijk in segments:
            if not mobile[ijk].any() or result[ijk, 0].max() < front:
                continue
            for weights, (x, y, z) in zip(bary, bary @ result[ijk]):
                hit, normal, _, _ = exterior.ray_cast((0.5, y, z), (-1, 0, 0))
                if hit is None or normal.x < 0.05 or hit.x < front:
                    continue
                violation = x - hit.x + 0.00027
                if violation <= 0.000015:
                    continue
                coeff = weights * mobile[ijk]
                if coeff.max() > 0.01:
                    shift[ijk] = np.maximum(
                        shift[ijk],
                        np.minimum(
                            0.0018, violation * coeff / max(0.01, coeff @ coeff)
                        ),
                    )
        if not np.any(shift):
            break
        moved = result.copy()
        moved[:, 0] -= np.minimum(shift, np.maximum(0, result[:, 0] - limit))
        if np.max(np.abs(result - moved)) < 0.00001:
            break
        candidate = separate(moved, triangles, globe, globe_tri)
        if np.max(np.linalg.norm(candidate - points, axis=1)) > 0.002:
            break
        result = candidate
    return result


def seat_lash_cards(performer, rest, curves):
    """Seat the authored atlas strips at their tarsal roots, preserving their curl."""
    import bmesh
    from mathutils.bvhtree import BVHTree
    from ..face_mask import components
    from .smoke import _mesh

    skin = BVHTree.FromPolygons(
        rest.tolist(), performer.tri["head"].tolist(), all_triangles=True
    )
    surface = performer.parts["eyelashes"]
    points = performer.rest["eyelashes"]
    uv = np.zeros((len(points), 2))
    uv[np.concatenate(surface.faces)] = surface.uv
    mesh = bmesh.new()
    mesh.from_mesh(_mesh(surface, performer.rt, performer.root / "lookdev").data)
    seated = points.copy()
    visible_rims = {}
    for side, eye in (("l", "eyeLeft"), ("r", "eyeRight")):
        globe = BVHTree.FromPolygons(
            performer.rest[eye].tolist(),
            performer.tri[eye].tolist(),
            all_triangles=True,
        )
        upper, lower = [
            curves["crv_eyelid_" + name + "_" + side] for name in ("upper", "lower")
        ]
        samples = []
        for y in np.linspace(upper[:, 1].min(), upper[:, 1].max(), 81):
            visible = []
            for z in np.linspace(
                lower[:, 2].min() - 0.001, upper[:, 2].max() + 0.001, 128
            ):
                origin = (0.5, y, z)
                b = globe.ray_cast(origin, (-1, 0, 0))[3]
                if b is not None:
                    a = skin.ray_cast(origin, (-1, 0, 0))[3]
                    if a is None or b < a:
                        visible.append(z)
            if visible:
                samples.append((y, max(visible), min(visible)))
        visible_rims[side] = np.array(samples)
    for faces in components(mesh.faces):
        idx = np.array(sorted({v.index for f in faces for v in f.verts}))
        # The upper UV row is the scalpward end on the native lash atlas.
        base = idx[uv[idx, 1] >= np.max(uv[idx, 1]) - 1e-5]
        anchor = points[base].mean(0)
        side = min(
            ("l", "r"),
            key=lambda s: abs(anchor[1] - curves["crv_iris_" + s][:, 1].mean()),
        )
        rims = [
            curves["crv_eyelid_" + margin + "_" + side] for margin in ("upper", "lower")
        ]
        heights = [
            np.interp(anchor[1], r[np.argsort(r[:, 1]), 1], r[np.argsort(r[:, 1]), 2])
            for r in rims
        ]
        upper = abs(anchor[2] - heights[0]) < abs(anchor[2] - heights[1])
        z = heights[0 if upper else 1] + (0.00024 if upper else -0.00024)
        border = visible_rims[side]
        if len(border) and border[0, 0] <= anchor[1] <= border[-1, 0]:
            z = np.interp(anchor[1], border[:, 0], border[:, 1 if upper else 2]) + (
                0.00023 if upper else -0.00023
            )
        hit = skin.ray_cast((0.5, anchor[1], z), (-1, 0, 0))[0]
        if hit is None or abs(hit.x - anchor[0]) > 0.007:
            continue
        target = np.array([hit.x - 0.00015, anchor[1], z])
        # Scale every point about a common root. Independent tip shortening
        # bends adjacent rows of a card in opposing directions.
        seated[idx] = target + (points[idx] - anchor) * (0.62 if upper else 0.41)
    mesh.free()
    return seated


def bake(root):
    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    out = root / "veteran_head.dna"
    initial = root / "conformed-rest.dna"
    p = NativePerformer(cfg["bindings"], initial, root)
    rt, s = p.rt, p.parts["head"]
    inv = np.linalg.inv(p.basis)
    mesh = next(
        i
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i) == s.name
    )
    rest = p.rest["head"].copy()
    charts = {
        eye: socket_chart(s, rest, p.rest[eye]) for eye in ("eyeLeft", "eyeRight")
    }
    for eye in ("eyeLeft", "eyeRight"):
        rest = separate(rest, p.tri["head"], p.rest[eye], p.tri[eye], charts[eye])
    neutral_change = (rest - p.rest["head"]) @ inv
    calibrated = s.rest + neutral_change
    s.rest = calibrated
    targets = []
    evidence = {}
    for side, eye in (("L", "eyeLeft"), ("R", "eyeRight")):
        raw = {"CTRL_expressions.eyeBlinkL": 1, "CTRL_expressions.eyeBlinkR": 1}
        geo, values, _ = p.evaluate(raw)
        goal = separate(geo["head"], p.tri["head"], geo[eye], p.tri[eye])
        goal = fit_lining(goal, p.tri["head"], geo[eye], p.tri[eye], charts[eye])
        delta = (goal - geo["head"]) @ inv
        pose = rt.global_joints(values[0]) @ p.inverse
        rotations = np.zeros((len(delta), 3, 3))
        np.add.at(
            rotations, s.vertices, s.weights[:, None, None] * pose[s.joints, :3, :3]
        )
        target, channel, ids, old = next(
            (j, c, ids, old)
            for j, (c, ids, old) in enumerate(s.correctives)
            if rt.reader.getBlendShapeChannelName(c) == "eye_blink_" + side
        )
        changed = np.linalg.norm(delta, axis=1) > 1e-7
        corrective = np.zeros_like(delta)
        corrective[changed] = (
            np.linalg.solve(rotations[changed], delta[changed, :, None])[:, :, 0]
            / values[2][channel]
        )
        corrective[ids] += old
        keep = np.flatnonzero(np.any(corrective != 0, axis=1))
        targets.append((mesh, target, channel, keep, corrective[keep]))
        evidence[side] = dict(
            corrected_vertices=int(changed.sum()),
            max_closed_mm=float(
                1000 * np.max(np.linalg.norm(goal - geo["head"], axis=1))
            ),
        )
    pending = out.with_suffix(".pending.dna")
    lashes = p.parts["eyelashes"]
    lash_mesh = next(
        i
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i) == lashes.name
    )
    with np.load(root / "scan-landmarks.npz") as curves:
        groom = (seat_lash_cards(p, rest, curves) - p.origin) @ inv
    write_native(
        pending,
        rt.reader,
        {mesh: calibrated, lash_mesh: groom},
        rt.neutral[:, :3],
        targets,
        {},
    )
    pending.replace(out)
    (root / "lid-clearance.json").write_text(json.dumps(evidence, indent=2))
    sweep(root)
    cover_lining(root)


def cover_lining(root):
    """Enforce measured exterior/lining clearance after serializing the blink envelope."""
    from mathutils.bvhtree import BVHTree
    from .dna_bake import fair

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    path = root / "veteran_head.dna"
    p = NativePerformer(cfg["bindings"], path, root)
    rt, s = p.rt, p.parts["head"]
    geo, values, _ = p.evaluate({f"CTRL_expressions.eyeBlink{s}": 1 for s in "LR"})
    tri = p.tri["head"]
    mesh = next(
        i
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i) == s.name
    )
    inverse = np.linalg.inv(p.basis)
    transforms = rt.global_joints(values[0]) @ p.inverse
    rotations = np.zeros((len(s.rest), 3, 3))
    np.add.at(
        rotations, s.vertices, s.weights[:, None, None] * transforms[s.joints, :3, :3]
    )
    targets, report = [], {}
    for side, eye in (("L", "eyeLeft"), ("R", "eyeRight")):
        chart = socket_chart(s, p.rest["head"], p.rest[eye])
        inside = np.all(np.isin(tri, chart[1][chart[2]]), axis=1)
        surface = tri[~inside]
        xyz = geo["head"].copy()
        pocket = BVHTree.FromPolygons(
            xyz.tolist(), tri[inside].tolist(), all_triangles=True
        )
        center = geo[eye].mean(0)
        radius = np.ptp(geo[eye][:, 1]) / 2
        probes = []
        for y in np.arange(center[1] - 1.9 * radius, center[1] + 1.9 * radius, 0.00014):
            for z in np.arange(center[2] - radius, center[2] + 1.45 * radius, 0.00014):
                ray = (0.5, y, z)
                hit = pocket.ray_cast(ray, (-1, 0, 0))[0]
                if hit is not None and hit.x > center[0]:
                    probes.append((ray, hit.x))
        counts = []
        for _ in range(5):
            external = BVHTree.FromPolygons(
                xyz.tolist(), surface.tolist(), all_triangles=True
            )
            gain = np.zeros(len(xyz))
            count = 0
            for ray, x in probes:
                hit, n, face, _ = external.ray_cast(ray, (-1, 0, 0))
                if hit is None or n.x < 0.1 or hit.x < center[0]:
                    continue
                depth = x - hit.x
                if depth >= -0.000035:
                    count += 1
                    ids = surface[face]
                    gain[ids] = np.maximum(gain[ids], depth + 0.00016)
            counts.append(count)
            if not count:
                break
            if gain.max() > 0.0016:
                raise ValueError(
                    f"Socket lining needs anatomical re-registration at {side}"
                )
            amount = np.maximum(gain, fair(gain[:, None], tri, 2)[:, 0])
            xyz[:, 0] += amount
        if counts[-1]:
            raise ValueError(f"Visible socket lining at closure on {side}")
        delta = (xyz - geo["head"]) @ inverse
        moved = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-9)
        target, channel, ids, old = next(
            (i, c, ix, old)
            for i, (c, ix, old) in enumerate(s.correctives)
            if rt.reader.getBlendShapeChannelName(c) == "eye_blink_" + side
        )
        offsets = np.zeros_like(delta)
        offsets[ids] = old
        if len(moved):
            offsets[moved] += (
                np.linalg.solve(rotations[moved], delta[moved, :, None])[:, :, 0]
                / values[2][channel]
            )
        keep = np.flatnonzero(np.any(offsets != 0, axis=1))
        targets.append((mesh, target, channel, keep, offsets[keep]))
        report[side] = dict(
            rays=len(probes),
            visible_before_after=[counts[0], counts[-1]],
            max_mm=float(np.max(xyz[:, 0] - geo["head"][:, 0]) * 1000),
        )
    pending = path.with_suffix(".pending.dna")
    write_native(pending, rt.reader, {}, rt.neutral[:, :3], targets, {})
    pending.replace(path)
    (root / "closed-lining.json").write_text(json.dumps(report, indent=2))
