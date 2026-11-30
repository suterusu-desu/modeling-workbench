"""Calibrate native LOD0 rest geometry, eye pivots and blink correctives before serialization."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .calibration import Performer
from .groom import smooth, unit
from .performance import eye_axis
from .runtime import Runtime


def fair(delta, tris, passes):
    edges = np.unique(
        np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1),
        axis=0,
    )
    src, dst = np.vstack([edges, edges[:, ::-1]]).T
    count = np.maximum(np.bincount(dst, minlength=len(delta)), 1)[:, None]
    for _ in range(passes):
        total = np.zeros_like(delta)
        np.add.at(total, dst, delta[src])
        delta = 0.5 * (delta + total / count)
    return delta


def project(head, tri, eyes, lip, source, faces, *, tree=None):
    from mathutils.bvhtree import BVHTree

    if tree is None:
        tree = BVHTree.FromPolygons(source.tolist(), faces.tolist(), all_triangles=True)
    xyz = head.copy()
    normals = np.zeros_like(head)
    a, b, c = head[tri].transpose(1, 0, 2)
    for idx in tri.T:
        np.add.at(normals, idx, np.cross(b - a, c - a))
    normals = unit(normals)
    weight = smooth((head[:, 2] - (source[:, 2].min() + 0.008)) / 0.016)
    # Hold the entire dynamic socket, lip aperture and its internal lining.
    for eye in eyes:
        center = eye.mean(0)
        radius = np.ptp(eye[:, 1]) / 2
        distance = np.linalg.norm(head - center, axis=1) / radius
        superior = smooth(((head[:, 2] - center[2]) / radius - 0.97) / 0.55)
        weight *= smooth((distance - 1.35 + 0.25 * superior) / (0.63 - 0.25 * superior))
    center = np.median(lip, axis=0)
    axes = np.maximum(np.ptp(lip, axis=0) / 2, [0.012, 0.012, 0.004])
    weight *= smooth(
        (np.linalg.norm((head - center) / (axes + [0.013, 0.004, 0.003]), axis=1) - 1)
        / 0.75
    )
    for _ in range(5):
        hits = [tree.find_nearest(p) for p in xyz]
        dest = np.array([h[0] for h in hits])
        match = np.einsum("ij,ij->i", normals, np.asarray([h[1] for h in hits]))
        diff = dest - xyz
        confidence = smooth((match + 0.05) / 0.55) * smooth(
            (0.018 - np.linalg.norm(diff, axis=1)) / 0.006
        )
        step = fair((confidence[:, None] * diff), tri, 4)
        proposed = xyz - head + step * 0.85
        length = np.linalg.norm(proposed, axis=1)
        xyz = (
            head
            + proposed
            * (weight * np.minimum(1, 0.011 / np.maximum(length, 1e-12)))[:, None]
        )
    from .pinna import register

    face_centers = source[faces[::8]].mean(1)
    xyz = register(head, xyz, tree, face_centers, [eye.mean(0) for eye in eyes])
    delta = xyz - head
    # Stop the facial sculpt at the measured chin; neck/collar assembly is separate.
    chin_z = np.min(lip, axis=0)[2] - 0.052
    cutoff = smooth((head[:, 2] - chin_z + 0.001) / 0.018)
    return delta * cutoff[:, None], weight * cutoff


def hood_relief(head, tri, eyes, source, faces, *, donor=None):
    """Match visible supratarsal depth to the cage, keeping the convex globe clearance."""
    from mathutils.bvhtree import BVHTree

    if donor is None:
        donor = BVHTree.FromPolygons(source.tolist(), faces.tolist(), all_triangles=True)
    skin = BVHTree.FromPolygons(head.tolist(), tri.tolist(), all_triangles=True)
    shift = np.zeros_like(head)
    weights = np.zeros(len(head))
    for eye in eyes:
        center = eye.mean(0)
        radius = np.ptp(eye[:, 1]) / 2
        local = (head - center) / radius
        support = (
            smooth((local[:, 2] - 0.22) / 0.25)
            * smooth((1.5 - local[:, 2]) / 0.4)
            * smooth((1.48 - abs(local[:, 1])) / 0.40)
            * smooth((local[:, 0] - 0.28) / 0.32)
        )
        for i in np.flatnonzero(support):
            x, y, z = head[i]
            origin = (1, y, z)
            front = skin.ray_cast(origin, (-1, 0, 0))[0]
            target = donor.ray_cast(origin, (-1, 0, 0))[0]
            if front is None or target is None or abs(front.x - x) > 0.00024:
                continue
            # Preserve the clearance of the anterior dome and reject wrong-surface hits.
            if abs(target.x - x) > 0.006:
                continue
            shell = max(0.0, 1 - local[i, 1] ** 2 - local[i, 2] ** 2)
            limit = center[0] + radius * np.sqrt(shell) + 0.0005 if shell else -1.0
            shift[i, 0] = max(np.clip(target.x - x, -0.003, 0.003), min(0, limit - x))
            weights[i] = support[i]
    return fair(shift, tri, 2) * weights[:, None]


def straight(points, surface):
    # The posterior-sclera sample changes with head-space x. Refit after each
    # rotation, using doubles to retain sub-degree corrections near identity.
    xyz = np.asarray(points, dtype=np.float64).copy()
    center = xyz.mean(0)
    for _ in range(8):
        angles = np.radians(eye_axis(xyz, surface))
        if np.max(np.abs(angles)) < np.deg2rad(0.003):
            break
        axis = np.r_[1.0, np.tan(angles)]
        axis /= np.linalg.norm(axis)
        cross = np.cross(axis, [1.0, 0.0, 0.0])
        x, y, z = cross
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = np.eye(3) + skew + skew @ skew / (1 + axis[0])
        xyz = (xyz - center) @ rotation.T + center
    if np.max(np.abs(eye_axis(xyz, surface))) >= 0.02:
        raise ValueError("Unable to align the neutral pupil and posterior globe")
    return xyz


def write_native(path, reader, vertices, translations, targets, gains, advance=0.0):
    import dna

    stream = dna.FileStream(
        str(path), dna.FileStream.AccessMode_Write, dna.FileStream.OpenMode_Binary
    )
    writer = dna.BinaryStreamWriter(stream)
    writer.setFrom(reader)
    for index, points in vertices.items():
        writer.setVertexPositions(index, points.tolist())
    for group in range(reader.getJointGroupCount()):
        columns = reader.getJointGroupInputIndices(group)
        if not any(c in gains for c in columns):
            continue
        values = np.array(reader.getJointGroupValues(group)).reshape(-1, len(columns))
        values *= np.array([gains.get(c, 1.0) for c in columns])
        writer.setJointGroupValues(group, values.ravel().tolist())
    writer.setNeutralJointTranslations(translations.tolist())
    for mesh, target, channel, indices, delta in targets:
        writer.setBlendShapeChannelIndex(mesh, target, channel)
        writer.setBlendShapeTargetVertexIndices(mesh, target, indices.tolist())
        writer.setBlendShapeTargetDeltas(mesh, target, delta.tolist())
    from .blink_response import install

    install(writer, reader, advance)
    writer.write()
    if not dna.Status.isOk():
        raise ValueError(dna.Status.get().message)
    del writer
    stream.close()


def motion_check(bindings, source, candidate, root):
    """Trace corresponding upper-margin material points throughout native closure."""
    from mathutils.bvhtree import BVHTree

    from ..layer_review import contact_pairs
    from .calibration import NativePerformer
    from .performance import FPS, performance

    root = Path(root)
    a, b = [NativePerformer(bindings, path, root) for path in (source, candidate)]
    neutral = a.evaluate({})[0]
    tri = a.tri["head"]
    skin = BVHTree.FromPolygons(
        neutral["head"].tolist(), tri.tolist(), all_triangles=True
    )
    points = []
    for role in ("eyeLeft", "eyeRight"):
        eye = neutral[role]
        center = eye.mean(0)
        radius = np.ptp(eye[:, 1]) / 2
        globe = BVHTree.FromPolygons(
            eye.tolist(), a.tri[role].tolist(), all_triangles=True
        )
        for y in center[1] + np.linspace(-0.78, 0.78, 13) * radius:
            exposed = False
            for z in center[2] + np.linspace(-0.40, 0.85, 240) * radius:
                hit, _, idx, ds = skin.ray_cast((1, y, z), (-1, 0, 0))
                dg = globe.ray_cast((1, y, z), (-1, 0, 0))[3]
                if dg is not None and (ds is None or dg < ds):
                    exposed = True
                elif exposed and hit is not None:
                    vertices = tri[idx]
                    va, vb, vc = neutral["head"][vertices]
                    uv = np.linalg.lstsq(
                        np.stack([vb - va, vc - va], axis=1),
                        np.asarray(hit) - va,
                        rcond=None,
                    )[0]
                    points.append((vertices, [1 - uv.sum(), *uv]))
                    break
    if len(points) < 12:
        raise ValueError("Insufficient bilateral visible upper margin")
    ids = np.array([t for t, _ in points])
    weights = np.array([w for _, w in points])
    path_errors = []
    for amount in np.linspace(0, 1, 11):
        raw = {"CTRL_expressions.eyeBlink" + side: float(amount) for side in "LR"}
        delta = b.evaluate(raw)[0]["head"] - a.evaluate(raw)[0]["head"]
        path_errors.append(
            float(
                1000
                * np.linalg.norm(
                    np.einsum("ij,ijk->ik", weights, delta[ids]), axis=1
                ).max()
            )
        )
    speech = json.loads((root / "speech.json").read_text())
    lip_center = np.median(
        np.asarray(json.loads((root / "anatomy.json").read_text())["lips"]), axis=0
    )
    contacts = {}
    for label, frame in (("neutral", None), ("speech", 277), ("wince", 334)):
        inputs = ({}, {}) if frame is None else performance(frame / FPS, FPS, speech)
        row = {}
        for key, performer in (("previous", a), ("current", b)):
            posed = performer.evaluate(*inputs)[0]["head"]
            pairs = contact_pairs(posed, tri)
            # Select anatomical triangles in bind space, independent of neck motion.
            support = np.all(
                abs(neutral["head"][tri].mean(1) - lip_center) < [0.033, 0.042, 0.02],
                axis=1,
            )
            row[key] = int(support[pairs].all(1).sum())
        contacts[label] = row
    receipt = {
        "margin_samples": len(points),
        "blink_fraction": np.linspace(0, 1, 11).tolist(),
        "max_margin_path_difference_mm": path_errors,
        "labial_skin_contact_pairs": contacts,
    }
    (root / "motion-check.json").write_text(json.dumps(receipt, indent=2))


def performance_contacts(bindings, source, candidate, root):
    """Compare individual labial triangle pairs in corresponding dialogue frames."""
    from ..layer_review import contact_pairs
    from .calibration import NativePerformer
    from .lid_contacts import visible_contacts
    from .performance import COUNT, FPS, performance

    root = Path(root)
    parent, current = [
        NativePerformer(bindings, path, root) for path in (source, candidate)
    ]
    speech = json.loads((root / "speech.json").read_text())
    center = np.median(json.loads((root / "anatomy.json").read_text())["lips"], axis=0)
    triangles = parent.tri["head"]
    lip = np.all(
        np.abs(parent.rest["head"][triangles].mean(1) - center) < [0.033, 0.042, 0.020],
        axis=1,
    )
    vertices, local = np.unique(triangles[lip], return_inverse=True)
    local = local.reshape(-1, 3)
    full_indices = np.flatnonzero(lip)
    directions = {"front": (1, 0, 0), "three-quarter": (2**-0.5, 2**-0.5, 0)}
    rows = []
    for index in range(COUNT):
        controls, neck = performance(index / FPS, FPS, speech)
        pairs = []
        for performer in (parent, current):
            head = performer.evaluate(controls, neck)[0]["head"]
            pairs.append({tuple(pair) for pair in contact_pairs(head[vertices], local)})
        previous, new = pairs
        differences = np.asarray(sorted(new - previous), dtype=int).reshape(-1, 2)
        visible, unknown = visible_contacts(
            head, triangles, full_indices[differences], directions
        )
        rows.append(
            {
                "frame": index,
                "previous": len(previous),
                "current": len(new),
                "introduced": len(new - previous),
                "visible_introduced": visible,
                "unresolved": unknown,
                "resolved": len(previous - new),
            }
        )
    report = {
        "frames": COUNT,
        "frames_with_new_pairs": sum(row["introduced"] > 0 for row in rows),
        "frames_with_new_visible": {
            view: sum(row["visible_introduced"][view] > 0 for row in rows)
            for view in directions
        },
        "peak_visible": {
            view: max(rows, key=lambda row: row["visible_introduced"][view])["frame"]
            for view in directions
        },
        "unresolved": sum(row["unresolved"] for row in rows),
        "largest_increase": max(row["current"] - row["previous"] for row in rows),
        "worst_introduced": max(rows, key=lambda row: row["introduced"]),
        "records": rows,
    }
    (root / "dialogue-contacts.json").write_text(json.dumps(report, indent=2))


def bake_local(bindings, source, root):
    """Bake only the measured hood and labial rest field, cancelling the hood edit at full blink."""
    from .calibration import NativePerformer
    from .canonical import export_neutral_surface
    from .measure import poses

    root = Path(root)
    p = NativePerformer(bindings, source, root)
    rt, surf = p.rt, p.parts["head"]
    mesh = next(
        i
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i) == surf.name
    )
    reg = json.loads((root / "lookdev/registration.json").read_text())
    handles = [
        np.array(json.loads((root / name).read_text())["landmarks"])
        for name in ("inspect-ue.json", "sculpt-ue.json")
    ]
    applied = 0.01 * (handles[1] - handles[0])[:, [1, 0, 2]] @ np.array(reg["rotation"])
    edits = json.loads((root / "lid-sculpt.json").read_text())
    ids = [e["index"] for e in edits]
    requested = np.array([e["depth_mm"] for e in edits])
    actual = 1000 * applied[ids, 0]
    if not np.isfinite(actual).all() or np.dot(actual, requested) <= 0:
        raise ValueError(
            f"UE crease sculpt differs from the measured request: {actual}"
        )
    with np.load(root / "rest-fit.npz") as field:
        fold = field["fold"].copy()
        delta = field["delta"] - fold
    # Transfer the achieved depth on each side across its cage-constrained fold.
    points = p.rest["head"]
    for side in ("L", "R"):
        mask = points[:, 1] > 0 if side == "L" else points[:, 1] < 0
        local = (handles[0][ids, 0] > 0) if side == "L" else (handles[0][ids, 0] < 0)
        requested_depth = np.dot(requested[local], requested[local])
        if requested_depth == 0:
            raise ValueError(f"Missing measured crease depth on side {side}")
        ratio = np.dot(actual[local], requested[local]) / requested_depth
        ue_step = fold[mask] * np.clip(ratio, 0, 1)
        # Complete the depth residual against the registered cage after the native
        # landmark solver distributes its edit over adjacent control points.
        fold[mask] = (
            ue_step
            + fair(fold - fold * np.clip(ratio, 0, 1), p.tri["head"], 1)[mask]
            * np.any(fold[mask] != 0, axis=1)[:, None]
        )
    inverse = np.linalg.inv(p.basis)
    from ..layer_review import contact_pairs
    from .performance import FPS, performance

    speech = json.loads((root / "speech.json").read_text())
    center = np.median(json.loads((root / "anatomy.json").read_text())["lips"], axis=0)
    facial = p.tri["head"]
    mouth_tri = facial[
        (np.abs(points[facial].mean(1) - center) < [0.033, 0.042, 0.020]).all(1)
    ]
    poses_to_check = [
        ({}, {}),
        ({"CTRL_expressions.jawOpen": 0.45}, {}),
        performance(277 / FPS, FPS, speech),
        performance(334 / FPS, FPS, speech),
    ]
    rest = surf.rest
    counts = [
        len(contact_pairs(p.evaluate(*inputs)[0]["head"], mouth_tri))
        for inputs in poses_to_check
    ]
    choices = []
    for fullness in (1.0, 0.75, 0.5, 0.25, 0.0):
        trial = delta.copy()
        trial[:, 0] *= fullness
        try:
            surf.rest = rest + trial @ inverse
            measured = [
                len(contact_pairs(p.evaluate(*inputs)[0]["head"], mouth_tri))
                for inputs in poses_to_check
            ]
        finally:
            surf.rest = rest
        excess = sum(max(0, n - old) for n, old in zip(measured, counts, strict=True))
        choices.append((excess, -fullness, measured))
        if excess == 0:
            break
    excess, negative_gain, measured = min(choices)
    if excess:
        raise ValueError(
            f"Lip rest calibration added {excess} contact pairs across the qualification poses"
        )
    delta[:, 0] *= -negative_gain
    vertices = {mesh: surf.rest + (delta + fold) @ inverse}
    targets = []
    for target, (channel, indices, values) in enumerate(surf.correctives):
        name = rt.reader.getBlendShapeChannelName(channel)
        if name not in ("eye_blink_L", "eye_blink_R"):
            continue
        side = name[-1]
        gain = rt.evaluate({"CTRL_expressions.eyeBlink" + side: 1.0})[2][channel]
        if gain <= 0:
            raise ValueError("Missing native blink endpoint")
        change = np.zeros_like(surf.rest)
        change[indices] = values
        mask = points[:, 1] > 0 if side == "L" else points[:, 1] < 0
        change[mask] -= fold[mask] @ inverse / gain
        keep = np.flatnonzero(np.any(change != 0, axis=1))
        targets.append((mesh, target, channel, keep, change[keep]))
    if len(targets) != 2:
        raise ValueError("Expected bilateral head blink targets")
    output = root / json.loads((root / "case.json").read_text())["dna_name"]
    pending = output.with_suffix(".pending.dna")
    write_native(pending, rt.reader, vertices, rt.neutral[:, :3], targets, {})
    pending.replace(output)
    performer = NativePerformer(bindings, output, root)
    poses(bindings, output, root, performer=performer)
    export_neutral_surface(
        bindings, output, root / "poses/neutral.npz", root / "rest.npz"
    )
    (root / "local-bake.json").write_text(
        json.dumps(
            {
                "dna_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "source_dna_sha256": hashlib.sha256(
                    Path(source).read_bytes()
                ).hexdigest(),
                "ue_fold_depth_mm": actual.tolist(),
                "blink_targets": len(targets),
                "fullness_gain": -negative_gain,
                "lip_pairs_before": counts,
                "lip_pairs_after": measured,
                "max_rest_mm": float(1000 * np.linalg.norm(fold + delta, axis=1).max()),
            },
            indent=2,
        )
    )


def bake(bindings, dna_path, showcase, archive, output):
    output = Path(output)
    base = Performer(bindings, dna_path, showcase)
    reader = base.rt.reader
    neutral = base.evaluate({})[0]
    for role in ("eyeLeft", "eyeRight"):
        neutral[role] = straight(neutral[role], base.parts[role])
    from .groom import trim
    from .smoke import _mesh

    lashes = _mesh(base.parts["eyelashes"], base.rt, output.parent)
    trim_cards = trim(
        lashes,
        neutral["eyelashes"],
        neutral["head"],
        base.tri["head"],
        separate_roots=True,
    )
    neutral["eyelashes"] = trim_cards(neutral["eyelashes"])
    gains = {base.rt.index[k]: v for k, v in base.cal.get("gaze_gains", {}).items()}
    old_head = neutral["head"].copy()
    frame = np.asarray(
        json.loads((output.parent / "input/export.json").read_text())["frame"]
    )
    with np.load(archive) as ref:
        source = ref["source"] @ frame[:3, :3].T + frame[:3, 3]
        observed = ref["observed"]
    guide = json.loads((output.parent / "anatomy.json").read_text())
    delta, weight = project(
        old_head,
        base.tri["head"],
        [neutral[n] for n in ("eyeLeft", "eyeRight")],
        guide["lips"],
        source,
        observed,
    )
    neutral["head"] += delta
    if base.cal.get("portrait_registration"):
        # The closed corrective below targets the original posed dome; this
        # neutral crease transfer vanishes at closure.
        neutral["head"] += hood_relief(
            neutral["head"],
            base.tri["head"],
            [neutral[k] for k in ("eyeLeft", "eyeRight")],
            source,
            observed,
        )
    inverse_basis = np.linalg.inv(base.basis)
    indices = {
        reader.getMeshName(i).split("_")[0]: i for i in reader.getMeshIndicesForLOD(0)
    }
    vertices = {
        i: (neutral[k] - base.origin) @ inverse_basis for k, i in indices.items()
    }
    rt = base.rt
    bind = rt.global_joints(rt.evaluate({})[0])
    translations = rt.neutral[:, :3].copy()
    # Relocate both pivot origins with their globes. Joint translations are parent-local.
    for side, role in [("L", "eyeLeft"), ("R", "eyeRight")]:
        i = next(
            i
            for i in range(len(bind))
            if reader.getJointName(i) == "FACIAL_" + side + "_Eye"
        )
        shift = (neutral[role].mean(0) - base.rest[role].mean(0)) @ inverse_basis
        translations[i] += np.linalg.solve(bind[rt.parents[i], :3, :3], shift)
    intermediate = output.with_suffix(".neutral-building.dna")
    pending = output.with_suffix(".building.dna")
    try:
        write_native(intermediate, reader, vertices, translations, [], gains)
        rig = Runtime(bindings, intermediate)
        inv = np.linalg.inv(rig.global_joints(rig.evaluate({})[0]))
        targets = []
        extra = {i: reader.getBlendShapeTargetCount(i) for i in indices.values()}
        for side in ("L", "R"):
            raw = {"CTRL_expressions.eyeBlink" + side: 1.0}
            # Use the measured relaxed endpoint, approaching the earliest complete seal.
            desired = base.evaluate(raw)[0]
            from .lash_cards import separate

            lash = base.parts["eyelashes"]
            from ..layer_review import tessellate

            lash_tri = tessellate(lash.rest, np.asarray(lash.faces, dtype=object))[0]
            desired["eyelashes"] = separate(
                trim_cards(desired["eyelashes"]),
                lash,
                lash_tri,
                desired["head"],
                base.tri["head"],
                desired["eyeLeft" if side == "L" else "eyeRight"],
            )
            out = rig.evaluate(raw)
            poses = rig.global_joints(out[0]) @ inv
            channel = next(
                i
                for i in range(len(out[2]))
                if reader.getBlendShapeChannelName(i) == "eye_blink_" + side
            )
            for role in ("head", "eyeEdge", "eyelashes", "eyeshell", "cartilage"):
                i = indices[role]
                surf = base.parts[role]
                rest = surf.rest
                surf.rest = vertices[i]
                current = surf.deform(poses, out[2]) @ base.basis + base.origin
                surf.rest = rest
                goal = desired[role] + (delta if role == "head" else 0)
                center = neutral["eyeLeft" if side == "L" else "eyeRight"].mean(0)
                radius = (
                    np.ptp(neutral["eyeLeft" if side == "L" else "eyeRight"][:, 1]) / 2
                )
                local = smooth(
                    (2.4 - np.linalg.norm(current - center, axis=1) / radius) / 0.5
                )
                residual = ((goal - current) * local[:, None]) @ inverse_basis
                # Invert each vertex's weighted rotation to store the correction in bind space.
                rotations = np.zeros((len(rest), 3, 3))
                np.add.at(
                    rotations,
                    surf.vertices,
                    surf.weights[:, None, None] * poses[surf.joints, :3, :3],
                )
                valid = (np.linalg.norm(residual, axis=1) > 1e-5) & (
                    np.abs(np.linalg.det(rotations)) > 0.01
                )
                add = np.zeros_like(rest)
                add[valid] = (
                    np.linalg.solve(rotations[valid], residual[valid, :, None])[:, :, 0]
                    / out[2][channel]
                )
                existing = next(
                    (
                        j
                        for j, (idx, _, _) in enumerate(surf.correctives)
                        if idx == channel
                    ),
                    None,
                )
                if existing is None:
                    if not valid.any():
                        continue
                    target = extra[i]
                    extra[i] += 1
                else:
                    target = existing
                    _, ids, values = surf.correctives[target]
                    add[ids] += values
                keep = np.flatnonzero(np.linalg.norm(add, axis=1) > 1e-7)
                targets.append((i, target, channel, keep, add[keep]))
        original = output.with_suffix(".linear-building.dna")
        advance = base.cal.get("half_phase_advance", 0.0)
        write_native(original, reader, vertices, translations, targets, gains)
        try:
            from .blink_response import check

            write_native(
                pending, reader, vertices, translations, targets, gains, advance
            )
            check(bindings, original, pending, advance)
        finally:
            original.unlink(missing_ok=True)
        result = Runtime(bindings, pending)
        if result.expected != rt.expected or result.names != rt.names:
            raise ValueError("Rig channel layout differs after serialization")
        # Reopen from bytes before exposing the output; release Windows stream first.
        del result
        pending.replace(output)
    finally:
        intermediate.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
    receipt = {
        "dna_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "source_dna_sha256": hashlib.sha256(Path(dna_path).read_bytes()).hexdigest(),
        "lod": 0,
        "mesh_count": len(vertices),
        "blink_targets": len(targets),
        "protected_head_vertices": int((weight == 0).sum()),
        "maximum_cage_displacement_mm": float(
            1000 * np.linalg.norm(delta, axis=1).max()
        ),
        "input_registration": str(archive),
    }
    (
        output.parent
        / ("probe-bake.json" if output.name == "probe.dna" else "bake.json")
    ).write_text(json.dumps(receipt, indent=2))
