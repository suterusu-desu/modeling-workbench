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


def project(head, tri, eyes, lip, source, faces):
    from mathutils.bvhtree import BVHTree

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


def hood_relief(head, tri, eyes, source, faces):
    """Match visible supratarsal depth to the cage, keeping the convex globe clearance."""
    from mathutils.bvhtree import BVHTree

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


def bake(bindings, dna_path, showcase, archive, output, portrait_constraints=None):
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
    endpoint_shift = delta
    if portrait_constraints:
        from .portrait_fit import field, orbital_roll

        constraints = json.loads(Path(portrait_constraints).read_text())
        surface = neutral["head"].copy()
        bulk = field(surface, constraints["contour"], constraints["cameras"])
        neutral["head"] += bulk
        for globe_name, fit in constraints.get("orbital_roll", {}).items():
            for role in ("head", "eyeEdge", "eyelashes", "cartilage"):
                neutral[role] += orbital_roll(
                    neutral[role],
                    neutral[globe_name],
                    fit,
                    constraints["cameras"]["front"],
                )
        # Preserve the measured closed dome as the rest-only lid adjustment vanishes.
        endpoint_shift = delta + bulk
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
                goal = desired[role] + (endpoint_shift if role == "head" else 0)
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
    if portrait_constraints:
        receipt["portrait_constraints_sha256"] = hashlib.sha256(
            Path(portrait_constraints).read_bytes()
        ).hexdigest()
        receipt["maximum_portrait_displacement_mm"] = float(
            1000 * np.linalg.norm(neutral["head"] - surface, axis=1).max()
        )
    (
        output.parent
        / ("probe-bake.json" if output.name == "probe.dna" else "bake.json")
    ).write_text(json.dumps(receipt, indent=2))
