"""Inspect and fit native Unreal strand curves in a signed character's metric rest frame."""

from pathlib import Path

import numpy as np


def read_curves(path):
    """Read native FHairDescriptionGroups, including original point radii in UE centimeters."""
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"GUR1":
            raise ValueError("Unknown UE strand stream")

        def array(dtype, width=1):
            count = np.fromfile(stream, "<i4", 1)
            if not len(count) or count[0] < 0:
                raise ValueError("Truncated or negative native array length")
            n = int(count[0])
            a = np.fromfile(stream, dtype, n * width)
            if a.size != n * width:
                raise ValueError("Truncated native array")
            return a if width == 1 else a.reshape(n, width)

        counts = array("<u2")
        positions = array("<f4", 3)
        radius = array("<f4")
        root_uv = array("<f4", 2)
        clumps = array("<i4", 3)
        if (
            counts.sum() != len(positions)
            or len(radius) != len(positions)
            or stream.read(1)
        ):
            raise ValueError("Inconsistent UE curve counts")
    return counts, positions, radius, root_uv, clumps


def resample(path, n=20, limit=None):
    if n < 2:
        raise ValueError("A resampled strand requires at least two points")
    counts, p, r, _, _ = read_curves(path)
    starts = np.cumsum(counts, dtype=np.int64) - counts
    take = np.flatnonzero(counts >= 2)
    if limit and len(take) > limit:
        take = np.sort(np.random.default_rng(562).choice(take, limit, replace=False))
    coords = np.empty((len(take), n, 3), dtype="f4")
    radii = np.empty((len(take), n), dtype="f4")
    for length in np.unique(counts[take]):
        rows = np.flatnonzero(counts[take] == length)
        for batch in np.array_split(rows, max(1, (len(rows) + 899) // 900)):
            v = starts[take[batch], None] + np.arange(length)
            pts = p[v]
            dist = np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=2), axis=1)
            dist = np.concatenate((np.zeros((len(v), 1), dtype="f4"), dist), axis=1)
            at = dist[:, -1:] * np.linspace(0, 1, n, dtype="f4")
            seg = np.minimum(
                np.sum(at[:, :, None] >= dist[:, None, :], axis=2) - 1, length - 2
            )
            line = np.arange(len(batch))[:, None]
            alpha = (at - dist[line, seg]) / np.maximum(
                dist[line, seg + 1] - dist[line, seg], 1e-7
            )
            coords[batch] = pts[line, seg] + alpha[:, :, None] * (
                pts[line, seg + 1] - pts[line, seg]
            )
            rr = r[v]
            radii[batch] = rr[line, seg] + alpha * (rr[line, seg + 1] - rr[line, seg])
    return coords, radii


def library_sheet(folder, refs, output, crops=None):
    """Matched orthographic source strand witnesses, rendered from actual native control points."""
    import cv2
    from PIL import Image, ImageDraw

    folder = Path(folder)
    entries = sorted(
        p for p in folder.iterdir() if p.is_dir() and list(p.glob("*_strands.bin"))
    )
    scale = 7.0
    sheet = Image.new("RGB", (224 * (len(entries) + 1), 430), "#e3e1de")
    for row, img in enumerate(refs):
        ref = Image.open(img).convert("RGB")
        if crops and crops[row]:
            box = np.asarray(crops[row]) * np.asarray([ref.width, ref.height] * 2)
            ref = ref.crop(tuple(np.rint(box).astype(int)))
        ref = ref.resize((204, 204), Image.Resampling.LANCZOS)
        sheet.paste(ref, (0, row * 207))
    for col, entry in enumerate(entries, 1):
        curves = np.concatenate(
            [
                resample(p, n=18, limit=1800)[0]
                for p in sorted(entry.glob("*_strands.bin"))
            ]
        )
        for row, indices in enumerate(((0, 2), (1, 2))):
            mat = np.full((196, 218, 3), 224, np.uint8)
            xy = curves[:, :, list(indices)] * np.array(
                [scale if row == 0 else -scale, -scale]
            )
            center = np.array(
                [0.5 * (xy[:, 0, 0].min() + xy[:, 0, 0].max()), np.min(xy[:, :, 1])]
            )
            xy = xy - center + [109, 8]
            cv2.polylines(mat, list(np.int32(xy)), False, (43, 40, 37), 1, cv2.LINE_AA)
            sheet.paste(Image.fromarray(mat), (224 * col, row * 200))
        ImageDraw.Draw(sheet).text((224 * col + 2, 402), entry.name, fill=(25, 25, 25))
    sheet.save(output)


def signed_target(floor, archetype, output):
    """Recover the actual standing cm frame from signed DNA and retain UE's native LOD0 vertex order."""
    import hashlib
    import json

    from .metahuman.cage_project import rigid
    from .metahuman.runtime import Runtime

    floor = Path(floor)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    case = floor / "case.json"
    config = json.loads((case if case.is_file() else floor / "pass.json").read_text())
    dna = floor / config.get("dna_name", "veteran_head.dna")
    rt = Runtime(config["bindings"], dna)
    d = rt.reader
    samples = np.load(floor / "poses/neutral.npz")
    native = []
    for mesh in d.getMeshIndicesForLOD(0):
        name = d.getMeshName(mesh)
        key = name.split("_lod")[0]
        raw = np.column_stack(
            [getattr(d, "getVertexPosition" + axis + "s")(mesh) for axis in "XYZ"]
        )
        native.append((key, raw @ rt.to_blender))
    head = next(p for k, p in native if k == "head")
    rotation, offset = rigid(samples["head"], head)
    discrepancy = np.linalg.norm(samples["head"] @ rotation + offset - head, axis=1)
    if discrepancy.max() > 0.0001:
        raise ValueError("Signed DNA and replay geography disagree")
    basis = np.eye(3)[:, [1, 0, 2]]
    linear = rotation @ basis * 100
    shift = offset @ basis * 100
    oracle = np.fromfile(archetype, dtype="<f4")[1:].reshape(-1, 3)
    # The UE native LOD0 import description retains DNA's per-vertex order but its
    # mesh sections can have a different order. Recover that permutation by anatomy.

    spans = np.vstack([p for _, p in native])
    if len(oracle) != len(spans):
        raise ValueError("Incompatible archetype vertex count")
    pending = dict(native)
    ordered = []
    start = 0
    limits = {}
    while pending:
        distances = {}
        for k, p in pending.items():
            end = start + len(p)
            if end > len(oracle):
                continue
            ue = samples[k] @ linear + shift
            distances[k] = float(np.linalg.norm(ue - oracle[start:end], axis=1).mean())
        name = min(distances, key=distances.get)
        p = pending.pop(name)
        end = start + len(p)
        points = samples[name] @ linear + shift
        limits[name] = np.quantile(
            np.linalg.norm(points - oracle[start:end], axis=1), [0.5, 0.95, 1]
        ).tolist()
        ordered.append(points)
        start = end
    target = np.vstack(ordered).astype("<f4")
    print("Topology correspondence cm", limits, flush=True)
    if max(v[-1] for v in limits.values()) > 7:
        raise ValueError("UE LOD0 source requires explicit remapping")
    target.tofile(out / "signed-target.f32")
    np.savez(out / "mount.npz", linear=linear, shift=shift)
    report = {
        "dna_sha256": hashlib.sha256(dna.read_bytes()).hexdigest(),
        "vertex_count": len(target),
        "mesh_order": list(limits),
        "signed_replay_rigid_max_mm": float(discrepancy.max() * 1000),
        "archetype_vertex_distance_cm": limits,
    }
    (out / "target.json").write_text(json.dumps(report, indent=2))
    return report


def ease(q):
    a = np.clip(q, 0, 1)
    return a * a * (3 - 2 * a)


def compose_arm(baked, mount, rest, output, main_count=76000, points=20):
    """Use the baked artist curves as the groom. Comb only the local shaft lengths and flow."""
    import json

    from .strand_binding import Surface

    rng = np.random.default_rng(763)
    baked = Path(baked)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    xf = np.load(mount)
    inv = np.linalg.inv(xf["linear"])

    def load(kind):
        datasets = [
            resample(f, points) for f in sorted(baked.glob("*_" + kind + ".bin"))
        ]
        raw = np.concatenate([c for c, _ in datasets])
        radius = np.concatenate([r for _, r in datasets])
        p = ((raw - xf["shift"]) @ inv).astype("f4")
        visible = (p[:, 0, 2] > 0.025) & (
            np.linalg.norm(p[:, -1] - p[:, 0], axis=1) > 0.0005
        )
        return p[visible], (radius[visible] * 0.01).astype("f4")

    p, r = load("strands")
    g, gr = load("guides")
    root = p[:, 0]
    x, y, z = root.T
    segment = np.linalg.norm(np.diff(p, axis=1), axis=2)
    length = segment.sum(1)

    def fringe(selection, penalty, count):
        choices = np.flatnonzero(selection)
        ranked = choices[np.argsort(length[choices] + penalty[choices])]
        return np.sort(rng.choice(ranked[: count * 3], size=count, replace=False))

    front = fringe((x > 0.025) & (z > 0.14), (0.206 - z) * -0.21, 2300)
    back = fringe((x < -0.035) & (z < 0.143), (z - 0.086) * 0.33, 1650)
    available = np.setdiff1d(np.arange(len(p)), np.union1d(front, back))
    main = np.sort(
        rng.choice(available, min(main_count, len(available)), replace=False)
    )
    selected = {
        "HairMain": (p[main], r[main]),
        "BabyHairFront": (p[front], r[front]),
        "BabyHairBack": (p[back], r[back]),
        "Guides": (g, gr),
    }
    surface = np.load(rest)
    scalp = Surface(surface["xyz"], surface["triangles"])
    archive = {}
    record = {}
    for name, (curves, radius) in selected.items():
        roots = curves[:, 0].copy()
        x, y, z = roots.T
        t = np.linspace(0, 1, points, dtype="f4")[None, :]
        if name.startswith("Baby"):
            # Keep each native shaft's root tangent and shape over the true short length.
            lengths = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(1)
            final = (
                rng.uniform(0.008, 0.031, len(curves))
                if name == "BabyHairFront"
                else rng.uniform(0.014, 0.042, len(curves))
            )
            along = (
                np.minimum(1.0, final / np.maximum(lengths, 0.001))[:, None]
                * t
                * (points - 1)
            )
            lo = np.minimum(along.astype(int), points - 2)
            f = (along - lo)[:, :, None]
            row = np.arange(len(curves))[:, None]
            curves = curves[row, lo] * (1 - f) + curves[row, lo + 1] * f
        else:
            # Lift the front quiff off the forehead and uncover the opposite temple.
            crown = ease((z - 0.143) / 0.045) * ease((x - 0.005) / 0.066)
            sweep = ease((y - 0.024) / 0.047) * ease((x + 0.025) / 0.063)
            delta = np.zeros_like(curves)
            delta[:, :, 0] -= (0.009 * crown + 0.018 * sweep)[:, None] * t**1.16
            delta[:, :, 2] += 0.012 * crown[:, None] * np.sin(t * np.pi * 0.85)
            delta[:, :, 1] += (
                0.006 * np.tanh((y - 0.017) / 0.018)[:, None] * crown[:, None] * t
            )
            # Keep the ear exposed and preserve low native nape tips.
            lateral = np.abs(y)
            delta[:, :, 1] -= (
                0.004
                * np.sign(y)[:, None]
                * ease((lateral - 0.058) / 0.017)[:, None]
                * t
            )
            # Gently gather a limited set of naturally long, forward temporal locks.
            right = (
                ease((-y - 0.042) / 0.025)
                * ease((x - 0.008) / 0.035)
                * (1 - ease((z - 0.190) / 0.03))
            )
            delta[:, :, 0] += 0.009 * right[:, None] * t**1.2
            delta[:, :, 2] -= 0.012 * right[:, None] * t**1.6
            curves += delta
        _, feet, _ = scalp.nearest(roots)
        shift = feet - roots
        curves += shift[:, None] * (1 - ease(t / 0.34))[:, :, None]
        # A cut strand receives a new tapered end; retain the native diameter variation.
        profile = np.minimum.accumulate(
            np.maximum(radius, 1e-8) / np.maximum(radius[:, :1], 1e-8), axis=1
        )
        maximum = 38e-6 if name.startswith("Baby") else 55e-6
        tapered = np.clip(radius[:, :1], 30e-6, maximum) * np.maximum(
            0.035, np.minimum(profile, 0.04 + 0.96 * (1 - t) ** 0.72)
        )
        archive[name] = curves.astype("f4")
        archive[name + "_radius"] = tapered.astype("f4")
        archive[name + "_silver"] = rng.random(len(curves)) < (
            0.003 if name.startswith("Baby") else 0.006
        )
        record[name] = {
            "count": len(curves),
            "root_fit_mm": np.quantile(
                np.linalg.norm(shift, axis=1) * 1000, [0.5, 0.95, 1]
            ).tolist(),
        }
    np.savez(output / "groups.npz", **archive)
    (output / "style.json").write_text(
        json.dumps({"native_baked": str(baked), "groups": record}, indent=2)
    )
    return record
