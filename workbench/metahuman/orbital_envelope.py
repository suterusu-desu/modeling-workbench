"""Test low-frequency orbital calibration families at a fixed physical displacement budget."""

import json
from pathlib import Path

import numpy as np

from .calibration import NativePerformer
from .dna_bake import write_native
from .scan_clearance import socket_chart


def fields(p):
    """Smooth radial orbital tissue expansion, globe contraction, and posterior translation."""
    result = {k: np.zeros_like(v) for k, v in p.rest.items()}
    for role in ("eyeLeft", "eyeRight"):
        eye = p.rest[role]
        center = (eye.min(0) + eye.max(0)) / 2
        norm = np.linalg.norm(eye - center, axis=1).max()
        result[role] = -(eye - center) / norm
        for k in ("head", "eyelashes", "eyeshell", "eyeEdge", "cartilage"):
            r = p.rest[k] - center
            d = np.linalg.norm(r, axis=1)
            t = np.clip((2.2 * norm - d) / (0.95 * norm), 0, 1)
            result[k] += (
                r
                / np.sqrt(d[:, None] ** 2 + (norm * 0.15) ** 2)
                * (t * t * (3 - 2 * t))[:, None]
            )
    return result


def evaluate(root, *, fixed_globes=False):
    from mathutils.bvhtree import BVHTree
    from .performance import performance, FPS

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    source = Path(json.loads((root / "rig-ue.json").read_text())["dna"])
    p = NativePerformer(cfg["bindings"], source, root)
    basis = np.linalg.inv(p.basis)
    unit = fields(p)
    original = {k: s.rest.copy() for k, s in p.parts.items()}
    eyes = ("eyeLeft", "eyeRight")
    exterior = np.ones(len(p.tri["head"]), bool)
    for role in eyes:
        _, v, ids, _ = socket_chart(p.parts["head"], p.rest["head"], p.rest[role])
        exterior &= ~np.all(np.isin(p.tri["head"], v[ids]), axis=1)
    tri = p.tri["head"][exterior]
    # Only triangles in the swept eye neighborhood can touch the globe.
    central = p.rest["head"][tri].mean(1)
    local = np.zeros(len(tri), bool)
    for role in eyes:
        local |= np.linalg.norm(central - p.rest[role].mean(0), axis=1) < 0.041
    tri = tri[local]
    fixed = np.array([-1.0, 0.0, 0.0])

    def apply(tissue, contraction, posterior):
        for k, s in p.parts.items():
            shift = unit[k] * (contraction if k in eyes else tissue)
            if k in eyes:
                shift += posterior * fixed
            if np.max(np.linalg.norm(shift, axis=1)) > 1.500001:
                raise ValueError("Physical surface budget exceeded")
            s.rest = original[k] + (shift * 0.001) @ basis

    speech = json.loads((Path(cfg["floor"]) / "speech.json").read_text())
    samples = [({}, {}), performance(277 / FPS, FPS, speech)]
    for w in dict.fromkeys([1.0, 0.5, 0.25, 0.75, *np.arange(1, 20) / 20]):
        samples.append(({f"CTRL_expressions.eyeBlink{side}": w for side in "LR"}, {}))

    def geometry():
        return [
            {k: q for k, q in p.evaluate(raw, rot)[0].items() if k in (*eyes, "head")}
            for raw, rot in samples
        ]

    base = geometry()
    apply(1, 1, 0)
    radial = geometry()
    apply(0, 0, 1)
    translated = geometry()

    def hits(t, c, z):
        total = 0
        for a, b, q in zip(base, radial, translated, strict=True):
            skin = a["head"] + (b["head"] - a["head"]) * t
            tree = BVHTree.FromPolygons(skin.tolist(), tri.tolist(), all_triangles=True)
            for eye in eyes:
                globe = a[eye] + (b[eye] - a[eye]) * c + (q[eye] - a[eye]) * z
                other = BVHTree.FromPolygons(
                    globe.tolist(), p.tri[eye].tolist(), all_triangles=True
                )
                total += len(tree.overlap(other))
            if total:
                return False
        return True

    # Try native eyes and smaller ocular contractions first. Each option is
    # one broad rest-space field shared by both sides and every pose.
    limit = 1.49
    settings = [
        (t, c, z)
        for t in (0.0, 0.5, 1.0, 1.25, limit)
        for c in (0.0, 0.5, 1.0, 1.25, limit)
        for z in (0.0, 0.5, 1.0, limit)
        if c + z <= limit + 1e-6 and (not fixed_globes or c == z == 0)
    ]
    settings.sort(key=lambda s: (max(s[0], s[1] + s[2]), s[0] + s[1] + s[2], s[1]))
    chosen = None
    for t, c, z in settings:
        if hits(t, c, z):
            chosen = t, c, z
            break
    record = {
        "cap_mm": 1.5,
        "fixed_globes": fixed_globes,
        "families_tested": len(settings)
        if chosen is None
        else settings.index(chosen) + 1,
        "pose_count": len(samples),
        "excluded_surface": "separately audited internal eye-pocket UV islands",
        "chosen_tissue_radial_globe_contraction_posterior_mm": chosen,
    }
    if chosen is not None:
        apply(*chosen)
        changed = {
            k: float(
                np.linalg.norm((s.rest - original[k]) @ p.basis, axis=1).max() * 1000
            )
            for k, s in p.parts.items()
        }
        record["max_rest_movement_mm"] = changed
        verts = {
            i: p.parts[p.rt.reader.getMeshName(i).split("_")[0]].rest
            for i in p.rt.reader.getMeshIndicesForLOD(0)
        }
        pending = root / "orbital-candidate.dna"
        write_native(pending, p.rt.reader, verts, p.rt.neutral[:, :3], [], {})
        record["candidate"] = str(pending)
    (root / "bounded-orbit.json").write_text(json.dumps(record, indent=2))
    return record


def install(root):
    """Reopen serialized coordinates and enforce the cap before using this private trial."""
    root = Path(root)
    result = evaluate(root)
    if not result.get("candidate"):
        raise ValueError(
            "No smooth bounded orbital calibration cleared the exterior lid sweep"
        )
    cfg = json.loads((root / "pass.json").read_text())
    raw = Path(json.loads((root / "rig-ue.json").read_text())["dna"])
    candidate = Path(result["candidate"])
    original = NativePerformer(cfg["bindings"], raw, root)
    updated = NativePerformer(cfg["bindings"], candidate, root)
    movement = {
        k: float(np.linalg.norm(updated.rest[k] - v, axis=1).max() * 1000)
        for k, v in original.rest.items()
    }
    if max(movement.values()) > 1.5:
        raise ValueError("Serialized orbital calibration exceeds 1.5 mm")
    candidate.replace(root / "veteran_head.dna")
    result["serialized_max_movement_mm"] = movement
    result["candidate"] = str(root / "veteran_head.dna")
    (root / "bounded-orbit.json").write_text(json.dumps(result, indent=2))


def adopt_fixed_globe_trial(root, trial):
    """Promote an independently swept tissue-only fit while retaining the raw UE control."""
    import shutil
    from ..trials import fingerprint

    root, trial = Path(root), Path(trial)
    cfg = json.loads((root / "pass.json").read_text())
    original = Path(json.loads((root / "rig-ue.json").read_text())["dna"])
    live = root / "veteran_head.dna"
    candidate = trial / "veteran_head.dna"
    record = json.loads((trial / "bounded-orbit.json").read_text())
    frames = json.loads((trial / "performance-clearance.json").read_text())
    if (
        not record["fixed_globes"]
        or fingerprint(live) != fingerprint(original)
        or fingerprint(candidate) != fingerprint(Path(record["candidate"]))
        or set(frames) != {str(i) for i in range(375)}
        or any(row["exterior_contacts_lr"] != [0, 0] for row in frames.values())
    ):
        raise ValueError(
            "Expected a pristine UE control and a cleared fixed-globe trial"
        )
    before, after = (
        NativePerformer(cfg["bindings"], path, root) for path in (original, candidate)
    )
    movement = {
        k: float(np.linalg.norm(after.rest[k] - v, axis=1).max() * 1000)
        for k, v in before.rest.items()
    }
    if max(movement.values()) > record["cap_mm"] or any(
        movement[k] for k in ("eyeLeft", "eyeRight", "teeth", "saliva")
    ):
        raise ValueError("The reopened tissue trial exceeded its physical support")
    control = root / "native-control"
    control.mkdir(exist_ok=True)
    for name in (
        "rest-fit.json",
        "performance-clearance.json",
        "eye-clearance-audit.json",
        "lid-aperture.json",
    ):
        shutil.copyfile(root / name, control / name)
    record.update(
        source_dna=str(original),
        source_dna_sha256=fingerprint(original),
        dna_sha256=fingerprint(candidate),
        serialized_max_movement_mm=movement,
    )
    pending = live.with_suffix(".pending")
    shutil.copyfile(candidate, pending)
    pending.replace(live)
    shutil.copyfile(
        trial / "performance-clearance.json", root / "performance-clearance.json"
    )
    (root / "bounded-orbit.json").write_text(json.dumps(record, indent=2))
    (root / "rest-fit.json").write_text(
        json.dumps(
            dict(
                policy="single UE solve with a globe-preserving orbital clearance fit",
                source_dna_sha256=record["source_dna_sha256"],
                dna_sha256=record["dna_sha256"],
                post_conformance_max_mm=max(movement.values()),
                surface_movement_mm=movement,
            ),
            indent=2,
        )
    )
