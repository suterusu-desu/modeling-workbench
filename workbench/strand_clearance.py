"""Qualify tapered hair against the moving host, including ear and scalp triangles."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .strand_binding import GROUPS, contacts, frame, transport, triangle_feet, unit


class Probe:
    """Compile the independent analytic BVH probe once; no private geometry enters the code cache."""

    def __init__(self, cache):
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).with_suffix(".cpp")
        key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        self.exe = cache / (
            "strand-clearance-" + key + (".exe" if os.name == "nt" else "")
        )
        if not self.exe.exists():
            compiler = shutil.which("g++") or shutil.which("clang++")
            if not compiler:
                raise RuntimeError(
                    "A local C++17 compiler is required for the swept-radius test"
                )
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                built = Path(tmp) / self.exe.name
                subprocess.run(
                    [compiler, "-std=c++17", "-O3", str(source), "-o", str(built)],
                    check=True,
                    timeout=120,
                )
                os.replace(built, self.exe)

    def query(self, vertices, triangles, p, radius=None, *, seated=True):
        p = np.asarray(p, "<f4")
        n, k = p.shape[:2]
        with tempfile.TemporaryDirectory(prefix="strand-bvh-") as folder:
            src, dst = Path(folder) / "mesh.bin", Path(folder) / "result.bin"
            with src.open("wb") as f:
                np.array([len(vertices), len(triangles), n, k], "<u4").tofile(f)
                np.asarray(vertices, "<f4").tofile(f)
                np.asarray(triangles, "<u4").tofile(f)
                p.tofile(f)
                if radius is not None:
                    np.asarray(radius, "<f4").tofile(f)
            args = [str(self.exe), str(src), str(dst)]
            if radius is None:
                args.append("nearest")
            elif not seated:
                args.append("full")
            subprocess.run(args, check=True, timeout=240)
            if radius is None:
                return np.fromfile(dst, "<i4").reshape(n, k)
            return np.fromfile(dst, "u1").reshape(n, k - 1).astype(bool)


def check(probe, p, r, host, v, t):
    center = contacts(p, v, t)
    sweep = probe.query(v, t, p, r)
    normals = frame(v[t[host]])[:, 2]
    inward = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], normals) < -1.0e-8
    bad = center | sweep
    bad[:, 0] |= inward
    stats = {
        "centreline_crossings": int(center.sum()),
        "radius_contacts_beyond_follicle": int(sweep.sum()),
        "inward_first_segments": int(inward.sum()),
        "affected_strands": int(bad.any(1).sum()),
    }
    return bad, stats


def adjust(probe, p, r, host, v, t, bad, margin):
    """Lift intersecting shafts along the local host normal, keeping each root fixed."""
    idx = np.flatnonzero(bad.any(1))
    if not len(idx):
        return p
    s = p[idx].copy()
    # Repair interior points too: a chord entirely inside the head has no ray entry.
    tid = probe.query(v, t, s)
    tri = v[t[tid]]
    feet, _ = triangle_feet(s.reshape(-1, 3), tri.reshape(-1, 3, 3))
    feet = feet.reshape(s.shape)
    normal = unit(np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0]))
    signed = np.sum((s - feet) * normal, axis=2)
    flagged = bad[idx]
    adjacent = np.zeros_like(signed, bool)
    adjacent[:, :-1] |= flagged
    adjacent[:, 1:] |= flagged
    desired = r[idx] + margin
    delta = np.maximum(0, desired - signed)
    delta = np.maximum(delta, np.where(adjacent, margin, 0))
    dis = normal * delta[:, :, None]
    # Account for the chord's interior, not only its endpoints (important at the ear rim).
    rows, cols = np.nonzero(flagged)
    mid = (s[rows, cols] + s[rows, cols + 1]) * 0.5
    mids = probe.query(v, t, mid[:, None])[:, 0]
    mtri = v[t[mids]]
    mp, _ = triangle_feet(mid, mtri)
    mn = unit(np.cross(mtri[:, 1] - mtri[:, 0], mtri[:, 2] - mtri[:, 0]))
    lack = np.maximum(0, margin + r[idx[rows], cols] - np.sum((mid - mp) * mn, axis=1))
    offset = mn * lack[:, None]
    for shift in (0, 1):
        np.add.at(dis, (rows, cols + shift), 0.65 * offset)
    dis[:, 0] = 0
    s += dis
    root_n = frame(v[t[host[idx]]])[:, 2]
    d = s[:, 1] - s[:, 0]
    # Seat the physical root before sweeping its first half millimetre out of skin.
    cos = np.minimum(0.45, (r[idx, 0] + margin * 0.25) / 0.0005 + 0.025)
    lift = np.maximum(0, cos * np.linalg.norm(d, axis=1) - np.sum(d * root_n, axis=1))
    s[:, 1] += root_n * lift[:, None]
    if s.shape[1] > 2:
        s[:, 2] += root_n * (lift * 0.35)[:, None]
    out = p.copy()
    out[idx] = s
    return out


def qualify(arm, rest, poses, *, repair=False, maximum_repair_m=None):
    from .strand_lss import json_file

    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    arm = Path(arm)
    with np.load(arm / "bound.npz") as disk:
        data = dict(disk)
    v, t = rest["xyz"], rest["triangles"]
    result = {}
    success = True
    for name in GROUPS:
        p = data[name].copy()
        start = p.copy()
        rad = data[name + "_radius"]
        host = data[name + "_host"]
        bind = data[name + "_bind"]
        history = []
        for iteration in range(7 if repair else 1):
            counts = {}
            for label, posed in poses.items():
                moved = (
                    transport(p, host, bind, v, posed, t) if label != "neutral" else p
                )
                bad, stats = check(probe, moved, rad, host, posed, t)
                counts[label] = stats
                if repair and iteration < 6 and bad.any():
                    shifted = adjust(
                        probe,
                        moved,
                        rad,
                        host,
                        posed,
                        t,
                        bad,
                        0.00012 * (1.55**iteration),
                    )
                    changed = np.flatnonzero(bad.any(1))
                    if maximum_repair_m is not None:
                        # A negative nearest-face normal on the open neck can
                        # occur far outside skin. Only move endpoints of actual
                        # swept contacts, and bound the total from the authored arc.
                        contact = np.zeros(moved.shape[:2], bool)
                        contact[:, :-1] |= bad
                        contact[:, 1:] |= bad
                        shifted = np.where(contact[:, :, None], shifted, moved)
                    if label == "neutral":
                        p = shifted
                    else:
                        old = frame(v[t[host[changed]]])
                        new = frame(posed[t[host[changed]]])
                        p[changed] += (shifted[changed] - moved[changed]) @ (
                            new.transpose(0, 2, 1) @ old
                        )
                    if maximum_repair_m is not None:
                        delta = p[changed] - start[changed]
                        size = np.linalg.norm(delta, axis=2, keepdims=True)
                        p[changed] = start[changed] + delta * np.minimum(
                            1, maximum_repair_m / np.maximum(size, 1e-12)
                        )
            history.append(counts)
            if not any(x["affected_strands"] for x in counts.values()):
                break
        displacement = np.linalg.norm(p - start, axis=2).max(1) * 1000
        result[name] = {
            "history": history,
            "final": history[-1],
            "shaft_shift_p95_mm": float(np.quantile(displacement, 0.95)),
            "shaft_shift_max_mm": float(displacement.max()),
            "changed_strands": int(np.count_nonzero(displacement > 1e-5)),
        }
        success &= not any(x["affected_strands"] for x in history[-1].values())
        data[name] = p
    report = {
        "passed": success,
        "follicle_exception": "Radius contacts within the first 0.50 mm of arc length are permitted at the follicle. Centerline crossings are tested from the root.",
        "metric": "Analytic tapered-sphere segment to triangle distance, full posed LOD0 head",
        "groups": result,
    }
    if repair:
        np.savez(arm / "clearance-candidate.npz", **data)
    json_file(
        arm / ("clearance-candidate.json" if repair else "clearance.json"), report
    )
    return report


def finish_candidate(arm, rest, poses, maximum_trim_fraction):
    """Remove unresolved individual shafts after repair and retain original follicle indices."""
    from .strand_lss import json_file

    if not 0 <= maximum_trim_fraction < 1:
        raise ValueError("Expected a fraction in [0, 1)")
    arm = Path(arm)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    v, t = rest["xyz"], rest["triangles"]
    with np.load(arm / "clearance-candidate.npz") as candidate:
        data = dict(candidate)
    receipt = {}
    for group in GROUPS:
        p, r, host, bind = (
            data[group + key] for key in ("", "_radius", "_host", "_bind")
        )
        rejected = np.zeros(len(p), dtype=bool)
        for label, head in poses.items():
            moved = transport(p, host, bind, v, head, t) if label != "neutral" else p
            contacts, _ = check(probe, moved, r, host, head, t)
            rejected |= contacts.any(axis=1)
        count = int(rejected.sum())
        if count > len(p) * maximum_trim_fraction:
            raise ValueError(
                f"{group} needs authoring repair: {count} of {len(p)} intersect"
            )
        receipt[group] = {
            "initial": len(p),
            "retained": len(p) - count,
            "removed_source_indices": np.flatnonzero(rejected).tolist(),
        }
        for key in [key for key in data if key == group or key.startswith(group + "_")]:
            data[key] = data[key][~rejected]
    with tempfile.TemporaryDirectory(dir=arm) as tmp:
        tmp_path = Path(tmp) / "bound.npz"
        np.savez(tmp_path, **data)
        os.replace(tmp_path, arm / "bound.npz")
    json_file(arm / "intersection-trim.json", receipt)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", type=Path)
    cli.add_argument("rest", type=Path)
    cli.add_argument("poses", type=Path)
    cli.add_argument("--repair", action="store_true")
    cli.add_argument(
        "--finish-with-max-trim",
        type=float,
        metavar="FRACTION",
        help="Recheck a repaired candidate, thin intersecting fibres within this limit per group and qualify the retained groom",
    )
    args = cli.parse_args()
    if args.repair and args.finish_with_max_trim is not None:
        cli.error("Finish a separately inspected repair candidate")
    with np.load(args.rest) as rest, np.load(args.poses) as pose_data:
        poses = {
            "neutral": rest["xyz"],
            **{k: pose_data[k + "_head"] for k in ("head-turn-35", "speech-frame")},
        }
        if args.finish_with_max_trim is not None:
            finish_candidate(args.arm, rest, poses, args.finish_with_max_trim)
        report = qualify(args.arm, rest, poses, repair=args.repair)
    print(json.dumps({k: v["final"] for k, v in report["groups"].items()}))
    return 0 if report["passed"] else 1


def qualify_guided_groom(source, destination, rest, poses, *, maximum_repair_m=0.003):
    """Retain the planted budget, locally repair posed contacts and certify final stations."""
    from .hair_engine.capillary_fibres import _seat_roots, _trim_before_contact
    from .strand_binding import rooted
    from .strand_lss import json_file

    source, destination = Path(source), Path(destination)
    if "neutral" not in poses or not np.array_equal(poses["neutral"], rest["xyz"]):
        raise ValueError("Neutral pose must match the native binding mesh")
    destination.mkdir(parents=True, exist_ok=True)
    initial = qualify(
        source, rest, poses, repair=True, maximum_repair_m=maximum_repair_m
    )
    with np.load(source / "clearance-candidate.npz") as loaded:
        data = dict(loaded)
    vertices, faces = rest["xyz"], rest["triangles"]
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    trims, root_errors = {}, {}
    for name in GROUPS:
        p, r, host, bind = (data[name + k] for k in ("", "_radius", "_host", "_bind"))
        trims[name] = 0
        checking = [
            k
            for k, s in initial["groups"][name]["final"].items()
            if s["affected_strands"]
        ]
        for _ in range(4):
            bad = np.zeros(p.shape[:2], bool)[:, 1:]
            for label in checking:
                h = poses[label]
                moved = (
                    p
                    if label == "neutral"
                    else transport(p, host, bind, vertices, h, faces)
                )
                bad |= check(probe, moved, r, host, h, faces)[0]
            if not bad.any():
                break
            first = bad[:, 0]
            if first.any():
                seated = p[first].copy()
                _seat_roots(
                    seated, r[first, 0], frame(vertices[faces[host[first]]])[:, 2]
                )
                p[first] = seated
            trims[name] += _trim_before_contact(p, bad)
            checking = poses
        root_errors[name] = {}
        for label, h in poses.items():
            expected = rooted(h, faces, host, bind)
            actual = (
                p[:, 0]
                if label == "neutral"
                else transport(p[:, :1], host, bind, vertices, h, faces)[:, 0]
            )
            root_errors[name][label] = float(
                np.linalg.norm(actual - expected, axis=1).max() * 1000
            )
        if max(root_errors[name].values()) != 0:
            raise ValueError("Qualification moved a follicle")
    np.savez(destination / "bound.npz", **data)
    final = qualify(destination, rest, poses)
    json_file(
        destination / "pose-edits.json",
        {"tip_trims": trims, "root_error_mm": root_errors},
    )
    if not final["passed"]:
        raise ValueError("Pose clearance failed; see clearance.json")
    return final


if __name__ == "__main__":
    raise SystemExit(main())
