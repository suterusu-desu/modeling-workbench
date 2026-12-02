"""Settle physical guides and qualify every finite-radius strand on five native poses."""

import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..strand_binding import frame, transport
from ..strand_clearance import Probe, adjust
from ..strand_lss import json_file
from ..trials import fingerprint
from .guides import allocate
from .hierarchy import LAYERS
from .quality import crossings
from .registration import read
from .rods import settle_guides
from .surface import Surface
from .volume import head_mesh, sources


def poses(root, cfg, rest):
    native = Path(cfg["floor"]) / "poses"
    receipt = read(root / "poses/tilt.json")
    if receipt["dna_sha256"] != cfg["dna_sha256"] or receipt[
        "head_sha256"
    ] != fingerprint(root / "poses/tilt.npy"):
        raise ValueError("Tilt was not evaluated with the bound native DNA")
    result = {"neutral": rest}
    for name, file in (
        ("turn", "head-turn-35"),
        ("speech", "speech"),
        ("blink", "blink"),
    ):
        with np.load(native / (file + ".npz")) as g:
            result[name] = Surface(g["head"], rest.tri)
    result["tilt"] = Surface(np.load(root / "poses/tilt.npy"), rest.tri)
    for name, geom in result.items():
        if name != "neutral" and np.array_equal(geom.xyz, rest.xyz):
            raise ValueError("Neutral substituted for requested pose: " + name)
    return result


def root_seat(p, radius, normals):
    d = p[:, 1] - p[:, 0]
    length = np.linalg.norm(d, axis=1)
    need = (0.05 + radius[:, 0] / 0.00050) * length - (d * normals).sum(1)
    lift = np.maximum(0, need)[:, None] * normals
    p[:, 1] += lift
    p[:, 2] += 0.45 * lift


def guide_array(data, picks, suffix, knots):
    result = []
    for name, i in picks:
        v = data[name + suffix][i]
        if suffix in ("", "_radius") and len(v) != knots:
            if (knots - 1) % (len(v) - 1):
                raise ValueError(
                    "Guide subdivision must preserve every seated shaft knot"
                )
            x = np.arange(len(v))
            t = np.linspace(0, len(v) - 1, knots)
            v = (
                np.column_stack([np.interp(t, x, axis) for axis in v.T])
                if v.ndim == 2
                else np.interp(t, x, v)
            )
        result.append(v)
    return np.asarray(result, dtype=data[picks[0][0] + suffix].dtype)


def verify_batch(probe, mesh, p, r, h, b):
    normals = mesh.normal[h]
    bad = crossings(mesh, p)
    swept = probe.query(mesh.xyz, mesh.tri, p, r)
    inward = np.sum((p[:, 1] - p[:, 0]) * normals, axis=1) < -1e-9
    bary = np.column_stack((1 - b[:, :2].sum(1), b[:, :2]))
    foot = np.einsum(
        "ni,nij->nj", bary.astype(float), mesh.xyz[mesh.tri[h]].astype(float)
    )
    diff = np.linalg.norm(foot - p[:, 0], axis=1)
    return bad, swept, inward, diff


def settle_full(root):
    root = Path(root)
    cfg, _ = sources(root)
    head, _ = head_mesh(cfg)
    surfaces = poses(root, cfg, head)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with np.load(root / "authored.npz") as f:
        data = dict(f)
    budget = sum(3 * len(np.unique(data[name + "_lock"])) for name in LAYERS)
    picks, connections = allocate(data, LAYERS, budget)
    knots = max(data[k].shape[1] for k in LAYERS)
    targets = guide_array(data, picks, "", knots)
    labels = np.array([(LAYERS.index(k), int(data[k + "_lock"][i])) for k, i in picks])
    nearby = np.arange(len(picks))
    for family in np.unique(labels, axis=0):
        members = np.flatnonzero((labels == family).all(1))
        if len(members) > 1:
            nearby[members] = members[
                cKDTree(targets[members, 0]).query(targets[members, 0], k=2)[1][:, 1]
            ]
    moved, history = settle_guides(
        targets, head, nearby, np.choose(labels[:, 0], [0.16, 0.87, 0.52]), "cpu"
    )
    shift = moved - targets
    retained = {}
    for name in LAYERS:
        ids, w = connections[name]
        curves = data[name]
        for start in range(0, len(curves), 2000):
            q = slice(start, start + 2000)
            stride = (knots - 1) // (curves.shape[1] - 1)
            curves[q] += np.einsum("ng,ngkj->nkj", w[q], shift[ids[q]][:, :, ::stride])
        h, b, r = [data[name + k] for k in ("_host", "_bind", "_radius")]
        root_seat(curves, r, head.normal[h])
        keep = np.ones(len(h), bool)
        repaired = set()
        # Solve a single rest groom that works with the declared barycentric
        # transport. Corrections from poses return through the same local frame.
        for iteration in range(3):
            affected = set()
            for pose, mesh in surfaces.items():
                p = (
                    curves
                    if pose == "neutral"
                    else transport(curves, h, b, head.xyz, mesh.xyz, head.tri)
                )
                hits, sweep, inward, _ = verify_batch(probe, mesh, p, r, h, b)
                bad = hits | sweep
                bad[:, 0] |= inward
                rows = np.flatnonzero(bad.any(1))
                if not len(rows):
                    continue
                affected.update(rows.tolist())
                if iteration == 2:
                    keep[rows] = False
                    continue
                repair = adjust(
                    probe,
                    p[rows],
                    r[rows],
                    h[rows],
                    mesh.xyz,
                    head.tri,
                    bad[rows],
                    0.00050 * (iteration + 1),
                )
                change = repair - p[rows]
                if pose != "neutral":
                    faces = head.tri[h[rows]]
                    inverse = frame(mesh.xyz[faces]).transpose(0, 2, 1) @ frame(
                        head.xyz[faces]
                    )
                    change = change @ inverse
                curves[rows] += change
                repaired.update(rows.tolist())
            if not affected:
                break
        for k in list(data):
            if k == name or k.startswith(name + "_"):
                data[k] = data[k][keep]
        retained[name] = {
            "authored": len(h),
            "retained": int(keep.sum()),
            "reseated": len(repaired),
            "rejected": int((~keep).sum()),
        }
    # Bind the actually qualified strands and select physical guide curves from
    # their final motion-safe geometry. Each selected curve is itself verified.
    budget = sum(3 * len(np.unique(data[name + "_lock"])) for name in LAYERS)
    picks, connections = allocate(data, LAYERS, budget)
    for group in LAYERS:
        data[group + "_ids"], data[group + "_weights"] = connections[group]
    for suffix in ("", "_radius", "_host", "_bind", "_uv", "_optical", "_lock"):
        data["Guides" + suffix] = guide_array(data, picks, suffix, knots)
    data["Guides_family"] = np.array(
        [(LAYERS.index(k), data[k + "_lock"][i]) for k, i in picks]
    )
    data["Guides_mat"] = data["Guides_optical"]
    np.savez(root / "settled.npz", **data)
    json_file(
        root / "guide-parity.json",
        {
            "groups": retained,
            "guides": len(picks),
            "unguided": int(
                sum(
                    np.count_nonzero(
                        (
                            (
                                data["Guides_family"][data[k + "_ids"], 1]
                                != data[k + "_lock"][:, None]
                            )
                            | (data["Guides_family"][data[k + "_ids"], 0] != i)
                        )
                        & (data[k + "_weights"] > 0)
                    )
                    for i, k in enumerate(LAYERS)
                )
            ),
            "warp_settle_cpu": history,
        },
    )
    verify_poses(root, data, head, surfaces, probe, cfg)
    with np.load(root / "families.npz") as families:
        nominal = {
            int(k): int(families["optical_class"][k])
            for k in np.unique(data["DampRibbons_lock"])
        }
    json_file(root / "expansion.json", {"nominal_wet_classes": nominal})


def verify_exported_poses(root):
    """Recheck the exact bound geometry used by the encoders and native Cycles."""
    root = Path(root)
    cfg, _ = sources(root)
    head, _ = head_mesh(cfg)
    surfaces = poses(root, cfg, head)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with np.load(root / "bound.npz") as archive:
        verify_poses(root, dict(archive), head, surfaces, probe, cfg)


def verify_poses(root, data, head, surfaces, probe, cfg):
    receipt = {}
    guide_receipt = {}
    for name, mesh in surfaces.items():
        counters = {
            "strands": 0,
            "centerline_penetrations": 0,
            "finite_radius_contacts": 0,
            "detached_roots": 0,
            "inward_roots": 0,
            "max_root_error_um": 0.0,
        }
        receipt[name], guide_receipt[name] = counters.copy(), counters.copy()
        for group in (*LAYERS, "Guides"):
            row = guide_receipt[name] if group == "Guides" else receipt[name]
            h, b, r = (data[group + k] for k in ("_host", "_bind", "_radius"))
            p = (
                transport(data[group], h, b, head.xyz, mesh.xyz, head.tri)
                if name != "neutral"
                else data[group]
            )
            hits, sweep, inward, diff = verify_batch(probe, mesh, p, r, h, b)
            row["strands"] += len(p)
            row["centerline_penetrations"] += int(hits.sum())
            row["finite_radius_contacts"] += int(sweep.sum())
            row["detached_roots"] += int((diff > 1e-6).sum())
            row["inward_roots"] += int(inward.sum())
            row["max_root_error_um"] = max(
                row["max_root_error_um"], float(diff.max() * 1e6)
            )
    json_file(
        root / "poses/clearance.json",
        {
            "poses": receipt,
            "simulation_guides": guide_receipt,
            "dna_sha256": cfg["dna_sha256"],
            "runtime": read(root / "poses/tilt.json")["runtime"],
            "root_tolerance_um": 1,
            "follicle_seat_mm": 0.5,
            "tilt_degrees": read(root / "poses/tilt.json")["degrees"],
        },
    )
    if any(
        r[k]
        for r in (*receipt.values(), *guide_receipt.values())
        for k in (
            "centerline_penetrations",
            "finite_radius_contacts",
            "detached_roots",
            "inward_roots",
        )
    ):
        raise ValueError("Five-pose swept clearance failed")
