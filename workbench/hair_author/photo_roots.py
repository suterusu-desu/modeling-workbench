"""Prepare bound follicles and nested clump memberships for native Geometry Nodes."""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..likeness_audit.audit import read, save
from ..strand_binding import GROUPS, rooted, frame, unit
from ..strand_clearance import Probe, check, adjust


def centers(values, labels):
    _, ids = np.unique(labels, axis=0, return_inverse=True)
    sums = np.zeros((ids.max() + 1, 3))
    np.add.at(sums, ids, values)
    return (sums / np.bincount(ids)[:, None])[ids]


def prepare(case, out):
    from .scan_fields import contract

    case = read(case)
    out = Path(out)
    base = Path(case["baseline_hair"])
    face = Path(case["neutral"]).parent.parent
    xyz = np.load(case["neutral"])["head"]
    with np.load(base / "geometry.npz") as pack:
        tri = pack["triangles"]
        np.savez(out / "geometry.npz", xyz=xyz, triangles=tri, uv=pack["uv"])
    poses = {
        k: np.load(face / "poses" / (k + ".npz"))["head"]
        for k in ("head-turn-35", "speech", "blink")
    }
    np.savez(out / "native-poses.npz", **{k + "_head": v for k, v in poses.items()})
    save(
        out / "case.json",
        dict(
            rest=str(out / "geometry.npz"),
            floor=str(face),
            dna=str(face / "veteran_head.dna"),
            native_poses=str(out / "native-poses.npz"),
            scan_carve=True,
        ),
    )
    contract(out, base / "groom-contract.json")
    for src in [base / "locks.json", Path(case["cameras"])]:
        shutil.copyfile(src, out / src.name)
    look = read(base / "appearance-calibration.json")
    bounds = {
        k: ([75, 95] if k == "HairMain" else [18, 95] if k == "Guides" else [18, 35])
        for k in GROUPS
    }
    look["root_radius_um"] = bounds
    save(out / "appearance-calibration.json", look)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    rng = np.random.default_rng(39461)
    with (
        np.load(out / "photo-guides.npz") as fitted,
        np.load(base / "bound.npz") as old,
    ):
        paths = fitted["points"].copy()
        host = old["Guides_host"]
        radii = np.tile(
            np.linspace(0.000095, 0.000005, paths.shape[1]), (len(paths), 1)
        )
        for attempt in range(5):
            bad, stats = check(probe, paths, radii, host, xyz, tri)
            if not bad.any():
                break
            revised = adjust(
                probe, paths, radii, host, xyz, tri, bad, 0.00028 * (1 + 0.4 * attempt)
            )
            delta = revised - paths
            paths += delta * np.minimum(
                1,
                0.005
                / np.maximum(1e-10, np.linalg.norm(delta, axis=-1, keepdims=True)),
            )
        bad, _ = check(probe, paths, radii, host, xyz, tri)
        # Reject mis-seated guide splines rather than propagating them to children.
        valid = ~bad.any(1)
        idx = np.flatnonzero(valid)
        if valid.mean() < 0.65:
            raise ValueError(f"Only {valid.mean():.1%} of the fitted guides clear skin")
        guide = paths[idx]
        oldguide = old["Guides"][idx]
        output = {"guides": guide, "guide_input_indices": idx}
        data = {}
        for g in GROUPS:
            for k in old.files:
                if k.startswith(g + "_"):
                    data[k] = old[k][idx] if g == "Guides" else old[k]
        data["Guides"] = guide
        main = data["Guides_layer"] < 2
        data["Guides_radius"][main] = rng.uniform(75e-6, 95e-6, main.sum())[
            :, None
        ] * np.linspace(1, 0.035, guide.shape[1])

        def descriptor(p):
            r = p[:, 0]
            return np.column_stack(
                (r, 0.30 * (p[:, p.shape[1] // 2] - r), 0.43 * (p[:, -1] - r))
            )

        gd = descriptor(oldguide)
        columns = {}
        for name in GROUPS[:-1]:
            host = data[name + "_host"]
            root = rooted(xyz, tri, host, data[name + "_bind"])
            layer = data[name + "_layer"]
            desc = descriptor(old[name])
            group = np.zeros(len(root), int)
            for v in np.unique(layer):
                pool = np.flatnonzero(data["Guides_layer"] == v)
                group[layer == v] = pool[cKDTree(gd[pool]).query(desc[layer == v])[1]]
            delta = root - guide[group, 0]
            local = np.einsum(
                "nij,nj->ni", frame(xyz[tri[data["Guides_host"][group]]]), delta
            )
            # Groups inherit coherent guide axes. Inside each, partition the
            # actual scalp tangents into medium ribbons and fine tip bundles.
            medium = np.column_stack((group, np.floor(local[:, :2] / 0.004))).astype(
                int
            )
            micro = np.column_stack((medium, np.floor(local[:, :2] / 0.00135))).astype(
                int
            )
            center_med = centers(delta, medium)
            center_micro = centers(delta, micro)
            wander = unit(
                np.cross(
                    guide[group, -1] - guide[group, 0],
                    xyz[tri[host, 1]] - xyz[tri[host, 0]],
                )
            )
            fly = data[name + "_flyaway"].astype(float)
            radius = rng.uniform(*(np.array(bounds[name]) * 1e-6), size=len(root))
            vals = dict(
                root=root,
                family=group,
                macro_pull=-delta * 0.58,
                medium_pull=(center_med - delta) * 0.33,
                micro_pull=(center_micro - delta) * 0.28,
                fly_offset=wander
                * (fly * rng.uniform(0.0005, 0.0028, len(root)))[:, None],
                root_radius=radius,
                finish=rng.uniform(0.89, 1.0, len(root)),
                surface_normal=frame(xyz[tri[host]])[:, 2],
            )
            for key, v in vals.items():
                columns.setdefault(key, []).append(v)
        np.savez(
            out / "follicles.npz",
            **output,
            **{k: np.concatenate(v) for k, v in columns.items()},
        )
        np.savez(out / "fiber-metadata.npz", **data)
    save(
        out / "guide-clearance.json",
        dict(
            original=len(valid),
            retained=int(valid.sum()),
            discarded=idx.size != len(valid),
            rejected_before_synthesis=np.flatnonzero(~valid).tolist(),
            neutral_swept_radius_m=0.000095,
        ),
    )
