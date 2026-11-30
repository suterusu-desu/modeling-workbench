"""Metric registration of independent bare and haired scans on exposed anatomy."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..shape_rig import read_glb
from ..strand_validate import accessor
from .geometry import digest


def scan(path, frame):
    doc, blob = read_glb(path)
    nodes = [n for n in doc["nodes"] if "mesh" in n]
    if len(nodes) != 1 or any(
        k in n
        for k in ("matrix", "rotation", "scale", "translation", "children")
        for n in doc["nodes"]
    ):
        raise ValueError("Expected one native scan in an identity node hierarchy")
    (prim,) = doc["meshes"][nodes[0]["mesh"]]["primitives"]
    if prim.get("mode", 4) != 4:
        raise ValueError("Expected a triangle scan")
    gltf_to_blender = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    basis = np.asarray(frame)[:3, :3] @ gltf_to_blender

    def vector(name):
        return accessor(doc, blob, prim["attributes"][name]) @ basis.T

    xyz = vector("POSITION") + np.asarray(frame)[:3, 3]
    normals = vector("NORMAL")
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    return (
        xyz.astype("f4"),
        normals.astype("f4"),
        accessor(doc, blob, prim["indices"]).reshape(-1, 3),
    )


def supports(points, normals, landmarks):
    """Disjoint bare-skin areas in the signed anatomical frame; exclude sockets and hairline."""

    def center(key):
        return landmarks[key].reshape(-1, 3).mean(0)

    eyes = np.array([center("crv_iris_l"), center("crv_iris_r")])
    mid = eyes.mean(0)
    span = np.linalg.norm(eyes[0] - eyes[1])
    x, y, z = ((points - mid) / span).T
    ny = np.abs(y)
    lip_z = (center("pt_lip_upper_inner_m")[2] - mid[2]) / span
    forward = normals[:, 0] > 0.35
    cheek = (
        forward
        & (ny > 0.38)
        & (ny < 0.86)
        & (z < -0.28)
        & (z > lip_z + 0.13)
        & (x > -0.32)
    )
    nose = forward & (ny < 0.26) & (z < -0.12) & (z > -0.91) & (x > 0.12)
    ears = (
        (ny > 1.03)
        & (z < -0.08)
        & (z > -0.93)
        & (x < -0.82)
        & (x > -1.68)
        & (np.abs(normals[:, 1]) > 0.55)
    )
    neck = (ny < 0.64) & (z < lip_z - 0.80) & (z > lip_z - 1.10) & forward & (x < -0.37)
    return dict(cheeks=cheek, nose=nose, ears=ears, neck=neck)


def icp(target, normal, donor, donor_normal, weights, seed_scale=1.0, allow_scale=True):
    """Fit donor to target. Query in donor space to keep its KD tree immutable."""
    tree = cKDTree(donor)
    rotation = np.eye(3)
    scale = seed_scale

    # Nose tips give the initial translation without relying on either haircut's bounds.
    tip = target[np.argmax(target[:, 0])]
    translation = tip - donor[np.argmax(donor[:, 0])] * scale
    for stage in [True, False] if allow_scale else [False]:
        for _ in range(60):
            q = (target - translation) @ rotation / scale
            _, ids = tree.query(q, workers=6)
            p = donor[ids] @ rotation.T * scale + translation
            n = donor_normal[ids] @ rotation.T
            err = np.einsum("ij,ij->i", p - target, n)
            agree = np.einsum("ij,ij->i", normal, n)
            keep = (agree > 0.55) & (np.linalg.norm(p - target, axis=1) < 0.025)
            if keep.sum() < 30:
                raise ValueError("Insufficient skin correspondence for rigid alignment")
            sigma = max(0.0006, np.median(np.abs(err[keep])) * 1.48)
            w = np.sqrt(weights[keep] / (1 + (err[keep] / (2.38 * sigma)) ** 2))
            pivot = np.average(p[keep], axis=0, weights=w * w)
            v = p[keep] - pivot
            A = np.column_stack((np.cross(v, n[keep]), n[keep]))
            if stage:
                A = np.column_stack((A, (v * n[keep]).sum(1)))
            delta = np.linalg.lstsq(A * w[:, None], -err[keep] * w, rcond=None)[0]
            r = Rotation.from_rotvec(delta[:3]).as_matrix()
            s = float(np.clip(1 + delta[6], 0.97, 1.03)) if stage else 1.0
            if not 0.75 < scale * s < 1.35:
                raise ValueError("Unit calibration diverged")
            rotation = r @ rotation
            translation = pivot + delta[3:6] + (translation - pivot) @ r.T * s
            scale *= s
            if np.max(np.abs(delta)) < 2e-6:
                break
    return scale, rotation, translation


def registration(folder, floor, haired):
    folder, floor, haired = map(Path, (folder, floor, haired))
    folder.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((floor / "pass.json").read_text())
    frame = json.loads((floor / "input/export.json").read_text())["frame"]
    bare_path = Path(manifest["source"])
    checksums = {
        k: digest(f)
        for k, f in dict(
            bare=bare_path, haired=haired, dna=floor / "veteran_head.dna"
        ).items()
    }
    if checksums["bare"] != manifest["source_sha256"]:
        raise ValueError("Bare scan differs from the approved scan")
    bare, bn, _ = scan(bare_path, frame)
    donor, dn, _ = scan(haired, frame)
    with np.load(floor / "scan-landmarks.npz") as lm:
        mask = supports(bare, bn, lm)
    rng = np.random.default_rng(47291)
    train, hold, names = [], [], []
    for name, area in mask.items():
        ids = np.flatnonzero(area)
        ids = rng.permutation(ids)
        if len(ids) < 100:
            raise ValueError("Empty registration support: " + name)
        split = len(ids) // 2
        train.extend(ids[: min(split, 7000)])
        valid = ids[split : split + 5000]
        hold.extend(valid)
        names.extend([name] * len(valid))
    train, hold = map(np.asarray, (train, hold))
    # Uniform dimensional normalization precedes the final six-DOF solve.
    scale, r, t = icp(bare[train], bn[train], donor[::4], dn[::4], np.ones(len(train)))
    tree = cKDTree(donor)
    _, near = tree.query((bare[hold] - t) @ r / scale, workers=8)
    sep = (
        np.abs(
            ((bare[hold] - (donor[near] @ r.T * scale + t)) * (dn[near] @ r.T)).sum(1)
        )
        * 1000
    )
    names = np.array(names)
    stats = {}
    for key in [*mask, "all"]:
        values = sep if key == "all" else sep[names == key]
        stats[key] = dict(
            count=len(values),
            p50_mm=float(np.median(values)),
            p95_mm=float(np.percentile(values, 95)),
            within_1mm_fraction=float(np.mean(values < 1)),
        )
    result = dict(
        inputs=checksums,
        bare=str(bare_path),
        haired=str(haired),
        floor=str(floor),
        unit_scale=scale,
        rotation=r.tolist(),
        translation_m=t.tolist(),
        frame=frame,
        held_out_point_to_plane=stats,
        metric="absolute held-out skin-to-nearest-donor tangent plane",
        training_count=len(train),
    )
    (folder / "registration.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        folder / "skin-residuals.npz", points=bare[hold], regions=names, distance_mm=sep
    )
    return result
