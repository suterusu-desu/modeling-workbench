"""Pack the MIT ICT Light OBJ files at the revision in workbench/ict/NOTICE.md."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def positions(lines):
    # ICT uses centimetres, +Z forward, +Y up. Blender uses -Y forward, +Z up.
    xyz = np.asarray(
        [s.split()[1:4] for s in lines if s.startswith("v ")], dtype=np.float32
    )
    xyz = xyz[:, [0, 2, 1]] * 0.01
    xyz[:, 1] *= -1
    return xyz


def pack(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    lines = (source / "generic_neutral_mesh.obj").read_text().splitlines()
    basis = positions(lines)
    uv = np.asarray([s.split()[1:3] for s in lines if s.startswith("vt ")], np.float32)
    corners, texcoords, sizes = [], [], []
    for line in lines:
        if line.startswith("f "):
            face = [token.split("/") for token in line.split()[1:]]
            sizes.append(len(face))
            corners.extend(int(pair[0]) - 1 for pair in face)
            texcoords.extend(int(pair[1]) - 1 for pair in face)
    landmarks = json.loads((source / "vertex_indices.json").read_text())[
        "idx_to_landmark_verts"
    ]
    arrays = {
        "basis": basis,
        "uv": uv,
        "corners": np.array(corners, "u2"),
        "texcoords": np.array(texcoords, "u2"),
        "sizes": np.array(sizes, "u1"),
        "landmarks": np.array(landmarks, "i4"),
    }
    shapes = {}
    for path in sorted(source.glob("*.obj")):
        if path.stem.startswith(("generic_", "identity", "Pupil", "cheekRaiser")):
            continue
        name = path.stem.replace("_L", "Left").replace("_R", "Right")
        delta = positions(path.read_text().splitlines()) - basis
        if path.stem.startswith(("cheekPuff_", "browInnerUp_")):
            name = path.stem.split("_")[0]
        shapes[name] = shapes.get(name, 0) + delta
    # Light has tongue geometry but no tongueOut expression. Identify the mobile
    # dorsal tongue inside the lower dental arch, rolling the tip over the lower lip.
    # Coordinates here are metres in the original published neutral topology.
    tongue = np.arange(14062, 17039)
    x, y, z = basis[tongue].T
    mask = np.clip(1 - (abs(x) / 0.023) ** 4, 0, 1) * np.clip(
        (-y - 0.030) / 0.052, 0, 1
    )
    mask *= np.clip((-0.020 - z) / 0.012, 0, 1)
    delta = np.zeros_like(basis)
    delta[tongue, 1] = -0.050 * mask
    delta[tongue, 2] = -0.003 * mask
    shapes["tongueOut"] = delta
    for name, delta in shapes.items():
        active = np.flatnonzero(np.abs(delta).max(axis=1) > 1e-7)
        arrays[name + "_idx"] = active.astype("u2")
        arrays[name] = delta[active].astype("f4")
    assert len(shapes) == 52 and len(basis) == 26719
    np.savez_compressed(dest / "light.npz", **arrays)
    shutil.copyfile(source / "LICENSE", dest / "LICENSE")
    shutil.copyfile(source / "CREDITS.md", dest / "CREDITS.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.source, args.destination)
