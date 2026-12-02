"""Carry one artist-edited Blender strip rig into an isolated qualification case."""

import argparse
from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint, run_native
from .layered_optics import LAYERS


def read_meshes(source, output):
    import bpy

    from .layered_curves import readback

    source, output = Path(source), Path(output)
    with np.load(source / "ribbon-rig.npz") as archive:
        rig = dict(archive)
    base_hash = fingerprint(source / "ribbon-rig.npz")
    edited = rig["surface"].copy()
    for j, name in enumerate(LAYERS):
        rows = np.flatnonzero(rig["layer"] == j)
        obj = bpy.data.objects[name + " · ribbon strips"]
        if obj["rig_sha256"] != base_hash:
            raise ValueError("The scene references another strip rig")
        shape = edited[rows].shape
        xyz = np.empty(np.prod(shape), "f4")
        obj.data.vertices.foreach_get("co", xyz)
        edited[rows] = xyz.reshape(shape)
    if not np.array_equal(edited[:, 0], rig["surface"][:, 0]):
        raise ValueError("A strip root moved off its calibrated attachment")
    change = np.linalg.norm(edited - rig["surface"], axis=-1)
    rig.update(surface=edited, centerlines=edited[:, :, edited.shape[2] // 2])
    np.savez_compressed(output / "ribbon-rig.npz", **rig)
    guides = output / "layer-guides.npz"
    readback(source, guides)
    with np.load(guides) as arc:
        data = dict(arc)
    data["rig_sha256"] = fingerprint(output / "ribbon-rig.npz")
    np.savez_compressed(guides, **data)
    json_file(
        output / "artist-edit.json",
        {
            "original_rig": base_hash,
            "edited_rig": str(data["rig_sha256"]),
            "scene_sha256": fingerprint(bpy.data.filepath),
            "max_displacement_mm": float(change.max() * 1000),
            "changed_strips": int((change.max(axis=(1, 2)) > 0).sum()),
            "root_positions_exact": True,
        },
    )


def import_edit(source, scene, output):
    from .layered_trial import initialize

    if output.exists() and any(output.iterdir()):
        raise ValueError("An artist edit requires a fresh case directory")
    initialize(source, output)
    run_native(
        scene,
        "from workbench.hair_engine.ribbon_edit import read_meshes;read_meshes(*sys.argv[-2:])",
        [source, output],
        threads=4,
        timeout=180,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "scene", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    import_edit(args.source.resolve(), args.scene.resolve(), args.output.resolve())
