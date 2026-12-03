"""Trim existing artist follicles with visibility-weighted registered photographs."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from ..skin_transfer import cast
from ..strand_binding import triangle_feet, unit
from .corridors import Skin, surface


def sample_masks(skin, feet, hosts, cameras, masks):
    weight = np.zeros(len(feet))
    total = np.zeros(len(feet))
    normal = skin.normals[hosts]
    for view, path in masks.items():
        cam = cameras[view]
        axis = unit(np.asarray(cam["toward_camera"], float))
        m = np.asarray(cam["projection"])
        xy = feet @ m[:, :3].T + m[:, 3]
        with Image.open(path) as im:
            if im.size != tuple(cam["size"]):
                raise ValueError(f"Photo trim mask differs from the {view} sensor")
            image = np.asarray(im.convert("L"), dtype=float) / 255
        inside = ((xy >= 0) & (xy <= np.array(cam["size"]) - 1)).all(axis=1)
        blockers, _, _ = cast(
            skin.scene, feet + normal * 0.00005, np.broadcast_to(axis, feet.shape)
        )
        w = (blockers < 0) * inside * np.maximum(0.0, normal @ axis) ** 2
        total += w * map_coordinates(
            image, xy.T[::-1], order=1, mode="nearest", prefilter=False
        )
        weight += w
    return np.divide(total, weight, out=np.ones_like(total), where=weight > 1e-5).clip(
        0, 1
    )


def apply(root, cfg):
    rest = surface(cfg)
    skin = Skin(rest["xyz"], rest["triangles"])
    cameras = json.loads(Path(cfg["cameras"]).read_text())
    for layer in cfg["layers"]:
        masks = layer.get("photo_masks")
        if not masks:
            continue
        if layer["role"] != "facial":
            raise ValueError("Photographic follicle trims require a facial curve layer")
        for name in layer["objects"]:
            with np.load(root / "geometry" / (name + ".npz")) as z:
                xyz = z["xyz"]
                count = z["counts"]
                roots = xyz[np.cumsum(count) - count]
            with np.load(root / "source-bindings" / (name + ".npz")) as z:
                hosts = z["host"]
            feet, _ = triangle_feet(roots, skin.v[skin.t[hosts]])
            density = sample_masks(skin, feet, hosts, cameras, masks)
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
            keep = np.random.default_rng(seed).random(len(roots)) < density
            if not keep.any():
                raise ValueError(f"Photo masks remove every follicle in {name}")
            np.save(root / "corridors" / (name + "-photo.npy"), keep)
