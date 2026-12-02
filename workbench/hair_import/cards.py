"""Interchange for native card geometry and linear strand atlases."""

import json
import struct
from pathlib import Path

import numpy as np


def read_card(path):
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"CRD1":
            raise ValueError("Unknown card mesh format")
        arrays = []
        for dtype, width in (
            ("<f4", 3),
            ("<f4", 3),
            ("<f4", 3),
            ("<f4", 1),
            ("<f4", 2),
            ("<i4", 1),
        ):
            length = stream.read(4)
            if len(length) != 4:
                raise ValueError("Missing native card array")
            count = struct.unpack("<I", length)[0]
            if count * width * 4 > Path(path).stat().st_size - stream.tell():
                raise ValueError("Truncated native card array")
            data = np.fromfile(stream, dtype, count * width)
            arrays.append(data.reshape(-1, width) if width > 1 else data)
        if stream.read(1):
            raise ValueError("Unexpected card payload")
    points, normals, tangents, signs, uv, indices = arrays
    if (
        not len(indices)
        or len(indices) % 3
        or indices.min() < 0
        or indices.max() >= len(points)
        or any(len(a) != len(points) for a in arrays[1:5])
        or any(not np.all(np.isfinite(a)) for a in arrays[:5])
    ):
        raise ValueError("Invalid native card topology or vertex attributes")
    return points, normals, tangents, signs, uv, indices.reshape(-1, 3)


def unpack_atlas(directory):
    """Decode UE compact card textures and retain their unmodified packed sources."""
    from PIL import Image, ImageOps
    from scipy.ndimage import sobel

    from .pigment import card_srgb

    root = Path(directory)
    records = json.loads((root / "card-assets.json").read_text())
    results = {}
    for rec in records:
        slots = rec["textures"]
        key = tuple(s["file"] if s else None for s in slots)
        if key in results:
            continue
        if rec["layout"] != 2:
            raise ValueError(
                f"Unsupported UE card layout {rec['layout']}; original textures retained"
            )
        prefix = Path(slots[0]["file"]).stem
        out = root / prefix
        out.mkdir(exist_ok=True)
        images = [Image.open(root / s["file"]).convert("RGBA") for s in slots[:2]]
        tangent, attribute = images
        alpha, depth, seed, _ = attribute.split()
        tangent.convert("RGB").save(out / "tangent.png")
        red, green, blue, _ = tangent.split()
        Image.merge("RGB", (red, ImageOps.invert(green), blue)).save(
            out / "tangent-opengl.png"
        )
        tangent.getchannel("A").save(out / "root.png")
        for image, name in ((alpha, "alpha"), (depth, "depth"), (seed, "id")):
            image.save(out / (name + ".png"))
        # UE compact cards contain a tangent and depth field. Make an interchange
        # normal from the depth gradient only where the atlas covers a strand.
        z = np.array(depth, dtype="f4") / 255
        gy = sobel(z, axis=0, mode="nearest") / 8
        gx = -sobel(z, axis=1, mode="nearest") / 8
        weight = np.asarray(alpha, dtype="f4") / 255
        gx *= weight
        gy *= weight
        nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
        rgb = np.stack((gx * nz, gy * nz, nz), axis=-1)
        Image.fromarray(np.rint(127.5 * (rgb + 1)).astype("u1")).save(
            out / "normal.png"
        )
        rgba = Image.new("RGBA", alpha.size, card_srgb() + (255,))
        rgba.putalpha(alpha)
        rgba.save(out / "colour-coverage.png")
        results[key] = {
            "folder": prefix,
            "layout": 2,
            "source": key,
            "alpha": "coverage R",
            "depth": "depth G",
            "id": "native strand seed B",
            "root": "native root-to-tip CoordU A",
            "tangent": "native tangent RGB",
            "normal": "derived from native depth and coverage; OpenGL tangent space",
            "coverage_size": alpha.size,
            "tangent_size": tangent.size,
        }
    record = list(results.values())
    (root / "channels.json").write_text(json.dumps(record, indent=2))
    return record
