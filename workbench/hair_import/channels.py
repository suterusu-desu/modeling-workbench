"""Normalize real card atlases and UV0 together for Bureau's decreasing-V fibre axis."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

from ..trials import fingerprint

# These transforms operate in GLTF texture coordinates, origin upper left.
TRANSFORMS = {
    "-v": (None, [[1, 0], [0, 1]], [0, 0]),
    "+v": (Image.Transpose.FLIP_TOP_BOTTOM, [[1, 0], [0, -1]], [0, 1]),
    "+u": (Image.Transpose.ROTATE_90, [[0, 1], [-1, 0]], [0, 1]),
    "-u": (Image.Transpose.ROTATE_270, [[0, -1], [1, 0]], [1, 0]),
}


def uv_transform(uv, direction):
    _, matrix, translation = TRANSFORMS[direction]
    return np.asarray(uv) @ np.asarray(matrix).T + translation


def image_channel(spec, kind):
    spec = {"file": spec} if isinstance(spec, str) else spec
    with Image.open(spec["file"]) as opened:
        image = opened.copy()
    if kind in {"normal", "tangent"}:
        image = image.convert("RGB")
        if spec.get("convention", "opengl").lower() == "directx":
            r, g, b = image.split()
            image = Image.merge("RGB", (r, ImageOps.invert(g), b))
    elif kind != "color":
        if "component" in spec:
            image = image.getchannel(spec["component"].upper())
        elif len(image.getbands()) != 1:
            raise ValueError(f"Specify the packed {kind} channel")
        if spec.get("invert"):
            if image.mode.startswith("I;16"):
                image = Image.fromarray(65535 - np.asarray(image, dtype=np.uint16))
            else:
                image = ImageOps.invert(image)
    return image


def observed_axis(root, alpha):
    r = np.asarray(
        root.convert("F").resize((256, 256), Image.Resampling.BILINEAR), float
    )
    weight = np.asarray(
        alpha.convert("F").resize((256, 256), Image.Resampling.BILINEAR), float
    )
    weight /= max(weight.max(), 1.0e-10)
    sm = gaussian_filter(weight, 1.5)
    fields = gaussian_filter(r * weight, 1.5) / np.maximum(sm, 1.0e-5)
    dy, dx = np.gradient(fields)
    valid = (sm > 0.30) & (weight > 0.24)
    gradients = np.stack((dx[valid], dy[valid]), axis=1)
    if not len(gradients):
        raise ValueError("No covered atlas pixels")
    length = np.linalg.norm(gradients, axis=1)
    significant = length > max(np.percentile(length, 35), 1e-7)
    if not significant.any():
        raise ValueError("Root map has no observable direction")
    direction = gradients[significant] / length[significant, None]
    mean = direction.mean(0)
    axis = int(np.argmax(abs(mean)))
    sign = 1 if mean[axis] > 0 else -1
    return (
        ("+" if sign == 1 else "-") + "uv"[axis],
        float(sign * mean[axis]),
        int(len(direction)),
    )


def normalize(specs, dst, *, direction=None, melanin=0.965, redness=0.025):
    from .pigment import card_srgb

    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if not {"alpha", "root"} <= specs.keys() or not (
        {"normal", "tangent"} & specs.keys()
    ):
        raise ValueError("Supply the coverage, root-to-tip and normal or tangent maps")
    images = {k: image_channel(v, k) for k, v in specs.items()}
    measured, coherence, used = observed_axis(images["root"], images["alpha"])
    if direction is None:
        if coherence < 0.38:
            raise ValueError(
                "Ambiguous flow. Split mixed atlases by material or declare the measured source axis."
            )
        direction = measured
    elif direction not in TRANSFORMS or (coherence >= 0.38 and direction != measured):
        raise ValueError("Declared flow conflicts with the observed root atlas")
    op, a, _ = TRANSFORMS[direction]
    # Image data normals and flow use an OpenGL tangent basis with local +Y up.
    basis = np.diag([1, -1])
    vec = basis @ np.array(a) @ basis
    if "color" not in images:
        images["color"] = Image.new(
            "RGB", images["alpha"].size, card_srgb(melanin, redness)
        )
    size = tuple(map(max, zip(images["color"].size, images["alpha"].size)))
    images["color"] = (
        images["color"].convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    )
    images["color"].putalpha(images["alpha"].convert("L").resize(images["color"].size))
    record = {}
    for name, raw in images.items():
        im = raw.transpose(op) if op is not None else raw
        if name in {"normal", "tangent"}:
            channels = im.split()

            def channel(j):
                i = int(np.argmax(abs(vec[j])))
                return channels[i] if vec[j, i] > 0 else ImageOps.invert(channels[i])

            # Serialized UVs are top-origin. The deployed bitangent is +dP/dV,
            # opposite the image-space OpenGL +Y used by the source shader.
            im = Image.merge(
                "RGB", (channel(0), ImageOps.invert(channel(1)), channels[2])
            )
        path = dst / (name + ".png")
        im.save(path)
        record[name] = {
            "file": path.name,
            "size": list(im.size),
            "sha256": fingerprint(path),
        }
    with Image.open(dst / "root.png") as rr, Image.open(dst / "alpha.png") as aa:
        axis, c, _ = observed_axis(rr, aa)
    if coherence >= 0.38 and axis != "-v":
        raise ValueError("Normalized card flow failed readback")
    result = {
        "source_axis": direction,
        "source_observed": measured,
        "coherence": coherence,
        "covered_samples": used,
        "runtime_axis": "-v",
        "vector_basis": "T, cross(N,T)*w, N in serialized UV0",
        "observed_after": axis,
        "coherence_after": c,
        "channels": record,
    }
    (dst / "channels.json").write_text(json.dumps(result, indent=2))
    return result


def material_maps(cfg):
    return cfg.get("atlases") or {"default": {"channels": cfg["card_maps"]}}


def prepare(path, destination=None):
    from .asset_scene import load_case

    root, cfg = load_case(path)
    dst = Path(destination) if destination else root / "deployment"
    return {
        name: normalize(
            spec["channels"],
            dst / "atlases" / name,
            direction=spec.get("source_axis"),
            melanin=spec.get("melanin", 0.965),
            redness=spec.get("redness", 0.025),
        )
        for name, spec in material_maps(cfg).items()
    }
