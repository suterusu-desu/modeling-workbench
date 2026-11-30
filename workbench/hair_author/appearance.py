"""Reference-measured dark hair calibration on an isolated Cycles fiber swatch."""

import json
from pathlib import Path

import numpy as np

from ..trials import run_native

LUMA = np.array([0.2126, 0.7152, 0.0722])


def linear(rgb):
    x = np.asarray(rgb, dtype=float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def features(rgb, mask):
    """Robust optical bands, excluding mixed-alpha boundary and empty pixels."""
    from scipy import ndimage as ndi

    rgb = np.asarray(rgb, dtype=float)
    mask = np.asarray(mask, bool)
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("No measured hair pixels")
    # Limit the fit to the interior, excluding silhouette/background anti-alias.
    y, x = np.where(mask)
    size = max(1, min(np.ptp(x), np.ptp(y)))
    core = ndi.distance_transform_edt(mask) > max(1.3, 0.011 * size)
    samples = rgb[core]
    if len(samples) < 24:
        raise ValueError("Hair crop has insufficient interior coverage")
    f = samples @ LUMA
    q = np.quantile(f, [0.08, 0.18, 0.35, 0.6, 0.82, 0.93, 0.97])

    def band(lo, hi):
        v = samples[(f >= lo) & (f <= hi)]
        return np.median(v if len(v) else samples, axis=0).tolist()

    med = band(q[2], q[3])
    high = band(q[5], q[6])
    # Half-prominence coverage is dimensionless; rim width in reference pixels
    # below is a descriptive measurement, since light geometry is unknown.
    level = (q[6] + np.median(f)) * 0.5
    br = core & (rgb @ LUMA >= level)
    dt = ndi.distance_transform_edt(br)
    ridge = br & (dt >= ndi.maximum_filter(dt, 3)) & (dt > 0)
    peak = 2 * dt[ridge]
    core_lin = linear(med)
    return {
        "pixels": len(samples),
        "core_srgb": med,
        "valley_srgb": band(q[0], q[1]),
        "highlight_srgb": high,
        "linear_chromaticity": (core_lin / max(1e-10, core_lin.sum())).tolist(),
        "valley_to_core_levels": float(np.median(f) - q[0]),
        "highlight_minus_core_levels": float(q[5] - np.median(f)),
        "highlight_half_prominence_fraction": float(np.mean(f >= level)),
        "highlight_full_width_px_p50": float(np.median(peak)) if len(peak) else 0.0,
        "core_red_minus_blue_levels": float(med[0] - med[2]),
    }


def portrait_optics(
    folder,
    views=(
        "front",
        "three-quarter",
        "front-right",
        "left-profile",
        "right-profile",
        "back",
        "top-part",
    ),
):
    """Audit the actual visible groom independently in each of the approved rigs."""
    from PIL import Image
    from .geometry import digest

    folder = Path(folder)
    output = {}
    for rig in ("overcast", "raking"):
        rows = {}
        for view in views:
            path = folder / rig / (view + ".png")
            matte = folder / rig / (view + "-alpha.png")
            rgb = np.asarray(Image.open(path).convert("RGB"))
            alpha = np.asarray(Image.open(matte).convert("RGBA"))[:, :, 3]
            mask = alpha > 235
            sample = features(rgb, mask)
            core = float(np.dot(sample["core_srgb"], LUMA))
            high = float(np.dot(sample["highlight_srgb"], LUMA))
            rows[view] = {
                "core": core,
                "highlight": high,
                "core_srgb": sample["core_srgb"],
                "highlight_srgb": sample["highlight_srgb"],
                "above_175_fraction": float(np.mean((rgb[mask] @ LUMA) >= 175)),
                "beauty_sha256": digest(path),
                "matte_sha256": digest(matte),
                "in_requested_bands": 32 <= core <= 44 and 85 <= high <= 125,
            }
        output[rig] = rows
    return output


def material(data):
    import math

    import bpy

    m = bpy.data.materials.new(data["name"])
    m.use_nodes = True
    m.node_tree.nodes.clear()
    h = m.node_tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.model = data["model"]
    h.parametrization = data["parameterization"]
    for key, value in {
        "Roughness": data["roughness"],
        "Radial Roughness": data["radial_roughness"],
        "IOR": data.get("ior", 1.55),
        "Coat": data.get("coat", 0.0),
        "Offset": math.radians(3),
        "Random Color": 0,
        "Random Roughness": 0,
    }.items():
        if h.inputs.get(key) is not None:
            h.inputs[key].default_value = value
    if data["parameterization"] == "COLOR":
        h.inputs["Color"].default_value = [*data["linear_reflectance"], 1.0]
    else:
        h.inputs["Melanin"].default_value = data["melanin"]
        h.inputs["Melanin Redness"].default_value = data["redness"]
    surface = h.outputs[0]
    if data.get("wet_interface"):
        # Unpigmented air/water reflection on the outer cuticle. The Fresnel
        # mix conserves energy and samples the actual two studio environments.
        tree = m.node_tree
        film = tree.nodes.new("ShaderNodeBsdfGlossy")
        film.inputs["Color"].default_value = (1, 1, 1, 1)
        film.inputs["Roughness"].default_value = data["wet_interface"]
        fresnel = tree.nodes.new("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = 1.333
        layer = tree.nodes.new("ShaderNodeMixShader")
        tree.links.new(fresnel.outputs[0], layer.inputs[0])
        tree.links.new(surface, layer.inputs[1])
        tree.links.new(film.outputs[0], layer.inputs[2])
        surface = layer.outputs[0]
    m.node_tree.links.new(
        surface, m.node_tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"]
    )
    return m


def native_swatches(folder):
    """A standalone curved fiber tress. No character geometry is loaded."""
    import bpy

    folder = Path(folder)
    cfg = json.loads((folder / "swatch-input.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = cfg.get("samples", 40)
    s.cycles.use_denoising = False
    s.cycles.seed = 412
    s.cycles.use_animated_seed = False
    s.cycles_curves.shape = "THICK"
    s.render.film_transparent = True
    s.render.resolution_x = s.render.resolution_y = 224
    s.render.resolution_percentage = 100
    s.view_settings.view_transform = "Standard"
    s.render.image_settings.color_mode = "RGBA"
    world = bpy.data.worlds.new("Neutral studio")
    s.world = world
    world.use_nodes = True
    w = world.node_tree.nodes.get("Background")
    w.inputs[0].default_value = (1, 1, 1, 1)
    w.inputs[1].default_value = cfg.get("world_strength", 0.16)

    def look(o):
        o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler()

    c = bpy.data.cameras.new("Swatch orthographic")
    camera = bpy.data.objects.new("Camera", c)
    s.collection.objects.link(camera)
    camera.location = (0, -0.11, 0.004)
    look(camera)
    s.camera = camera
    c.type = "ORTHO"
    c.ortho_scale = 0.029
    c.clip_start = 0.001
    key = bpy.data.lights.new("Neutral softbox", "AREA")
    key.shape = "RECTANGLE"
    key.size = 0.027
    key.size_y = cfg.get("softbox_height_m", 0.008)
    key.energy = cfg["softbox_watts"]
    key.color = (1, 1, 1)
    lamp = bpy.data.objects.new("Softbox", key)
    s.collection.objects.link(lamp)
    lamp.location = (-0.025, -0.054, 0.042)
    look(lamp)
    rng = np.random.default_rng(239)
    t = np.linspace(0, 1, 64)[None, :]
    # Staggered fiber depths across a millimetre-scale tress. Its slight arc
    # presents a range of fiber/light angles in the same fixed portrait.
    layers = cfg.get("layers", 3)
    radius = cfg.get("half_width_m", 0.009)
    x = np.tile(np.linspace(-radius, radius, 128), layers) + rng.normal(
        0, 0.00004, 128 * layers
    )
    layer = np.repeat(np.arange(layers), 128)
    p = np.empty((len(x), t.shape[1], 3), np.float32)
    p[:, :, 0] = x[:, None] + 0.0018 * np.sin(2 * np.pi * t + 0.4 * x[:, None] / 0.009)
    tilt = (
        0.37 * x / radius
        + 0.105 * np.sin(8 * x / radius)
        + rng.normal(0, 0.012, len(x))
    )
    p[:, :, 1] = (
        -cfg.get("curve_depth_m", 0.0031) * np.sin(np.pi * t + tilt[:, None])
        + 0.0014 * (x[:, None] / 0.009) ** 2
        + layer[:, None] * 0.00009
        + rng.normal(0, 0.000025, (len(x), 1))
    )
    p[:, :, 2] = 0.013 - 0.026 * t
    r = rng.uniform(37e-6, 54e-6, (len(x), 1)) * (1 - 0.3 * t)
    hair = bpy.data.hair_curves.new("Swatch fibers")
    hair.add_curves([p.shape[1]] * len(p))
    hair.position_data.foreach_set("vector", p.ravel())
    hair.set_types(type="CATMULL_ROM")
    attr = hair.attributes.new("radius", "FLOAT", "POINT")
    attr.data.foreach_set("value", r.astype("f4").ravel())
    obj = bpy.data.objects.new("Physical swatch", hair)
    s.collection.objects.link(obj)
    for entry in cfg["variants"]:
        mat = material(entry)
        hair.materials.clear()
        hair.materials.append(mat)
        s.render.filepath = str(folder / (entry["name"] + ".png"))
        bpy.ops.render.render(write_still=True)


def candidate_inputs(target):
    core = np.array(target["core_srgb"])
    # Use the measured near-neutral channel ratios as the prior; brightness is fit
    # on actual fixed-light renders. Blender COLOR takes linear reflectance.
    k = linear(core)
    ratio = np.clip(k / max(k.mean(), 1e-7), 0.76, 1.23)
    base = {
        "name": "legacy",
        "model": "CHIANG",
        "parameterization": "MELANIN",
        "roughness": 0.32,
        "radial_roughness": 0.34,
        "melanin": 0.82,
        "redness": 0.15,
    }
    out = [base, {**base, "name": "legacy-repeat"}]
    for model in ("CHIANG", "HUANG"):
        for rough, tone in (
            (0.17, 0.0025),
            (0.22, 0.007),
            (0.29, 0.015),
            (0.21, 0.022),
            (0.235, 0.0095),
            (0.255, 0.0105),
        ):
            # Inverse shading is measured below. Neutral reflected ribbons remain
            # dielectric; no orange scattering is painted into the highlight.
            out.append(
                {
                    "name": f"{model.lower()}-{len(out)}",
                    "model": model,
                    "parameterization": "COLOR",
                    "roughness": rough,
                    "radial_roughness": rough + 0.045,
                    "linear_reflectance": (tone * ratio).tolist(),
                }
            )
    return out


def cost(a, b):
    val = lambda k: float(np.mean(np.abs(np.array(a[k]) - b[k])))
    return (
        0.65 * val("core_srgb")
        + 0.35 * val("valley_srgb")
        + 0.28 * val("highlight_srgb")
        + 1.25 * val("core_red_minus_blue_levels")
        + 55 * val("highlight_half_prominence_fraction")
    )


def representative(rgb, mask):
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, uniform_filter

    y, x = np.where(mask)
    ww = min(np.ptp(x), np.ptp(y))
    side = max(16, int(ww * 0.24))
    lum = rgb @ LUMA
    sigma = np.sqrt(
        np.maximum(
            0, uniform_filter(lum**2, size=side) - uniform_filter(lum, size=side) ** 2
        )
    )
    dist = distance_transform_edt(mask)
    eligible = dist >= min(dist.max() * 0.8, side * 0.71)
    iy, ix = np.unravel_index(np.where(eligible, sigma, -1).argmax(), mask.shape)
    r = side // 2
    return Image.fromarray(rgb).crop((ix - r, iy - r, ix + r, iy + r))


def calibrate(folder):
    """Fit measured face/back hair in a common real Cycles lighting and camera rig."""
    from PIL import Image, ImageDraw

    from ..blender import executable
    from .geometry import digest

    folder = Path(folder)
    out = folder / "appearance"
    out.mkdir(exist_ok=True)
    case = json.loads((folder / "case.json").read_text())
    source = {
        k: {
            "reference": digest(case["references"][k]),
            "mask": digest(folder / "refs" / (k + "_mask.png")),
        }
        for k in ("face", "back")
    }
    source["code"] = digest(__file__)
    binary = Path(executable())
    source["blender"] = [str(binary), binary.stat().st_size, binary.stat().st_mtime_ns]
    receipt = folder / "appearance-calibration.json"
    sheetfile = folder / "appearance-swatch.png"
    if receipt.exists() and sheetfile.exists():
        previous = json.loads(receipt.read_text())
        if previous.get("source") == source and previous.get("swatch_sha256") == digest(
            sheetfile
        ):
            return previous
    measured = {}
    patches = []
    for view in ("face", "back"):
        rgb = np.asarray(Image.open(case["references"][view]).convert("RGB"))
        mask = (
            np.asarray(Image.open(folder / "refs" / (view + "_mask.png")).convert("L"))
            > 127
        )
        measured[view] = features(rgb, mask)
        patches.append(representative(rgb, mask))
    target = {
        k: np.mean([np.asarray(r[k]) for r in measured.values()], axis=0).tolist()
        for k in measured["face"]
    }
    variants = candidate_inputs(target)
    config = {
        "variants": variants,
        "softbox_watts": 0.105,
        "world_strength": 0.105,
        "softbox_height_m": 0.0025,
        "curve_depth_m": 0.0105,
        "half_width_m": 0.0065,
        "layers": 4,
    }
    (out / "swatch-input.json").write_text(json.dumps(config))
    run_native(
        None,
        "from workbench.hair_author.appearance import native_swatches;native_swatches(sys.argv[-1])",
        [out],
        timeout=90,
        threads=7,
    )
    stats = {}
    for entry in variants:
        rgba = np.asarray(Image.open(out / (entry["name"] + ".png")).convert("RGBA"))
        rgb = rgba[:, :, :3]
        inside = rgba[:, :, 3] > 222
        stats[entry["name"]] = features(rgb, inside)
    selected = min(variants[2:], key=lambda v: cost(stats[v["name"]], target))
    final = out / "qualified"
    final.mkdir(exist_ok=True)
    final_input = {**config, "samples": 160, "variants": [*variants[:2], selected]}
    (final / "swatch-input.json").write_text(json.dumps(final_input))
    run_native(
        None,
        "from workbench.hair_author.appearance import native_swatches;native_swatches(sys.argv[-1])",
        [final],
        timeout=90,
        threads=7,
    )
    for v in final_input["variants"]:
        rgba = np.asarray(Image.open(final / (v["name"] + ".png")).convert("RGBA"))
        stats[v["name"]] = features(rgba[:, :, :3], rgba[:, :, 3] > 222)
    m = selected
    scores = {k: cost(v, target) for k, v in stats.items()}
    from ..strand_lss import MATERIAL

    nv = dict(MATERIAL)
    nv.update(
        baseColor=m["linear_reflectance"],
        melanin=0.98,
        melaninRedness=0.0,
        longitudinalRoughness=m["roughness"],
        azimuthalRoughness=m["radial_roughness"],
        diffuseReflectionTint=m["linear_reflectance"],
    )
    result = {
        "fit_views": ["face", "back"],
        "source": source,
        "method": "Eroded source hair interiors; equal weighting per view; physical Cycles calibrated swatches in fixed neutral studio.",
        "source_measurements": measured,
        "target": target,
        "cycles": m,
        "NV_materials_hair": nv,
        "NV_color_mode": "Use direct baseColor for the calibrated mode. Melanin parameters are separate dark-pigment fallback targets.",
        "shader_view_gate": "Match on display RGB of alpha > 0.87 eroded samples before compositing; gray image backgrounds do not enter measurements.",
        "legacy": variants[0],
        "swatches": stats,
        "objective_scores": scores,
        "legacy_repeat_score": cost(stats["legacy"], stats["legacy-repeat"]),
        "candidate_beats_legacy": scores[m["name"]] < scores["legacy"],
        "render": {
            "fibers": 512,
            "stations": 64,
            "candidate_samples": 40,
            "qualified_samples": 160,
            "view_transform": "Standard",
            "orthographic_m": 0.029,
            "light": "neutral 27 by 2.5 mm area plus neutral world",
            "softbox_watts": config["softbox_watts"],
        },
        "limitations": "Reference illumination is unknown. Highlight width in source pixels includes clumping and lighting. This calibrates Cycles on the test tress; the NV material values are export targets pending renderer validation.",
    }

    sheet = Image.new("RGB", (1008, 325), (33, 34, 37))
    draw = ImageDraw.Draw(sheet)
    imgs = patches + [
        Image.open(final / (name + ".png")).convert("RGBA")
        for name in ("legacy", m["name"])
    ]
    for i, (im, label) in enumerate(
        zip(
            imgs,
            (
                "Face reference",
                "Back reference",
                "Previous Chiang melanin",
                "Calibrated " + m["model"].title(),
            ),
        )
    ):
        im = im.resize((224, 224), Image.Resampling.LANCZOS)
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (32, 32, 34))
            bg.paste(im, mask=im.getchannel("A"))
            im = bg
        sheet.paste(im, (12 + i * 250, 15))
        draw.text((12 + i * 250, 248), label, fill="white")
        metric = [
            measured["face"],
            measured["back"],
            stats["legacy"],
            stats[m["name"]],
        ][i]
        draw.text(
            (12 + i * 250, 272),
            "Core RGB " + "/".join(str(int(v)) for v in metric["core_srgb"]),
            fill="#e9e7e3",
        )
        draw.text(
            (12 + i * 250, 294),
            f"Bright half-peak coverage {100 * metric['highlight_half_prominence_fraction']:.1f}%",
            fill="#dbd9da",
        )
    sheet.save(sheetfile)
    result["swatch_sha256"] = digest(sheetfile)
    receipt.write_text(json.dumps(result, indent=2), encoding="utf8")
    return result
