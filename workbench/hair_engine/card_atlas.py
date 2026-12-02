"""Bake six original flat wet-hair swatches in Blender, with data passes for cards."""

import argparse
from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint, run_native


def bake(root, size):
    import bpy

    root = Path(root)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.filter_width = 0.75
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = int(size)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "16"
    cam = bpy.data.cameras.new("Orthographic atlas")
    obj = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(obj)
    obj.location.z = 0.18
    scene.camera = obj
    cam.type = "ORTHO"
    cam.ortho_scale = 0.12
    cam.clip_start = 0.0001
    lamp = bpy.data.lights.new("Broad wet strip key", "AREA")
    lum = bpy.data.objects.new(lamp.name, lamp)
    scene.collection.objects.link(lum)
    lum.location = (0.015, 0.018, 0.10)
    lamp.size = 0.11
    lamp.energy = 0.55
    mat = bpy.data.materials.new("Uniform eumelanin wet atlas fibres")
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.012, 0.009, 0.007, 1)
    bsdf.inputs["Roughness"].default_value = 0.12
    bsdf.inputs["Coat Weight"].default_value = 0.80
    bsdf.inputs["Anisotropic"].default_value = 0.8
    cols = (
        "FiberNormal",
        "FiberTangent",
        "FiberDepth",
        "RootToTip",
        "StrandID",
        "FiberAO",
    )
    for name in cols:
        aov = scene.view_layers[0].aovs.add()
        aov.name = name
        aov.type = "COLOR" if name in cols[:2] else "VALUE"
        dest = tree.nodes.new("ShaderNodeOutputAOV")
        dest.aov_name = name
        if name == "FiberAO":
            src = tree.nodes.new("ShaderNodeAmbientOcclusion")
            src.inputs["Distance"].default_value = 0.0008
            src.samples = 8
            output = src.outputs["AO"]
        else:
            attr = tree.nodes.new("ShaderNodeAttribute")
            attr.attribute_name = name
            output = attr.outputs["Vector" if name in cols[:2] else "Fac"]
        tree.links.new(output, dest.inputs["Color" if name in cols[:2] else "Value"])
    rng = np.random.default_rng(41052)
    strata = (275, 225, 178, 140, 88, 48)
    k, rings = 49, 8
    s = np.linspace(0, 1, k)[None, :]
    theta = np.arange(rings) * 2 * np.pi / rings
    positions = []
    faces = []
    attrs = {name: [] for name in cols[:-1]}
    offset = 0
    for tile, n in enumerate(strata):
        lane = (np.arange(n) + rng.random(n)) / n * 2 - 1
        rng.shuffle(lane)
        x0 = (tile + 0.5) * 0.02 - 0.06
        y0 = rng.uniform(0.056, 0.0595, (n, 1))
        y1 = rng.uniform(-0.059, -0.051, (n, 1))
        y = y0 * (1 - s) + y1 * s
        phase = rng.random((n, 1)) * 2 * np.pi
        x = x0 + 0.0087 * lane[:, None] + 0.00055 * np.sin(s * 4.6 + phase)
        x += 0.0003 * np.sin(s * 8.2 + lane[:, None] * 3)
        z = rng.uniform(0.0001, 0.0010, (n, 1)) + 0.00010 * np.cos(s * 4 + phase)
        c = np.stack((x, y, z), axis=2)
        tan = np.gradient(c, axis=1)
        tan /= np.linalg.norm(tan, axis=2, keepdims=True)
        width = np.stack((-tan[:, :, 1], tan[:, :, 0], np.zeros((n, k))), axis=2)
        width /= np.linalg.norm(width, axis=2, keepdims=True)
        outward = np.cross(tan, width)
        norm = (
            width[:, :, None] * np.cos(theta)[None, None, :, None]
            + outward[:, :, None] * np.sin(theta)[None, None, :, None]
        )
        rad = rng.uniform(0.000035, 0.000059, (n, 1)) * (1 - 0.92 * s**3.8)
        pos = c[:, :, None] + rad[:, :, None, None] * norm
        positions.append(pos.reshape(-1, 3))
        ids = np.arange(n * k * rings).reshape(n, k, rings) + offset
        adjacent = np.roll(ids, -1, axis=2)
        faces.append(
            np.stack(
                (ids[:, :-1], adjacent[:, :-1], adjacent[:, 1:], ids[:, 1:]), axis=-1
            ).reshape(-1, 4)
        )
        offset += n * k * rings
        attrs["FiberNormal"].append((norm.reshape(-1, 3) + 1) * 0.5)
        attrs["FiberTangent"].append(
            np.broadcast_to((tan[:, :, None] + 1) * 0.5, pos.shape).reshape(-1, 3)
        )
        attrs["FiberDepth"].append(
            np.clip((pos[..., 2] + 0.0001) / 0.00135, 0, 1).ravel()
        )
        attrs["RootToTip"].append(
            np.broadcast_to(s[:, :, None], pos.shape[:-1]).ravel()
        )
        attrs["StrandID"].append(
            np.broadcast_to(rng.uniform(0.01, 0.99, (n, 1, 1)), pos.shape[:-1]).ravel()
        )
    verts = np.concatenate(positions).astype("f4")
    quads = np.concatenate(faces).astype("i4")
    mesh = bpy.data.meshes.new("Six physical strand swatches")
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype="i4"))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    mesh.update(calc_edges=True)
    for name, values in attrs.items():
        vector = name in cols[:2]
        a = mesh.attributes.new(name, "FLOAT_VECTOR" if vector else "FLOAT", "POINT")
        a.data.foreach_set(
            "vector" if vector else "value", np.concatenate(values).astype("f4").ravel()
        )
    ob = bpy.data.objects.new("Wet strand atlas source", mesh)
    scene.collection.objects.link(ob)
    mesh.materials.append(mat)
    scene.render.filepath = str(root / "wet-strips.exr")
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "wet-strips.blend"), compress=True)
    bpy.ops.render.render(write_still=True)


def unpack(root):
    import cv2
    import OpenEXR

    root = Path(root)
    src = root / "wet-strips.exr"
    with OpenEXR.File(str(src), separate_channels=True) as f:
        channels = {
            name: channel for part in f.parts for name, channel in part.channels.items()
        }

        def read(name, axes):
            return np.stack(
                [
                    channels[
                        next(k for k in channels if k.endswith("." + name + "." + a))
                    ].pixels.astype("f4")
                    for a in axes
                ],
                -1,
            )

        coverage = read("Combined", "A")[..., 0]
        maps = {"alpha": coverage}
        for fname, name in (
            ("normal", "FiberNormal"),
            ("tangent", "FiberTangent"),
            ("depth", "FiberDepth"),
            ("root-to-tip", "RootToTip"),
            ("strand-id", "StrandID"),
            ("ao", "FiberAO"),
        ):
            value = (
                read(name, "RGB")
                if fname in ("normal", "tangent")
                else read(name, "X")[..., 0]
            )
            # Native AOVs are premultiplied. Recover the data at feathered edges.
            alpha = coverage[..., None] if value.ndim == 3 else coverage
            value = value / np.maximum(alpha, 0.0001)
            if value.ndim == 3:
                vector = value * 2 - 1
                value = (
                    vector
                    / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-8)
                    + 1
                ) / 2
                value[coverage == 0] = (
                    [0.5, 0.5, 1] if fname == "normal" else [0.5, 0, 0.5]
                )
            maps[fname] = value
    for name, im in maps.items():
        dst = np.rint(65535 * np.clip(im, 0, 1)).astype("u2")
        if dst.ndim == 3:
            dst = cv2.cvtColor(dst, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(root / (name + ".png")), dst):
            raise OSError(name)
    count = 6
    json_file(
        root / "atlas.json",
        {
            "source": "Blender Cycles orthographic bake from six physical tapered tube swatches",
            "size": list(coverage.shape),
            "decreasing_v": True,
            "source_sha256": fingerprint(src),
            "swatches": count,
            "occupancy": [float(x.mean()) for x in np.array_split(coverage, count, 1)],
            "map_sha256": {k: fingerprint(root / (k + ".png")) for k in maps},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--unpack", action="store_true")
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    if not a.unpack:
        run_native(
            None,
            "from workbench.hair_engine.card_atlas import bake;bake(sys.argv[-2],sys.argv[-1])",
            [a.dest, a.size],
            threads=18,
            timeout=750,
        )
    unpack(a.dest)
