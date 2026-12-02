"""Private Blender proof scene; keep image coordinates identical to the approved face release."""

import json
import math
from pathlib import Path
import numpy as np
from ..strand_blender_nodes import curve_object, attribute
from ..strand_lss import json_file
from ..trials import fingerprint


LAYERS = ("Undercoat", "DampRibbons", "Heroes")


def material(row):
    import bpy

    m = bpy.data.materials.new(row["name"])
    m.use_nodes = True
    tree = m.node_tree
    tree.nodes.clear()
    n = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    n.model = "CHIANG"
    n.parametrization = "MELANIN"
    nv = row["nv"]
    n.inputs["Melanin"].default_value = row["melanin"]
    n.inputs["Melanin Redness"].default_value = nv["melaninRedness"]
    n.inputs["Random Color"].default_value = 0.0
    m["melanin"] = row["melanin"]
    n.parametrization = "COLOR"
    for name, value in {
        "Color": [*nv["baseColor"], 1],
        "Roughness": row["roughness"],
        "Radial Roughness": row["radial"],
        "Coat": row["coat"],
        "IOR": nv["ior"],
        "Offset": math.radians(nv["cuticleAngle"]),
        "Random Roughness": 0.0,
    }.items():
        n.inputs[name].default_value = value
    tree.links.new(n.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    return m


def mesh(name, v, tri, material):
    import bpy

    g = bpy.data.meshes.new(name)
    g.vertices.add(len(v))
    g.vertices.foreach_set("co", np.asarray(v, "f4").ravel())
    g.loops.add(tri.size)
    g.loops.foreach_set("vertex_index", np.asarray(tri, "i4").ravel())
    g.polygons.add(len(tri))
    g.polygons.foreach_set("loop_start", np.arange(len(tri), dtype="i4") * tri.shape[1])
    g.polygons.foreach_set("use_smooth", np.ones(len(tri), bool))
    g.update(calc_edges=True)
    g.materials.append(material)
    o = bpy.data.objects.new(name, g)
    bpy.context.scene.collection.objects.link(o)
    return o


def prepare(root):
    import bpy
    from ..metahuman.paired_studio import build_scene
    from ..hair_author.finalist_studio import camera

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    scene, _ = build_scene(Path(cfg["face"]))
    scene.render.threads_mode = "AUTO"
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    camera(scene, json.loads(Path(cfg["camera_file"]).read_text())["front"])
    mats = [
        material(row)
        for row in json.loads((root / "palette.json").read_text())["classes"]
    ]
    with np.load(root / "bound.npz") as data:
        for k in (*LAYERS, "Guides"):
            o = curve_object(k, data[k], data[k + "_radius"], mats[0])
            g = o.data
            g.set_types(type="POLY")
            g.surface = head
            g.surface_uv_map = head.data.uv_layers.active.name
            for m in mats[1:]:
                g.materials.append(m)
            attribute(g, "material_index", "CURVE", "INT", data[k + "_mat"])
            attribute(g, "host_triangle", "CURVE", "INT", data[k + "_host"])
            attribute(g, "root_binding", "CURVE", "FLOAT_VECTOR", data[k + "_bind"])
            uv = g.attributes.get("surface_uv_coordinate") or g.attributes.new(
                "surface_uv_coordinate", "FLOAT2", "CURVE"
            )
            uv.data.foreach_set("vector", data[k + "_uv"].astype("f4").ravel())
            attribute(g, "lock_family", "CURVE", "INT", data[k + "_lock"])
            if k in LAYERS:
                attribute(
                    g, "guide_weights", "CURVE", "FLOAT_VECTOR", data[k + "_weights"]
                )
                for i in range(3):
                    attribute(
                        g, "guide_" + str(i), "CURVE", "INT", data[k + "_ids"][:, i]
                    )
            else:
                o.hide_render = True
                o.hide_viewport = True

    def matte_material(name, color):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.diffuse_color = (*color, 1)
        node = m.node_tree.nodes["Principled BSDF"]
        node.inputs["Base Color"].default_value = m.diffuse_color
        node.inputs["Roughness"].default_value = 0.8
        return m

    clay = matte_material("Reference clay", (0.22, 0.22, 0.22))
    ribbon = matte_material("Fitted contours", (0.035, 0.21, 0.23))
    with (
        np.load(root / "clay-patches.npz") as source,
        np.load(root / "ordered-sections.npz") as cuts,
    ):
        for k, spec in cfg["patches"].items():
            o = mesh("Clay " + k, source[k + "_xyz"], source[k + "_tri"], clay)
            o.hide_render = True
            o.hide_viewport = True
            strips = []
            loops = []
            for i in range(len(spec["paths"])):
                prefix = k + str(i) + "_"
                c, a, b, e1, e2 = [
                    cuts[prefix + f] for f in ("c", "a", "b", "e1", "e2")
                ]
                phi = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                section = (
                    c[:, None]
                    + (a[:, None] * np.cos(phi))[..., None] * e1[:, None]
                    + (b[:, None] * np.sin(phi))[..., None] * e2[:, None]
                )
                # Actual transverse cuts are shown as slim raised rings on the section surface.
                loops.extend(np.concatenate((section[::4], section[::4, :1]), axis=1))
                strips.append(section)
            v = np.array(strips)
            nl, ns, nw = v.shape[:3]
            l, s, x = np.indices((nl, ns - 1, nw))
            start = (l * ns + s) * nw
            tri = np.stack(
                (
                    start + x,
                    start + (x + 1) % nw,
                    start + nw + (x + 1) % nw,
                    start + nw + x,
                ),
                axis=-1,
            )
            o = mesh("Sections " + k, v.reshape(-1, 3), tri.reshape(-1, 4), ribbon)
            o.hide_render = True
            o.hide_viewport = True
            radius = np.full(np.array(loops).shape[:2], 0.00010)
            o = curve_object("Cuts " + k, np.array(loops), radius, mats[0])
            o.hide_render = True
            o.hide_viewport = True
    scene.render.film_transparent = True
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 384
    scene.cycles.filter_width = 0.75
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(root / "two-patch.blend"), relative_remap=False, compress=True
    )


def verify_native(root):
    import bpy

    root = Path(root)
    receipt = {}
    rows = json.loads((root / "palette.json").read_text())["classes"]
    with np.load(root / "bound.npz") as data:
        for k in (*LAYERS, "Guides"):
            obj = bpy.data.objects[k]
            g = obj.data
            pts = np.empty(data[k].size, "f4")
            g.position_data.foreach_get("vector", pts)
            radius = np.empty(len(pts) // 3, "f4")
            g.attributes["radius"].data.foreach_get("value", radius)
            idx = np.empty(len(data[k]), "i4")
            g.attributes["material_index"].data.foreach_get("value", idx)
            if not (
                np.array_equal(pts.reshape(data[k].shape), data[k])
                and np.array_equal(radius, data[k + "_radius"].ravel())
                and np.array_equal(idx, data[k + "_mat"])
            ):
                raise ValueError("Reopened native hair differs: " + k)
            attrs = [
                ("host_triangle", "_host", "value"),
                ("root_binding", "_bind", "vector"),
                ("surface_uv_coordinate", "_uv", "vector"),
                ("lock_family", "_lock", "value"),
            ]
            if k in LAYERS:
                attrs.append(("guide_weights", "_weights", "vector"))
            for attr, suffix, component in attrs:
                want = data[k + suffix]
                actual = np.empty_like(want)
                g.attributes[attr].data.foreach_get(component, actual.ravel())
                if not np.array_equal(actual, want):
                    raise ValueError("Native " + attr + " differs")
            if k in LAYERS:
                for j in range(3):
                    actual = np.empty(len(idx), "i4")
                    g.attributes["guide_" + str(j)].data.foreach_get("value", actual)
                    if not np.array_equal(actual, data[k + "_ids"][:, j]):
                        raise ValueError("Native guide assignment differs")
            for m, row in zip(g.materials, rows, strict=True):
                node = next(
                    n for n in m.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED"
                )
                if abs(m["melanin"] - row["melanin"]) > 1.0e-6:
                    raise ValueError("Native pigment fallback changed")
                for par, key in [
                    ("Roughness", "roughness"),
                    ("Radial Roughness", "radial"),
                    ("Coat", "coat"),
                ]:
                    if abs(node.inputs[par].default_value - row[key]) > 1e-6:
                        raise ValueError("Native optical input changed")
                if not np.allclose(
                    node.inputs["Color"].default_value[:3], row["nv"]["baseColor"]
                ):
                    raise ValueError("Native reflectance differs")
            receipt[k] = {
                "type": obj.type,
                "curves": len(idx),
                "points": len(radius),
                "positions_radii_material_classes_exact": True,
            }
    json_file(
        root / "native-parity.json",
        dict(blender=bpy.app.version_string, groups=receipt, shader_input_parity=True),
    )


def render(root, device, stages):
    import bpy
    from ..hair_author.finalist_studio import camera
    from ..strand_studio import local_cycles_device

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    cams = json.loads(Path(cfg["camera_file"]).read_text())
    scene = bpy.context.scene
    if device == "gpu":
        local_cycles_device(scene)
    else:
        scene.cycles.device = "CPU"
    dest = root / "renders"
    dest.mkdir(exist_ok=True)
    if scene.cycles.device == "CPU":
        scene.render.threads_mode = "FIXED"
        scene.render.threads = 12
    records = []
    emission = bpy.data.materials.new("Opaque strand matte")
    emission.use_nodes = True
    nt = emission.node_tree
    nt.links.new(
        nt.nodes.new("ShaderNodeEmission").outputs[0],
        nt.nodes["Material Output"].inputs[0],
    )
    layers = [bpy.data.objects[name] for name in LAYERS]
    old_materials = [list(o.data.materials) for o in layers]
    for stage in stages:
        expanded = stage == "expanded"
        with np.load(root / ("expanded.npz" if expanded else "bound.npz")) as source:
            for obj, mats in zip(layers, old_materials, strict=True):
                k = obj.name
                p = source[k]
                g = obj.data
                if len(p) == len(g.curves):
                    g.position_data.foreach_set("vector", p.ravel())
                elif expanded:
                    # Show the original candidates (including secondary heroes
                    # later removed at collision verification).
                    temp = curve_object(
                        k + " pre-settle", p, source[k + "_radius"], mats[0]
                    )
                    temp.data.set_types(type="POLY")
                    for m in mats[1:]:
                        temp.data.materials.append(m)
                    table = json.loads((root / "palette.json").read_text())["per_lock"]
                    attribute(
                        temp.data,
                        "material_index",
                        "CURVE",
                        "INT",
                        [table[str(int(x) // 10)] for x in source[k + "_lock"]],
                    )
                for i, m in enumerate(mats):
                    g.materials[i] = emission if stage == "matte" else m
                obj.hide_render = stage in ("clay", "sections") or (
                    expanded and len(p) != len(g.curves)
                )
                if not expanded and (temp := bpy.data.objects.get(k + " pre-settle")):
                    temp.hide_render = True
        for o in scene.objects:
            if (
                o.type in ("MESH", "CURVES")
                and o not in layers
                and not o.name.startswith(("Clay ", "Sections ", "Cuts "))
            ):
                o.is_holdout = stage == "matte"
        for patch, spec in cfg["patches"].items():
            for key in cfg["patches"]:
                for prefix, active in [
                    ("Clay ", stage == "clay"),
                    ("Sections ", stage == "sections"),
                    ("Cuts ", stage == "sections"),
                ]:
                    o = bpy.data.objects[prefix + key]
                    o.hide_render = not (active and key == patch)
            cam = cams[spec["view"]]
            camera(scene, cam)
            # Render border preserves the original orthographic projection and
            # film aperture. Coordinates below are native photographic pixels.
            x, y, r, b = spec["box"]
            w, h = cam["size"]
            s = scene.render
            s.use_border = s.use_crop_to_border = True
            s.border_min_x = x / w
            s.border_max_x = r / w
            s.border_min_y = 1 - b / h
            s.border_max_y = 1 - y / h
            s.filepath = str(dest / (patch + "-" + stage + ".png"))
            bpy.ops.render.render(write_still=True)
            records.append(
                {
                    "patch": patch,
                    "stage": stage,
                    "box": spec["box"],
                    "camera": cam["projection"],
                    "sha256": fingerprint(s.filepath),
                }
            )
    json_file(
        root
        / (
            "cycles.json"
            if {"matte", "settled", "repeat", "clay", "sections", "expanded"}
            == set(stages)
            else "cycles-" + "-".join(stages) + ".json"
        ),
        dict(
            plates=records,
            sources={
                key: fingerprint(root / key)
                for key in ("two-patch.blend", "case.json", "bound.npz", "expanded.npz")
            },
            device=scene.cycles.device,
            blender=bpy.app.version_string,
            samples=scene.cycles.samples,
            filter_width=scene.cycles.filter_width,
            denoising=scene.cycles.use_denoising,
            adaptive=scene.cycles.use_adaptive_sampling,
            seed=scene.cycles.seed,
        ),
    )
