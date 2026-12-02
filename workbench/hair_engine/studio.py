"""Private Blender proof scene; keep image coordinates identical to the approved face release."""

import json
import math
from pathlib import Path
import numpy as np
from ..strand_blender_nodes import curve_object, attribute
from ..strand_lss import json_file
from ..trials import fingerprint


LAYERS = ("Undercoat", "DampRibbons", "Heroes")


def class_ramp(tree, name, colors, coordinate):
    node = tree.nodes.new("ShaderNodeValToRGB")
    node.name = name
    ramp = node.color_ramp
    ramp.interpolation = "CONSTANT"
    ramp.elements.remove(ramp.elements[1])
    for i, color in enumerate(colors):
        element = (
            ramp.elements.new((i - 0.5) / (len(colors) - 1)) if i else ramp.elements[0]
        )
        element.color = (*color, 1)
    tree.links.new(coordinate, node.inputs[0])
    return node


def coordinate(tree):
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "optical_coordinate"
    return attr.outputs["Fac"]


def bind_palette(master, rows):
    """Cycles native Curves selects shader zero. Dispatch per curve inside that shader."""
    tree = master.node_tree
    src = coordinate(tree)
    node = next(n for n in tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    color = class_ramp(
        tree, "Lock reflectance", [r["nv"]["baseColor"] for r in rows], src
    )
    lobes = class_ramp(
        tree,
        "Lock lobes",
        [(r["roughness"], r["radial"], r["coat"]) for r in rows],
        src,
    )
    components = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(lobes.outputs[0], components.inputs[0])
    tree.links.new(color.outputs[0], node.inputs["Color"])
    for channel, name in enumerate(("Roughness", "Radial Roughness", "Coat")):
        tree.links.new(components.outputs[channel], node.inputs[name])
    if len({r["nv"]["ior"] for r in rows}) > 1:
        # Color ramp stores values up to one; remap IOR to and from [1,2].
        ior = class_ramp(
            tree, "Lock Fresnel", [[r["nv"]["ior"] - 1] * 3 for r in rows], src
        )
        add = tree.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        add.inputs[1].default_value = 1
        tree.links.new(ior.outputs[0], add.inputs[0])
        tree.links.new(add.outputs[0], node.inputs["IOR"])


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
    full = cfg.get("mode") == "full-head-3d"
    if full:
        import os

        os.environ["WORKBENCH_CYCLES_DEVICE"] = "cpu"
    scene, _ = build_scene(Path(cfg["face"]))
    scene.render.threads_mode = "AUTO"
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    camera(scene, json.loads(Path(cfg["camera_file"]).read_text())["front"])
    rows = json.loads((root / "palette.json").read_text())["classes"]
    mats = [material(row) for row in rows]
    bind_palette(mats[0], rows)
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
            attribute(
                g,
                "optical_coordinate",
                "CURVE",
                "FLOAT",
                data[k + "_mat"] / (len(rows) - 1),
            )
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

    if full:
        scene.cycles.device = "CPU"
        scene.cycles.samples = 384
        scene.cycles.filter_width = 0.75
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        scene.cycles_curves.shape = "THICK_LINEAR"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(
            filepath=str(root / "full-head.blend"), relative_remap=False, compress=True
        )
        return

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
            section_ids = sorted(
                int(key[len(k) : -2])
                for key in cuts.files
                if key.startswith(k) and key.endswith("_c")
            )
            for i in section_ids:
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
    palette = json.loads((root / "palette.json").read_text())
    rows = palette["classes"]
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
            optic = g.attributes.get("optical_coordinate")
            if optic is None and "nominal_wet_classes" in palette:
                raise ValueError("Missing render-time optical class in " + k)
            if optic is not None:
                coord = np.empty(len(idx), "f4")
                optic.data.foreach_get("value", coord)
                if not np.array_equal(coord, (idx / (len(rows) - 1)).astype("f4")):
                    raise ValueError("Native optical coordinate differs")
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
                if abs(node.inputs["IOR"].default_value - row["nv"]["ior"]) > 1.0e-6:
                    raise ValueError("Native Fresnel parameter changed")
                if not np.allclose(
                    node.inputs["Color"].default_value[:3], row["nv"]["baseColor"]
                ):
                    raise ValueError("Native reflectance differs")
            tree = g.materials[0].node_tree
            for i, row in enumerate(rows if optic is not None else ()):
                if len({r["nv"]["ior"] for r in rows}) > 1:
                    fresnel = tree.nodes["Lock Fresnel"]
                    if (
                        abs(
                            1
                            + fresnel.color_ramp.evaluate(i / (len(rows) - 1))[0]
                            - row["nv"]["ior"]
                        )
                        > 1.0e-5
                    ):
                        raise ValueError(
                            "Rendered Fresnel lookup differs from exchange"
                        )
                for name, reference in (
                    ("Lock reflectance", row["nv"]["baseColor"]),
                    ("Lock lobes", [row["roughness"], row["radial"], row["coat"]]),
                ):
                    ramp = tree.nodes[name]
                    if (
                        ramp.inputs[0].links[0].from_node.attribute_name
                        != "optical_coordinate"
                        or not np.allclose(
                            ramp.color_ramp.evaluate(i / (len(rows) - 1))[:3],
                            reference,
                            rtol=1.0e-5,
                        )
                    ):
                        raise ValueError("Rendered native optical palette differs")
            receipt[k] = {
                "type": obj.type,
                "curves": len(idx),
                "points": len(radius),
                "positions_radii_material_classes_exact": True,
                "render_driven_class_attribute": optic is not None,
            }
    json_file(
        root / "native-parity.json",
        dict(blender=bpy.app.version_string, groups=receipt, shader_input_parity=True),
    )


def crop(scene, cam, box):
    from ..hair_author.finalist_studio import camera

    camera(scene, cam)
    x, y, right, bottom = box
    w, h = cam["size"]
    s = scene.render
    s.use_border = s.use_crop_to_border = True
    s.border_min_x, s.border_max_x = x / w, right / w
    s.border_min_y, s.border_max_y = 1 - bottom / h, 1 - y / h
    return s


def optical_trials(root, plan):
    """Isolate optical changes on an unchanged saved groom, camera, and light rig."""
    import bpy

    root, plan = Path(root), Path(plan)
    cfg = json.loads((root / "case.json").read_text())
    cams = json.loads(Path(cfg["camera_file"]).read_text())
    rows = json.loads((root / "palette.json").read_text())["classes"]
    variants = json.loads(plan.read_text())
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 12
    scene.cycles.samples = 96
    dest = plan.parent
    master = bpy.data.objects[LAYERS[0]].data.materials[0]
    for name, variant in variants.items():
        for i, row in enumerate(rows):
            settings = variant.get(row["name"], {})
            nodes = master.node_tree.nodes
            nodes["Lock reflectance"].color_ramp.elements[i].color = (
                *(
                    np.array(row["nv"]["baseColor"])
                    * settings.get("reflectance_gain", 1)
                ),
                1.0,
            )
            nodes["Lock lobes"].color_ramp.elements[i].color = (
                *(settings.get(k, row[k]) for k in ("roughness", "radial", "coat")),
                1.0,
            )
        for patch, spec in cfg["patches"].items():
            s = crop(scene, cams[spec["view"]], spec["box"])
            s.filepath = str(dest / (patch + "-" + name + ".png"))
            bpy.ops.render.render(write_still=True)
    json_file(
        dest / "capture.json",
        dict(
            scene=fingerprint(root / "two-patch.blend"),
            plan=fingerprint(plan),
            samples=scene.cycles.samples,
            seed=scene.cycles.seed,
        ),
    )


def solid_occluders(scene, *, layers=LAYERS):
    """Give glass, lashes and skin the same opaque shadow silhouette for scalp-only film."""
    import bpy

    hold = bpy.data.materials.new("Scalp proof occlusion")
    hold.use_nodes = True
    tree = hold.node_tree
    tree.links.new(
        tree.nodes.new("ShaderNodeHoldout").outputs[0],
        tree.nodes["Material Output"].inputs[0],
    )
    for obj in scene.objects:
        if (
            obj.name not in layers
            and obj.type in ("MESH", "CURVES", "CURVE")
            and not obj.hide_render
        ):
            slots = obj.data.materials
            for i in range(len(slots)):
                slots[i] = hold
            if not len(slots):
                slots.append(hold)
            obj.is_holdout = True


def layer_visibility(root, dest):
    """Measure which layer a camera sample first sees, at the original film aperture."""
    import bpy

    root, dest = Path(root), Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((root / "case.json").read_text())
    cams = json.loads(Path(cfg["camera_file"]).read_text())
    full = cfg.get("mode") == "full-head-3d"
    patches = cfg.get("patches") or {
        k: {"view": k, "box": [0, 0, *camera["size"]]} for k, camera in cams.items()
    }
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 12
    scene.cycles.max_bounces = 0
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    if full:
        scene.cycles.samples = 64
        solid_occluders(scene)
    for obj in scene.objects:
        if obj.name in LAYERS:
            mat = bpy.data.materials.new(obj.name + " first hit")
            mat.use_nodes = True
            nt = mat.node_tree
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs[0].default_value = (*np.eye(3)[LAYERS.index(obj.name)], 1.0)
            nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs[0])
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = mat
        elif obj.type in ("MESH", "CURVES"):
            obj.is_holdout = True
    scene.view_settings.exposure = 0

    def capture(patch, spec, label):
        settings = crop(scene, cams[spec["view"]], spec["box"])
        settings.filepath = str(dest / (patch + "-" + label + ".exr"))
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(settings.filepath, check_existing=False)
        rgba = np.empty(len(im.pixels), dtype="f4")
        im.pixels.foreach_get(rgba)
        # EXR is scene-linear, associated alpha. Store native top-down pixels.
        rgba = rgba.reshape(im.size[1], im.size[0], 4)[::-1]
        rgba = rgba.copy()
        bpy.data.images.remove(im)
        return rgba

    direct = {}
    checks = {}
    for patch, spec in patches.items():
        rgba = capture(patch, spec, "layers")
        if np.max(abs(rgba[:, :, :3].sum(2) - rgba[:, :, 3])) > 0.01:
            raise ValueError("First-hit strand weights do not sum to opacity")
        direct[patch] = rgba[:, :, :3]
        np.save(dest / (patch + "-layers.npy"), direct[patch])
    if "nominal_wet_classes" in json.loads((root / "palette.json").read_text()):
        mat = bpy.data.materials.new("Wet lock class witness")
        mat.use_nodes = True
        tree = mat.node_tree
        emission = tree.nodes.new("ShaderNodeEmission")
        code = class_ramp(
            tree, "Class colors", [(0, 0, 0), *np.eye(3), (0, 0, 0)], coordinate(tree)
        )
        tree.links.new(code.outputs[0], emission.inputs[0])
        tree.links.new(emission.outputs[0], tree.nodes["Material Output"].inputs[0])
        for layer in LAYERS:
            g = bpy.data.objects[layer].data
            if full and layer != "DampRibbons":
                em = next(
                    n for n in g.materials[0].node_tree.nodes if n.type == "EMISSION"
                )
                em.inputs[0].default_value = (0, 0, 0, 1)
                continue
            for i in range(len(g.materials)):
                g.materials[i] = mat
        for patch, spec in patches.items():
            measured = capture(patch, spec, "wet-classes")[:, :, :3]
            error = float(np.max(abs(measured.sum(2) - direct[patch][:, :, 1])))
            mass = measured.sum(axis=(0, 1), dtype=float)
            if error > 0.012 or min(mass) <= 1.0:
                raise ValueError(
                    f"Cycles wet class dispatch failed for {patch}: {error}, {mass}"
                )
            checks[patch] = dict(
                max_coverage_error=error, wet_class_pixel_mass=mass.tolist()
            )
    json_file(
        dest / "capture.json",
        dict(
            blend=fingerprint(bpy.data.filepath),
            samples=scene.cycles.samples,
            channels=LAYERS,
            weights_sha256={
                k: fingerprint(dest / (k + "-layers.npy")) for k in patches
            },
            rendered_wet_class_parity=checks,
            box={k: v["box"] for k, v in patches.items()},
        ),
    )


def render(root, device, stages):
    import bpy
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
                    if k + "_optical" in source:
                        ids = source[k + "_optical"]
                    else:
                        old_palette = json.loads((root / "palette.json").read_text())
                        families = source[k + "_lock"]
                        if "per_lock" in old_palette:
                            ids = np.array(
                                [
                                    old_palette["per_lock"][str(int(f) // 10)]
                                    for f in families
                                ]
                            )
                        else:
                            ids = np.array(
                                [
                                    (
                                        0,
                                        old_palette["nominal_wet_classes"][str(int(f))],
                                        4,
                                    )[LAYERS.index(k)]
                                    for f in families
                                ]
                            )
                    attribute(
                        temp.data,
                        "material_index",
                        "CURVE",
                        "INT",
                        ids,
                    )
                    coordinate_values = ids / (len(mats) - 1)
                    attribute(
                        temp.data,
                        "optical_coordinate",
                        "CURVE",
                        "FLOAT",
                        coordinate_values,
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
            s = crop(scene, cam, spec["box"])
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
