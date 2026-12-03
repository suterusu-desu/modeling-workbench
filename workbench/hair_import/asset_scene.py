"""Assemble imported artist layers on a private actor and capture evaluated geometry on CPU."""

import json
from pathlib import Path

import numpy as np

from ..trials import fingerprint
from .interchange import card_checks, legacy_points
from .studio import select_only


def private_path(path):
    path = Path(path).resolve()
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError(
            f"Artist assets and release outputs require a private directory outside Git: {path}"
        )
    return path


def load_case(path):
    path = private_path(path)
    cfg = json.loads(path.read_text(encoding="utf8"))
    cfg.setdefault("samples", 96)

    def resolve(value):
        return str(private_path(path.parent / Path(value)))

    for key in (
        "actor",
        "dna",
        "surface",
        "rest",
        "topology",
        "contract",
        "cameras",
        "reference_masks",
        "references",
        "landmarks",
    ):
        if key in cfg:
            cfg[key] = resolve(cfg[key])
    cfg["poses"] = {k: resolve(p) for k, p in cfg["poses"].items()}
    if not {"neutral", "turn", "tilt", "speech", "blink"} <= cfg["poses"].keys():
        raise ValueError("Supply neutral, turn, tilt, speech and blink head surfaces")
    for layer in cfg["layers"]:
        if "source" in layer:
            layer["source"] = resolve(layer["source"])
        if "photo_masks" in layer:
            layer["photo_masks"] = {
                v: resolve(p) for v, p in layer["photo_masks"].items()
            }
        for edit in layer.get("edits", []):
            if "offsets_m" in edit:
                edit["offsets_m"] = resolve(edit["offsets_m"])

    def files(table):
        return {
            k: resolve(v) if isinstance(v, str) else {**v, "file": resolve(v["file"])}
            for k, v in table.items()
        }

    if "card_maps" in cfg:
        cfg["card_maps"] = files(cfg["card_maps"])
    for spec in cfg.get("atlases", {}).values():
        spec["channels"] = files(spec["channels"])
    names = [n for layer in cfg["layers"] for n in layer["objects"]]
    keys = names + [l["name"] for l in cfg["layers"]] + list(cfg.get("atlases", {}))
    if len({l["name"] for l in cfg["layers"]}) != len(cfg["layers"]) or any(
        l["role"] not in {"cards", "strands", "guides", "facial"} for l in cfg["layers"]
    ):
        raise ValueError("Declare unique artist layers and a supported representation")
    if (
        not names
        or len(set(names)) != len(names)
        or any(
            not n or n in {".", ".."} or any(c in n for c in '/\\:*?"<>|') for n in keys
        )
    ):
        raise ValueError(
            "Use unique object names and local file-safe layer and atlas names"
        )
    return path.parent, cfg


def set_cards(objects, values):
    if not values:
        return
    isolate_materials(objects)
    for mat in {m for o in objects for m in o.data.materials if m}:
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for name, value in values.items():
            if (
                name
                not in {
                    "Roughness",
                    "Anisotropic",
                    "Coat Weight",
                    "Specular IOR Level",
                    "Coat Roughness",
                }
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid hair card optical control {name}={value}")
            if shader.inputs[name].is_linked:
                raise ValueError(f"{mat.name}: {name} is texture-driven")
            shader.inputs[name].default_value = value


def isolate_materials(objects):
    """An artist card can share a material with another part of the actor."""
    import bpy

    edited = set(objects)
    shared = {
        m
        for o in bpy.context.scene.objects
        if o not in edited
        for m in getattr(o.data, "materials", [])
        if m
    }
    copies = {}
    for obj in objects:
        for i, mat in enumerate(obj.data.materials):
            if mat in shared:
                if mat not in copies:
                    copies[mat] = mat.copy()
                obj.data.materials[i] = copies[mat]


def strand_optics(objects, values):
    from .studio import strand_material

    if not values:
        return
    isolate_materials(objects)
    for obj in objects:
        if not len(obj.data.materials):
            obj.data.materials.append(strand_material())
        for i, mat in enumerate(obj.data.materials):
            shader = (
                next(
                    (
                        n
                        for n in mat.node_tree.nodes
                        if n.type == "BSDF_HAIR_PRINCIPLED"
                    ),
                    None,
                )
                if mat and mat.use_nodes
                else None
            )
            if shader is None:
                mat = strand_material()
                obj.data.materials[i] = mat
                shader = next(
                    n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED"
                )
            shader.parametrization = "MELANIN"
            for key, value in values.items():
                if key not in {
                    "Melanin",
                    "Melanin Redness",
                    "Roughness",
                    "Radial Roughness",
                    "Coat",
                    "IOR",
                } or not np.isfinite(value):
                    raise ValueError(f"Invalid strand optical control {key}")
                if shader.inputs[key].is_linked:
                    raise ValueError(f"{mat.name}: {key} is texture-driven")
                shader.inputs[key].default_value = value


def hair_curves(obj):
    """Keep a procedural BGEN authoring object and copy its evaluated artist curves."""
    import bpy

    if obj.type == "CURVES" and not obj.modifiers:
        return obj
    obj.hide_viewport = False
    for col in obj.users_collection:
        col.hide_viewport = False
    bpy.context.view_layer.update()
    if obj.type == "CURVE":
        select_only([obj])
        bpy.ops.object.convert(target="CURVES")
        return bpy.context.view_layer.objects.active
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    geometry_set = ev.evaluated_geometry()
    data = geometry_set.curves
    if data is None or not len(data.points):
        raise ValueError(
            f"{obj.name} needs an evaluated hair Curves component or an exported Alembic groom"
        )
    if obj.type == "CURVES" and len(obj.data.points) == len(data.points):
        return obj
    name = obj.name
    copied = data.copy()
    for i, mat in enumerate(copied.materials):
        if mat:
            copied.materials[i] = mat.original
    obj.name = name + " · artist source"
    fitted = bpy.data.objects.new(name, copied)
    bpy.context.scene.collection.objects.link(fitted)
    fitted.matrix_world = obj.matrix_world.copy()
    obj.hide_render = True
    obj.hide_viewport = True
    return fitted


def members(cfg, role=None):
    import bpy

    return [
        bpy.data.objects[n]
        for item in cfg["layers"]
        if role is None or item["role"] == role
        for n in item["objects"]
    ]


def representation(cfg, kind):
    if kind not in {"cards", "strands"}:
        raise ValueError("Expected cards or strands")
    for role in ("cards", "strands", "guides"):
        for obj in members(cfg, role):
            obj.hide_render = role != kind
            obj.hide_viewport = role != kind


def scene_settings(cfg, samples):
    import bpy

    scene = bpy.context.scene
    if scene.camera is None:
        cam = bpy.data.objects.new(
            "Hair review camera", bpy.data.cameras.new("Orthographic review")
        )
        scene.collection.objects.link(cam)
        scene.camera = cam
    scene.camera.data.type = "ORTHO"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = cfg.get("seed", 41)
    scene.cycles.use_animated_seed = False
    scene.cycles.filter_width = cfg.get("filter_width", 0.75)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    return scene


def compose(path):
    import bpy
    from mathutils import Matrix
    from .interchange import import_objects
    from ..trials import fingerprint

    root, cfg = load_case(path)
    if "dna" in cfg and fingerprint(cfg["dna"]) != cfg["dna_sha256"]:
        raise ValueError("Actor DNA differs from the locked source")
    original = {o.name for o in bpy.context.scene.objects}
    scene = scene_settings(cfg, cfg["samples"])
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for item in cfg["layers"]:
        names = item["objects"]
        if item.get("source"):
            if original.intersection(names):
                raise ValueError(
                    f"Imported layer collides with an actor object: {names}"
                )
            objs = import_objects(item["source"], names)
            if any(o.name not in names for o in objs):
                raise ValueError(f"Unexpected imported object in {item['name']}")
        else:
            objs = [bpy.context.scene.objects[n] for n in names]
        for obj in objs:
            if item["role"] in {"strands", "facial", "guides"}:
                obj = hair_curves(obj)
            elif obj.type != "MESH":
                raise ValueError(f"{obj.name} must be an artist card mesh")
            if "transform" in item:
                obj.matrix_world = Matrix(item["transform"]) @ obj.matrix_world
        collection = bpy.data.collections.new("Hair · " + item["name"])
        scene.collection.children.link(collection)
        for obj in [bpy.data.objects[n] for n in names]:
            for col in list(obj.users_collection):
                col.objects.unlink(obj)
            collection.objects.link(obj)
        if item["role"] == "guides":
            collection.hide_render = True
    from .adapt_scene import sculpt_surface

    head = next(
        (
            o
            for o in scene.objects
            if o.name == cfg.get("head_object") or o.get("riglogic_role") == "head"
        ),
        None,
    )
    for item in cfg["layers"]:
        for name in item["objects"]:
            obj = bpy.data.objects[name]
            if obj.type == "CURVES" and head and obj.data.surface != head:
                sculpt_surface(obj, head)
    representation(cfg, "cards" if members(cfg, "cards") else "strands")
    bpy.context.view_layer.update()
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "imported.blend"), compress=True)


def fit(path):
    import bpy
    from .conform import install_edits

    root, cfg = load_case(path)
    for obj in members(cfg):
        obj.hide_viewport = False
    for layer in cfg["layers"]:
        for name in layer["objects"]:
            if layer.get("edits"):
                install_edits(bpy.data.objects[name], layer["edits"])
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "fitted.blend"), compress=True)


def capture(path, folder="geometry"):
    import bpy
    from .facial_check import geometry
    from .witness import locked_objects

    root, cfg = load_case(path)
    dst = root / folder
    dst.mkdir(exist_ok=True)
    # Hidden Blender objects do not evaluate Geometry Nodes in the viewport graph.
    for obj in members(cfg):
        obj.hide_viewport = False
        for collection in obj.users_collection:
            collection.hide_viewport = False
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    meta = {}
    for layer in cfg["layers"]:
        for name in layer["objects"]:
            obj = bpy.data.objects[name].evaluated_get(deps)
            world = np.asarray(obj.matrix_world)
            fields = {}
            if obj.type == "MESH":
                mesh = obj.data
                info = card_checks(mesh)
                if any(not slot for slot in mesh.materials) or not len(mesh.materials):
                    raise ValueError(f"Unresolved evaluated card material on {name}")
                info["materials"] = [m.name for m in mesh.materials]
                if folder == "qualified" and cfg.get("card_optics"):
                    info["card_optics"] = {}
                    for material in mesh.materials:
                        shader = next(
                            n
                            for n in material.node_tree.nodes
                            if n.type == "BSDF_PRINCIPLED"
                        )
                        values = {
                            k: float(shader.inputs[k].default_value)
                            for k in cfg["card_optics"]
                        }
                        if any(
                            not np.isclose(values[k], v, atol=1e-6)
                            for k, v in cfg["card_optics"].items()
                        ):
                            raise ValueError(
                                f"Evaluated card material differs from the optical edit: {material.name} {values}"
                            )
                        info["card_optics"][material.name] = values
                points = np.empty((len(mesh.vertices), 3), "f4")
                mesh.vertices.foreach_get("co", points.ravel())
                triangles = np.empty((len(mesh.loop_triangles), 3), "i4")
                mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
                loops = np.empty_like(triangles)
                mesh.loop_triangles.foreach_get("loops", loops.ravel())
                uv = np.empty((len(mesh.loops), 2), "f4")
                mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
                fields.update(tri=triangles, uv=uv[loops])
            elif obj.type == "CURVES":
                counts, points, radii = geometry(obj)
                fields.update(counts=counts, radius=radii)
                info = {"curves": len(counts), "points": len(points)}
            elif obj.type == "CURVE":
                counts, points = legacy_points(obj.data)
                radii = []
                for spline in obj.data.splines:
                    seq = (
                        spline.bezier_points
                        if spline.type == "BEZIER"
                        else spline.points
                    )
                    rr = np.empty(len(seq), "f4")
                    seq.foreach_get("radius", rr)
                    radii.append(rr)
                fields.update(
                    counts=counts,
                    radius=np.concatenate(radii) * layer["radius_scale_m"],
                )
                info = {"curves": len(counts), "points": len(points)}
            else:
                raise ValueError(f"Unsupported evaluated hair object {name}")
            if "radius" in fields:
                scales = np.linalg.svd(world[:3, :3], compute_uv=False)
                if scales.max() - scales.min() > 1e-5 * scales.max():
                    raise ValueError(
                        f"Apply nonuniform strand scale before import: {name}"
                    )
                fields["radius"] = fields["radius"] * scales.mean()
                mat = obj.data.materials[0] if len(obj.data.materials) else None
                shader = (
                    next(
                        (
                            n
                            for n in mat.node_tree.nodes
                            if n.type == "BSDF_HAIR_PRINCIPLED"
                        ),
                        None,
                    )
                    if mat and mat.use_nodes
                    else None
                )
                if shader and shader.parametrization == "MELANIN":
                    info["optics"] = {
                        n: float(shader.inputs[n].default_value)
                        for n in (
                            "Melanin",
                            "Melanin Redness",
                            "Roughness",
                            "Radial Roughness",
                            "Coat",
                            "IOR",
                        )
                        if n in shader.inputs
                    }
            fields["xyz"] = (points @ world[:3, :3].T + world[:3, 3]).astype("f4")
            np.savez(dst / (name + ".npz"), **fields)
            meta[name] = dict(info, role=layer["role"])
    if any(o.get("riglogic_role") for o in bpy.context.scene.objects):
        meta["protected"] = locked_objects()
    head = next(
        (
            o
            for o in bpy.context.scene.objects
            if o.name == cfg.get("head_object") or o.get("riglogic_role") == "head"
        ),
        None,
    )
    if head is None:
        raise ValueError("Name the actor head mesh in head_object")
    if head:
        native = head.evaluated_get(deps).data
        xyz = np.empty((len(native.vertices), 3), "f4")
        native.vertices.foreach_get("co", xyz.ravel())
        native.calc_loop_triangles()
        faces = np.empty((len(native.loop_triangles), 3), "i4")
        native.loop_triangles.foreach_get("vertices", faces.ravel())
        with (
            np.load(cfg.get("rest", cfg["surface"])) as signed,
            np.load(cfg.get("topology", cfg["surface"])) as index,
        ):
            head_xf = np.asarray(head.matrix_world)
            if not np.allclose(
                xyz @ head_xf[:3, :3].T + head_xf[:3, 3],
                signed["head" if "rest" in cfg else "xyz"],
                atol=2e-7,
                rtol=0,
            ) or not np.array_equal(
                faces, index["head" if "topology" in cfg else "triangles"]
            ):
                raise ValueError(
                    "The rendered actor mesh and declared collision head disagree"
                )
    (dst / "objects.json").write_text(json.dumps(meta, indent=2))


def render(path, kind, views, box=None, samples=None, label=None, optics=None):
    import bpy
    from ..hair_author.finalist_studio import camera

    root, cfg = load_case(path)
    representation(cfg, kind)
    if optics is not None:
        set_cards(members(cfg, "cards"), optics)
    scene = scene_settings(cfg, samples or cfg["samples"])
    cams = json.loads(Path(cfg["cameras"]).read_text())
    folder = root / (label or kind)
    folder.mkdir(exist_ok=True, parents=True)
    for name in views:
        cam = cams[name]
        if box:
            x, y, r, b = box
            if not (0 <= x < r <= cam["size"][0] and 0 <= y < b <= cam["size"][1]):
                raise ValueError("Crop outside camera sensor")
            projection = np.array(cam["projection"])
            projection[:, 3] -= [x, y]
            cam = dict(cam, projection=projection.tolist(), size=[r - x, b - y])
        camera(scene, cam)
        scene.render.filepath = str(folder / (name + ".png"))
        bpy.ops.render.render(write_still=True)
    (folder / "render.json").write_text(
        json.dumps(
            {
                "scene_sha256": fingerprint(bpy.data.filepath),
                "cameras_sha256": fingerprint(cfg["cameras"]),
                "device": scene.cycles.device,
                "engine": scene.render.engine,
                "seed": scene.cycles.seed,
                "samples": scene.cycles.samples,
                "filter_width": scene.cycles.filter_width,
                "denoising": scene.cycles.use_denoising,
                "box": box,
                "views": {n: fingerprint(folder / (n + ".png")) for n in views},
            },
            indent=2,
        )
    )
