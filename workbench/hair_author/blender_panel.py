"""Trusted Blender sidebar and native editable guide scene for the lock authoring manifest."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .edits import arc, protected_count, read_state, stored_controls

HEAD = "Scalp • signed LOD0"
VOLUME = "Source volume • editable lock faces"
WIRES = "Centerline guides"
HOST_PYTHON = None
_CLASSES = []


def mesh_object(name, xyz, triangles):
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set("co", np.asarray(xyz, "f4").ravel())
    mesh.loops.add(triangles.size)
    mesh.loops.foreach_set("vertex_index", np.asarray(triangles, "i4").ravel())
    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set("loop_start", np.arange(0, triangles.size, 3, dtype="i4"))
    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def material(name, color):
    import bpy

    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = color
    return mat


def uv_density(obj, uv, folder):
    import bpy

    mesh = obj.data
    loops = np.asarray(uv, "f4").reshape(-1, 2)
    if len(loops) != len(mesh.loops):
        raise ValueError("UV corner order differs from native scalp triangles")
    mesh.uv_layers.new(name="Scalp UV0").uv.foreach_set("vector", loops.ravel())
    path = folder / "hairline_density.png"
    if not path.exists():
        return
    image = bpy.data.images.load(str(path))
    image.name = "Hairline density • scalp UV"
    image.use_fake_user = True
    image.colorspace_settings.name = "Non-Color"
    image.pack()
    # Texture display samples the original raster at each shaded pixel; a color
    # painted only at scalp vertices would blur the hairline across large faces.
    mat = mesh.materials[0]
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    tex = nodes.new("ShaderNodeTexImage")
    tex.name = "Scalp density image"
    tex.image = image
    uvmap = nodes.new("ShaderNodeUVMap")
    uvmap.uv_map = mesh.uv_layers.active.name
    mat.node_tree.links.new(uvmap.outputs["UV"], tex.inputs["Vector"])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.name = "Show scalp density"
    mix.inputs[0].default_value = 0.0
    mix.inputs[1].default_value = mat.diffuse_color
    mat.node_tree.links.new(tex.outputs["Color"], mix.inputs[2])
    mat.node_tree.links.new(
        mix.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"]
    )
    nodes.active = tex


def new_wire(lock, collection):
    import bpy

    guide = bpy.data.curves.new(f"Lock {lock['lock_id']:03d}", "CURVE")
    guide.dimensions = "3D"
    guide.resolution_u = 6
    guide.bevel_depth = 0.00048
    guide.bevel_resolution = 2
    guide.materials.append(material("Centerline charcoal", (0.028, 0.017, 0.009, 1)))
    p = np.asarray(lock["points_m"], float)
    stored = stored_controls(lock)
    stop = protected_count(p, lock.get("root_anchor_mm", 40.0))
    spline = guide.splines.new("BEZIER")
    spline.bezier_points.add(len(p) - 1)
    for i, knot in enumerate(spline.bezier_points):
        knot.co = stored["co"][i]
        knot.handle_left_type = knot.handle_right_type = "FREE"
        knot.handle_left = stored["left"][i]
        knot.handle_right = stored["right"][i]
        knot.hide = i < stop
    obj = bpy.data.objects.new(f"Lock {lock['lock_id']:03d} • {lock['role']}", guide)
    obj["lock_id"] = lock["lock_id"]
    collection.objects.link(obj)
    obj.lock_location = obj.lock_rotation = obj.lock_scale = (True, True, True)
    obj.show_in_front = True
    obj["authored_controls"] = json.dumps(controls(obj), separators=(",", ":"))
    return obj


def controls(obj):
    pts = obj.data.splines[0].bezier_points
    return {
        key: [list(obj.matrix_world @ getattr(p, attr)) for p in pts]
        for key, attr in (
            ("co", "co"),
            ("left", "handle_left"),
            ("right", "handle_right"),
        )
    }


def lock_faces(labels, doc, obj):
    mats = obj.data.materials
    mats.clear()
    mats.append(material("Pruned volume", (0.11, 0.11, 0.11, 1)))
    slots = np.zeros(max([v["lock_id"] for v in doc["locks"]] + [-1]) + 2, np.int32)
    for n, lock in enumerate(doc["locks"], 1):
        m = material(f"Lock region {lock['lock_id']:03d}", tuple(lock["rgba"]))
        m["region_rgba"] = list(lock["rgba"])
        mats.append(m)
        slots[lock["lock_id"] + 1] = n
    if (
        len(labels) != len(obj.data.polygons)
        or np.min(labels, initial=-1) < -1
        or np.max(labels, initial=-1) >= len(slots) - 1
    ):
        raise ValueError("Face labels do not match the source volume")
    obj.data.polygons.foreach_set("material_index", slots[labels + 1])


def display(scene):
    import bpy

    use_density = scene.hair_density
    mat = bpy.data.objects[HEAD].data.materials[0]
    if mat.node_tree and mat.node_tree.nodes.get("Show scalp density"):
        mat.node_tree.nodes["Show scalp density"].inputs[0].default_value = float(
            use_density
        )
    for ob in bpy.data.objects:
        if ob.name == VOLUME:
            ob.hide_set(use_density)
    for mat in bpy.data.objects[VOLUME].data.materials:
        if mat and "region_rgba" in mat:
            mat.diffuse_color = (
                tuple(mat["region_rgba"])
                if scene.hair_falsecolor
                else (0.22, 0.19, 0.17, 1.0)
            )
    for area in bpy.context.screen.areas if bpy.context.screen else ():
        if area.type == "VIEW_3D":
            area.spaces.active.shading.color_type = (
                "TEXTURE" if use_density else "MATERIAL"
            )


def phase(scene):
    import bpy

    return (
        Path(bpy.data.filepath).resolve().parent
        if bpy.data.filepath
        else Path(scene["hair_build_folder"])
    )


def load_editable(scene, folder):
    import bpy

    doc, labels, revision = read_state(folder)
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    collection = bpy.data.collections.get(WIRES) or bpy.data.collections.new(WIRES)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    for old in list(collection.objects):
        curve = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if curve.users == 0:
            bpy.data.curves.remove(curve)
    lock_faces(labels, doc, bpy.data.objects[VOLUME])
    for lock in doc["locks"]:
        new_wire(lock, collection)
    scene["hair_revision"] = revision
    bpy.context.view_layer.update()


def capture(scene, folder):
    """Capture actual cubic handle bends in downstream wire stations and preserve native handles."""
    import bpy
    from mathutils import Vector
    from mathutils.geometry import interpolate_bezier

    doc, _, revision = read_state(folder)
    if revision != scene["hair_revision"]:
        raise ValueError("Guides changed on disk. Reload from disk before syncing.")
    locks = {k["lock_id"]: k for k in doc["locks"]}
    ops = []
    for obj in bpy.data.collections[WIRES].objects:
        now = controls(obj)
        before = json.loads(obj["authored_controls"])
        if all(np.allclose(now[k], before[k], atol=2e-7, rtol=0) for k in now):
            continue
        idx = obj["lock_id"]
        p = np.asarray(locks[idx]["points_m"])
        co = np.array(now["co"])
        if len(co) != len(p):
            raise ValueError("Preserve the guide station count while editing handles")
        # Lock every control of each cubic segment touching the protected arc.
        # Restoring only knots allows a free tangent to loop through the scalp.
        stop = protected_count(p, locks[idx].get("root_anchor_mm", 40.0))
        for key, attr in (
            ("co", "co"),
            ("left", "handle_left"),
            ("right", "handle_right"),
        ):
            now[key][:stop] = before[key][:stop]
            for i, pt in enumerate(obj.data.splines[0].bezier_points[:stop]):
                setattr(pt, attr, before[key][i])
        if all(np.allclose(now[k], before[k], atol=2e-7, rtol=0) for k in now):
            continue
        cubic = []
        for i in range(stop - 1, len(co) - 1):
            seg = interpolate_bezier(
                Vector(now["co"][i]),
                Vector(now["right"][i]),
                Vector(now["left"][i + 1]),
                Vector(now["co"][i + 1]),
                9,
            )
            cubic.extend(tuple(v) for v in seg[:-1])
        cubic = np.array(cubic + [tuple(now["co"][-1])])
        d = arc(cubic)
        s = arc(p[stop - 1 :])
        out = p.copy()
        out[stop - 1 :] = np.column_stack(
            [np.interp(s * d[-1] / max(s[-1], 1e-12), d, c) for c in cubic.T]
        )
        ops.append(
            {"op": "wire", "lock_id": idx, "points_m": out.tolist(), "curve": now}
        )
    return ops


def submit(folder, operation):
    exe = HOST_PYTHON or os.environ.get("MODELING_HOST_PYTHON")
    if not exe:
        raise ValueError(
            "Install the Hair Author panel from the workbench host environment"
        )
    # Only trusted locally installed code chooses the interpreter and import root.
    root = Path(__file__).resolve().parents[2]
    expr = "import json,sys;sys.path.insert(0,sys.argv[1]);from workbench.hair_author.edits import apply_edit;print(json.dumps(apply_edit(sys.argv[2], json.load(sys.stdin))))"
    ret = subprocess.run(
        [exe, "-I", "-c", expr, str(root), str(folder)],
        input=json.dumps(operation),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if ret.returncode:
        raise ValueError(ret.stderr.strip().splitlines()[-1])
    return json.loads(ret.stdout)


def selected_faces(context):
    import bpy

    obj = context.active_object
    if obj is None or obj.name != VOLUME:
        raise ValueError("Select faces on the Source volume in Face Select mode")
    if obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    selection = np.empty(len(obj.data.polygons), bool)
    obj.data.polygons.foreach_get("select", selection)
    if not selection.any():
        raise ValueError("Select at least one source volume face")
    return np.flatnonzero(selection).tolist()


def operate(context, action):
    import bpy

    scene = context.scene
    folder = phase(scene)
    if Path(bpy.data.filepath).stem == "locks-original":
        raise ValueError("The pre-fit snapshot is read-only. Open locks.blend to edit.")
    idx = scene.hair_target
    if action == "reload":
        load_editable(scene, folder)
        display(scene)
        return
    if action == "choose":
        doc, _, _ = read_state(folder)
        lock_ids = {v["lock_id"] for v in doc["locks"]}
        if idx not in lock_ids:
            raise ValueError(f"Unknown lock {idx}")
        obj = next(
            v for v in bpy.data.collections[WIRES].objects if v["lock_id"] == idx
        )
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        return
    selected = selected_faces(context) if action in {"split", "reassign"} else None
    if context.object and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    operations = capture(scene, folder)
    if action == "merge":
        sources = [
            v["lock_id"]
            for v in context.selected_objects
            if "lock_id" in v and v["lock_id"] != idx
        ]
        operations.append({"op": "merge", "lock_id": idx, "source_ids": sources})
    elif action in {"split", "reassign"}:
        operations.append({"op": action, "lock_id": idx, "face_ids": selected})
    elif action == "prune":
        operations.append({"op": action, "lock_id": idx})
    if operations:
        submit(
            folder,
            {
                "op": "batch",
                "expected_revision": scene["hair_revision"],
                "operations": operations,
            },
        )
        load_editable(scene, folder)
        display(scene)
    # Persist the same checked state in the editable file for an ordinary reopen.
    if bpy.data.filepath:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath, compress=True)


def register():
    import bpy

    if _CLASSES:
        return

    class HA_OT_lock(bpy.types.Operator):
        bl_idname = "hair_author.lock"
        bl_label = "Edit hair locks"
        action: bpy.props.StringProperty()

        def execute(self, context):
            try:
                operate(context, self.action)
            except (OSError, ValueError, RuntimeError, KeyError, StopIteration) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            return {"FINISHED"}

    class HA_PT_author(bpy.types.Panel):
        bl_label = "Hair Author"
        bl_idname = "HA_PT_author"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Hair Author"

        @classmethod
        def poll(cls, context):
            return "hair_revision" in context.scene

        def draw(self, context):
            ui = self.layout
            scene = context.scene
            ui.prop(scene, "hair_falsecolor")
            ui.prop(scene, "hair_density")
            if Path(bpy.data.filepath).stem == "locks-original":
                ui.label(text="Pre-fit snapshot • read-only")
                return
            ui.prop(scene, "hair_target")
            for key, label in (
                ("choose", "Edit target centerline"),
                ("reassign", "Assign selected faces to target"),
                ("split", "Split selected faces from target"),
                ("merge", "Merge selected wires into target"),
                ("prune", "Prune target lock"),
            ):
                ui.operator("hair_author.lock", text=label).action = key
            ui.separator()
            ui.operator(
                "hair_author.lock", text="Sync to manifest + save"
            ).action = "sync"
            ui.operator(
                "hair_author.lock", text="Reload manifest from disk"
            ).action = "reload"

    _CLASSES.extend([HA_OT_lock, HA_PT_author])
    for cls in _CLASSES:
        bpy.utils.register_class(cls)

    def refresh(scene, context):
        if "hair_revision" in scene:
            display(scene)

    bpy.types.Scene.hair_falsecolor = bpy.props.BoolProperty(
        name="False-color locks", default=True, update=refresh
    )
    bpy.types.Scene.hair_density = bpy.props.BoolProperty(
        name="Scalp UV density", default=False, update=refresh
    )
    bpy.types.Scene.hair_target = bpy.props.IntProperty(name="Target lock ID", min=0)


def unregister():
    import bpy

    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    _CLASSES.clear()
    for k in ("hair_falsecolor", "hair_density", "hair_target"):
        if hasattr(bpy.types.Scene, k):
            delattr(bpy.types.Scene, k)
