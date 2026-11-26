"""Bind an imported, segmented garment while retaining the guide's sculpted folds."""

from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector, Matrix
from . import face_fit, inspect, face_native
from .blender import load_asset


def review(out, result):
    bounds = inspect.bounds()
    h = result["height"]
    x, y = result["center"]
    target = [x, y, result["floor"] + 0.907 * h]
    outer = bpy.data.collections["Outerwear"]
    expressions = face_native.REVIEW_EXPRESSIONS + [
        {"eyeLookInLeft": 1, "eyeLookOutRight": 1}
    ]
    for folder, hidden in [("bare", True), ("dressed", False)]:
        path = out / folder
        path.mkdir()
        outer.hide_render = hidden
        face_native.set_expression({})
        inspect.render(
            path,
            {"bounds": bounds},
            view={"target": target, "width": 0.205 * h, "azimuth": 0, "elevation": 0},
        )
        (path / "view.png").rename(path / "face-0.png")
        for i, values in enumerate(expressions[1:], 1):
            face_native.set_expression(values)
            bpy.context.scene.render.filepath = str(
                path / (f"face-{i}.png" if i < 6 else "gaze-right.png")
            )
            bpy.ops.render.render(write_still=True)
    face_native.set_expression({})
    outer.hide_render = False


def construct(options, out):
    base = set(bpy.context.scene.objects)
    bounds = np.array(inspect.bounds())
    low, high = bounds
    h = high[2] - low[2]
    torso = [
        o
        for o in base
        if o.type == "MESH" and o.find_armature() and not o.data.shape_keys
    ]
    if not torso:
        raise ValueError("A separately skinned torso is required")
    # Use all dressed-body surfaces so the hem and sleeves can follow legs and arms.
    body = [o for o in torso if o.name.startswith("Body / ")] or torso
    rig = body[0].find_armature()
    copies = []
    for part in body:
        proxy = part.copy()
        proxy.data = part.data.copy()
        bpy.context.collection.objects.link(proxy)
        copies.append(proxy)
    torso = copies[0]
    face_fit.activate(torso)
    for proxy in copies:
        proxy.select_set(True)
    if len(copies) > 1:
        bpy.ops.object.join()
    base.add(torso)
    load_asset(Path(options["garment"]))
    meshes = [o for o in set(bpy.context.scene.objects) - base if o.type == "MESH"]
    if not meshes:
        raise ValueError("Garment export contains no mesh")
    outer = bpy.data.collections.new("Outerwear")
    bpy.context.scene.collection.children.link(outer)
    all_xyz = np.vstack([face_fit.points(o) for o in meshes])
    mid = (all_xyz.min(0) + all_xyz.max(0)) / 2
    shoulder = low[2] + 0.855 * h
    hem = low[2] + (0.25 if options["translucent"] else 0.36) * h
    scale = (shoulder - hem) / np.ptp(all_xyz[:, 2])
    goal = np.array(
        [
            (low[0] + high[0]) / 2,
            np.median(face_fit.points(torso)[:, 1]),
            (hem + shoulder) / 2,
        ]
    )
    transform = Matrix.Translation(Vector(goal - scale * mid)) @ Matrix.Scale(scale, 4)
    shell = max(meshes, key=lambda o: np.ptp(face_fit.points(o)[:, 2]))
    for part in meshes:
        world = transform @ part.matrix_world
        part.parent = rig
        part.matrix_world = world
        for owner in list(part.users_collection):
            owner.objects.unlink(part)
        outer.objects.link(part)
        bpy.context.view_layer.update()
        face_fit.activate(torso)
        part.select_set(True)
        bpy.ops.object.data_transfer(
            data_type="VGROUP_WEIGHTS",
            vert_mapping="POLYINTERP_NEAREST",
            layers_select_src="ALL",
            layers_select_dst="NAME",
            use_create=True,
        )
        face_fit.activate(part)
        bpy.ops.object.vertex_group_limit_total(limit=4, group_select_mode="ALL")
        bpy.ops.object.vertex_group_normalize_all(lock_active=False)
        part.modifiers.new("Fitted garment weights", "ARMATURE").object = rig
        if part == shell:
            if options["translucent"]:
                for mat in part.data.materials:
                    if not mat or not mat.use_nodes:
                        continue
                    shader = next(
                        (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"),
                        None,
                    )
                    if shader:
                        for k, v in {
                            "Alpha": 0.31,
                            "Transmission Weight": 0.53,
                            "Roughness": 0.29,
                            "IOR": 1.44,
                        }.items():
                            for link in list(shader.inputs[k].links):
                                mat.node_tree.links.remove(link)
                            shader.inputs[k].default_value = v
                        mat.surface_render_method = "DITHERED"
            xyz = face_fit.points(part)
            pins = part.vertex_groups.new(name="Shoulder pins")
            pins.add(
                np.flatnonzero(xyz[:, 2] > shoulder - 0.052 * h).tolist(),
                1.0,
                "REPLACE",
            )
            cloth = part.modifiers.new("Cloth", "CLOTH")
            cloth.settings.vertex_group_mass = pins.name
            cloth.collision_settings.distance_min = 0.002 * h
    base.remove(torso)
    bpy.data.objects.remove(torso, do_unlink=True)
    for o in base:
        if o.type == "MESH" and o.find_armature() and not o.data.shape_keys:
            o.modifiers.new("Garment contact", "COLLISION")
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.device = "CPU"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "layered.blend"))
    return {
        "height": float(h),
        "floor": float(low[2]),
        "center": goal[:2].tolist(),
        "scale": float(scale),
        "garment_objects": [o.name for o in meshes],
        "shell": shell.name,
    }
