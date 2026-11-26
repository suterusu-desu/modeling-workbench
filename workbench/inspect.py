"""Native inspection of imported data; geometry and rig evidence use Blender axes."""

import math
from collections import Counter

from . import materials


def bounds():
    import bpy
    import numpy as np

    deps = bpy.context.evaluated_depsgraph_get()
    lows, highs = [], []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(deps)
        verts = evaluated.data.vertices
        if not verts:
            continue
        xyz = np.empty(len(verts) * 3, dtype=np.float32)
        verts.foreach_get("co", xyz)
        matrix = np.asarray(evaluated.matrix_world)
        world = xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        lows.append(world.min(axis=0))
        highs.append(world.max(axis=0))
    if not lows:
        raise ValueError("Asset contains no visible mesh vertices")
    return np.min(lows, axis=0).tolist(), np.max(highs, axis=0).tolist()


def inventory():
    import bpy
    import numpy as np

    low, high = bounds()
    report = {
        "blender": bpy.app.version_string,
        "space": "Blender world, Z up",
        "bounds": [low, high],
        "floor_z": low[2],
        "meshes": [],
        "armatures": [],
        "materials": [materials.describe(m) for m in bpy.data.materials if m.users],
        "actions": [a.name for a in bpy.data.actions],
    }
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE":
            report["armatures"].append(
                {
                    "name": obj.name,
                    "bones": [
                        {
                            "name": b.name,
                            "parent": b.parent.name if b.parent else None,
                            "deform": b.use_deform,
                            "rest_matrix": [list(row) for row in b.matrix_local],
                        }
                        for b in obj.data.bones
                    ],
                }
            )
        if obj.type != "MESH":
            continue
        mesh = obj.data
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", loops)
        uses = np.bincount(loops, minlength=len(mesh.edges))
        rig = obj.find_armature()
        groups = {
            g.index
            for g in obj.vertex_groups
            if rig and g.name in rig.data.bones and rig.data.bones[g.name].use_deform
        }
        weights = Counter()
        if rig:
            for vertex in mesh.vertices:
                values = [w.weight for w in vertex.groups if w.group in groups and w.weight > 0]
                weights["unweighted"] += not values
                weights["over_four"] += len(values) > 4
                weights["off_unit_sum"] += abs(sum(values) - 1) > 0.001
        mesh.calc_loop_triangles()
        report["meshes"].append(
            {
                "name": obj.name,
                "vertices": len(mesh.vertices),
                "faces": len(mesh.polygons),
                "triangles": len(mesh.loop_triangles),
                "face_sides": dict(Counter(str(p.loop_total) for p in mesh.polygons)),
                "boundary_edges": int((uses == 1).sum()),
                "loose_edges": int((uses == 0).sum()),
                "edges_over_two_faces": int((uses > 2).sum()),
                "uv_layers": list(mesh.uv_layers.keys()),
                "slots": [s.material.name if s.material else None for s in obj.material_slots],
                "slot_faces": dict(Counter(str(p.material_index) for p in mesh.polygons)),
                "shape_keys": list(mesh.shape_keys.key_blocks.keys()) if mesh.shape_keys else [],
                "armature": rig.name if rig else None,
                "deform_weights": dict(weights) if rig else None,
            }
        )
    return report


def render(out, report, pose=None, guide=None, view=None, turntable=True):
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = False
    scene.render.resolution_x = scene.render.resolution_y = 320
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.world = bpy.data.worlds.new("Review background")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.46, 0.50, 1)
    if view and (view.get("studio") or bpy.data.objects.get("Wrapped skin")):
        from .blender import studio_lighting
        studio_lighting(scene, report["bounds"], view.get("target") or [(a+b)/2 for a,b in zip(*report["bounds"])])
        scene.render.resolution_x = scene.render.resolution_y = 1024
        scene.cycles.samples = 16
    else:
        lamp = bpy.data.lights.new("Review key", "SUN")
        lamp.energy = 2.5
        sun = bpy.data.objects.new("Review key", lamp)
        scene.collection.objects.link(sun)
        sun.rotation_euler = (0.55, -0.55, -0.4)
    data = bpy.data.cameras.new("Review camera")
    camera = bpy.data.objects.new("Review camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    data.type = "ORTHO"
    low, high = map(Vector, report["bounds"])
    center = (low + high) / 2
    size = max(0.001, (high - low).length)
    data.clip_start = size / 1000
    data.clip_end = size * 10

    def capture(name, target, angle, width, elevation=math.atan(0.10)):
        direction = Vector(
            (
                math.sin(angle) * math.cos(elevation),
                -math.cos(angle) * math.cos(elevation),
                math.sin(elevation),
            )
        )
        camera.location = target + direction * size * 2
        camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        data.ortho_scale = width
        scene.render.filepath = str(out / name)
        bpy.ops.render.render(write_still=True)

    report["frames"] = []
    if turntable:
        for i in range(8):
            name = f"orbit-{i}.png"
            capture(name, center, math.tau * i / 8, size * 1.06)
            report["frames"].append(name)
        # A reproducible upper-region view; anatomical correspondence needs human review.
        upper = Vector((center.x, center.y, low.z + 0.85 * (high.z - low.z)))
        capture("upper.png", upper, 0, size * 0.38)
    if view:
        capture(
            "view.png",
            Vector(view.get("target", center)),
            math.radians(view["azimuth"]),
            view.get("width", size * 1.06),
            math.radians(view["elevation"]),
        )
    if pose:
        rig = bpy.data.objects[pose["rig"]]
        bone = rig.pose.bones[pose["bone"]]
        bone.rotation_mode = "XYZ"
        bone.rotation_euler.rotate_axis(pose["axis"], math.radians(float(pose["degrees"])))
        bpy.context.view_layer.update()
        capture("pose.png", center, 0, size * 1.06)
        report["pose"] = pose
    if guide:
        from pathlib import Path

        overlay(out, Path(guide), capture, center, size)


def overlay(out, guide, capture, center, size):
    import bpy

    from .blender import load_asset

    def flat(obj, color):
        mat = bpy.data.materials.new("Review overlay")
        mat.diffuse_color = (*color, 1)
        obj.data = obj.data.copy()
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    original = set(bpy.context.scene.objects)
    for obj in original:
        if obj.type == "MESH":
            flat(obj, (0.95, 0.31, 0.06))
    load_asset(guide)
    for obj in set(bpy.context.scene.objects) - original:
        if obj.type == "MESH":
            flat(obj, (0.04, 0.20, 0.92))
            wire = obj.modifiers.new("Guide cage", "WIREFRAME")
            wire.thickness = size * 0.001
    capture("overlay.png", center, 0, size * 1.06)


def contact(first, second):
    """Count triangle intersections between two evaluated meshes in the same world frame."""
    import bpy
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()

    def tree(name):
        obj = bpy.data.objects[name].evaluated_get(deps)
        if obj.type != "MESH":
            raise ValueError("Contact comparison needs two meshes")
        mesh = obj.data
        mesh.calc_loop_triangles()
        return BVHTree.FromPolygons(
            [obj.matrix_world @ v.co for v in mesh.vertices],
            [tuple(t.vertices) for t in mesh.loop_triangles],
            all_triangles=True,
        )

    if first == second:
        raise ValueError("Choose two distinct meshes")
    pairs = tree(first).overlap(tree(second))
    return {"objects": [first, second], "intersection_pairs": len(pairs), "first_pairs": pairs[:32]}
