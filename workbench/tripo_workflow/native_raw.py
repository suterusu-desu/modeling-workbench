"""Blender-only geometric readback and matched, unretouched Cycles photography."""

import math
from pathlib import Path


def meshes():
    import bpy

    return [
        o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render
    ]


def inspect_raw(seam_mm):
    import bpy

    from ..inspect import bounds

    result = {
        "blender": bpy.app.version_string,
        "space": "Blender import world metres; Z up",
        "bounds": list(bounds()),
        "objects": [],
        "images": [],
    }
    seam = []
    for obj in meshes():
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        data = evaluated.data
        data.calc_loop_triangles()
        result["objects"].append(
            {
                "name": obj.name,
                "vertices": len(data.vertices),
                "triangles": len(data.loop_triangles),
                "uv_layers": [x.name for x in data.uv_layers],
            }
        )
        if seam_mm is not None:
            import bmesh

            bm = bmesh.new()
            try:
                bm.from_mesh(data)
                bm.transform(obj.matrix_world)
                bv = len(bm.verts)
                be = sum(e.is_boundary for e in bm.edges)
                bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=seam_mm * 0.001)
                seam.append(
                    {
                        "object": obj.name,
                        "input_vertices": bv,
                        "coincident_vertices_merged": bv - len(bm.verts),
                        "boundary_edges_before": be,
                        "boundary_edges_after": sum(e.is_boundary for e in bm.edges),
                    }
                )
            finally:
                bm.free()
    if not any(o["triangles"] for o in result["objects"]):
        raise ValueError("No visible imported triangles")
    for im in bpy.data.images:
        if (
            im.type == "IMAGE"
            and im.users
            and im.name not in {"Render Result", "Viewer Node"}
        ):
            result["images"].append(
                {"name": im.name, "size": list(im.size), "packed": bool(im.packed_file)}
            )
    if seam_mm is not None:
        result["seam"] = {
            "distance_mm": seam_mm,
            "objects": seam,
            "method": "Evaluated mesh copied per object to world-space BMesh; never wrote the imported mesh or source. UV splits can be intentional.",
        }
    return result


def frame(calibration):
    import numpy as np
    from mathutils import Vector

    from ..inspect import bounds

    def vec(k, default):
        a = np.asarray(calibration.get(k, default), float)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Invalid calibration vector " + k)
        return Vector(a)

    if set(calibration) - {"front", "up", "center", "span", "crown", "chin"}:
        raise ValueError("Unknown candidate camera calibration")
    forward = vec("front", (0, -1, 0))
    up = vec("up", (0, 0, 1))
    if min(forward.length, up.length) < 1e-8:
        raise ValueError("Camera axes must be nonzero")
    forward.normalize()
    up.normalize()
    if abs(forward.dot(up)) > 0.001:
        raise ValueError("Front and up axes must be perpendicular")
    low, high = map(Vector, bounds())
    ext = high - low
    if "crown" in calibration or "chin" in calibration:
        if not {"crown", "chin"} <= set(calibration) or {"span", "center"} & set(
            calibration
        ):
            raise ValueError(
                "Choose crown and chin together, or an explicit center and span"
            )
        crown = vec("crown", None)
        chin = vec("chin", None)
        face_height = (crown - chin).dot(up)
        if face_height <= 0:
            raise ValueError("Crown must be above chin")
        # Crown at 7% and chin at 81%, leaving the natural mid-neck visible.
        span = face_height / 0.74
        center = Vector((crown + chin) * 0.5) - up * (0.06 * span)
        method = "Crown/chin similarity framing; crown 7%, chin 81%"
    else:
        span = float(calibration.get("span", max(ext) * 1.18))
        center = vec("center", (low + high) * 0.5)
        method = (
            "Explicit calibrated orthographic frame"
            if "span" in calibration
            else "Automatic whole-asset bounds; no anatomical registration"
        )
    if not math.isfinite(span) or span <= 0:
        raise ValueError("Camera span must be finite and positive")
    return forward, up, center, span, method, max(ext.length, span)


def photograph(job):
    import bpy
    from mathutils import Matrix

    from ..strand_studio import local_cycles_device

    forward, up, center, span, method, extent = frame(job.get("calibration", {}))
    for o in bpy.context.scene.objects:
        if o.type in ("LIGHT", "CAMERA"):
            o.hide_render = True
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    devices = local_cycles_device(scene)
    scene.cycles.samples = job["samples"]
    scene.cycles.seed = 7523
    scene.cycles.use_animated_seed = False
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = scene.render.resolution_y = job["resolution"]
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Matched overcast")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.83
    # A single broad overhead contribution preserves form. No left/right key.
    disk = bpy.data.lights.new("Diffuse overhead", "AREA")
    disk.shape = "DISK"
    disk.size = 3.5 * span
    disk.energy = 18 * span**2
    lamp = bpy.data.objects.new("Diffuse overhead", disk)
    scene.collection.objects.link(lamp)
    lamp.location = center + up * 2 * span
    lamp.rotation_euler = (-up).to_track_quat("-Z", "Y").to_euler()
    cam = bpy.data.cameras.new("Matched orthographic")
    obj = bpy.data.objects.new("Matched orthographic", cam)
    scene.collection.objects.link(obj)
    scene.camera = obj
    cam.type = "ORTHO"
    cam.ortho_scale = span
    cam.clip_start = max(0.000001, extent * 0.0001)
    cam.clip_end = extent * 8
    clay = bpy.data.materials.new("Neutral geometry clay")
    clay.diffuse_color = (0.32, 0.32, 0.32, 1)
    clay.use_nodes = True
    bs = clay.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = clay.diffuse_color
    bs.inputs["Roughness"].default_value = 0.86
    bs.inputs["Specular IOR Level"].default_value = 0.15
    side = up.cross(forward).normalized()
    views = {
        "front": forward,
        "three-quarter": (forward + side).normalized(),
        "left-profile": side,
        "right-profile": -side,
        "back": -forward,
    }
    manifest = {}
    if "camera_angles" in job:
        views = {}
        for name, (yaw, pitch) in job["camera_angles"].items():
            yaw, pitch = math.radians(yaw), math.radians(pitch)
            horizontal = forward * math.cos(yaw) + side * math.sin(yaw)
            views[name] = horizontal * math.cos(pitch) + up * math.sin(pitch)
    for name, toward in views.items():
        right = up.cross(toward).normalized()
        camera_up = toward.cross(right).normalized()
        rot = Matrix([right, camera_up, toward]).transposed().to_4x4()
        rot.translation = center + toward * (extent * 3)
        obj.matrix_world = rot
        manifest[name] = {
            "matrix_world": [list(row) for row in rot],
            "ortho_span_m": span,
        }
        for kind, override in (("overcast", None), ("clay", clay)):
            bpy.context.view_layer.material_override = override
            scene.render.filepath = str(
                Path(job["output"]) / (name + "-" + kind + ".png")
            )
            bpy.ops.render.render(write_still=True)
    return {
        "views": manifest,
        "framing": method,
        "center_m": list(center),
        "devices": devices,
        "engine": "CYCLES",
        "lighting": "Uniform neutral environment 0.83; broad overhead disk, no side key",
        "samples": scene.cycles.samples,
        "resolution": job["resolution"],
        "blender": bpy.app.version_string,
    }
