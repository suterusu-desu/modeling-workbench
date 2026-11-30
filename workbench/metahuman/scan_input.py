"""Create a metric mesh capture and a matched perspective frame for UE mesh tracking."""

import json
import hashlib
import math
from pathlib import Path

import numpy as np


def metric_frame(camera, height_m):
    front, up = (np.array(camera[k], float) for k in ("front", "up"))
    front /= np.linalg.norm(front)
    up /= np.linalg.norm(up)
    chin = np.array(camera["chin"], float)
    height = (np.asarray(camera["crown"]) - chin) @ up
    if abs(front @ up) > 1e-5 or not 0 < height_m or not height > 0:
        raise ValueError("Invalid orthographic registration or crown-to-chin height")
    axes = np.stack([front, np.cross(up, front), up]) * (height_m / height)
    result = np.eye(4)
    result[:3, :3] = axes
    result[:3, 3] = -axes @ chin
    return result


def prepare(source, camera, output, height_m=0.24):
    import bpy
    from mathutils import Matrix, Vector

    from ..blender import load_asset
    from ..face_fit import points
    from .conform import studio

    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = metric_frame(camera, height_m)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(source)
    (head,) = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    head.data.transform(Matrix(frame) @ head.matrix_world)
    head.parent = None
    head.matrix_world = Matrix.Identity(4)
    bpy.context.view_layer.update()
    anterior = float(points(head)[:, 0].max())
    head.name = "Scan"
    path = output / "Scan.fbx"
    bpy.ops.object.select_all(action="DESELECT")
    head.select_set(True)
    bpy.context.view_layer.objects.active = head
    bpy.ops.export_scene.fbx(
        filepath=str(path),
        use_selection=True,
        object_types={"MESH"},
        axis_forward="Y",
        axis_up="Z",
        apply_scale_options="FBX_SCALE_UNITS",
        bake_anim=False,
        mesh_smooth_type="FACE",
        path_mode="COPY",
        embed_textures=True,
    )
    fov = 20.0
    center = Vector((0, 0, height_m / 2))
    distance = anterior + height_m * 0.7 / math.tan(math.radians(fov / 2))
    scene = studio(center, height_m * 1.45, 2048, 4)
    scene.render.film_transparent = False
    scene.camera.data.type = "PERSP"
    scene.camera.data.angle = math.radians(fov)
    scene.camera.location = center + Vector((distance, 0, 0))
    scene.camera.rotation_euler = Vector((-1, 0, 0)).to_track_quat("-Z", "Y").to_euler()
    from ..strand_studio import local_cycles_device

    local_cycles_device(scene)
    scene.render.filepath = str(output / "tracking-front.png")
    bpy.ops.render.render(write_still=True)
    with source.open("rb") as stream:
        source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with path.open("rb") as stream:
        fbx_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    record = dict(
        source=str(source.resolve()),
        sha256=source_digest,
        frame=frame.tolist(),
        height_m=height_m,
        camera_x_cm=100 * distance,
        center_z_cm=50 * height_m,
        fov=fov,
        triangles=len(head.data.polygons),
        fbx_sha256=fbx_digest,
        candidates={"bare-head": {"path": str(path.resolve())}},
    )
    (output / "export.json").write_text(json.dumps(record, indent=2))
    return record
