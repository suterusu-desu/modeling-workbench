"""Render a CPU walk cycle and arms-up test from the actual assembled rig."""

import math
import bpy
from mathutils import Quaternion, Vector
from . import inspect


def capture(out):
    rig = next(
        o
        for o in bpy.context.scene.objects
        if o.type == "ARMATURE"
        and any(b.name.lower().endswith("head") for b in o.data.bones)
    )
    lookup = {b.name.split(":")[-1].lower(): b for b in rig.pose.bones}

    def rotate(name, axis, angle):
        bone = lookup.get(name.lower())
        if bone is None:
            raise ValueError("Missing deformation-test bone " + name)
        basis = (rig.matrix_world @ bone.bone.matrix_local).to_quaternion()
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = Quaternion(basis.inverted() @ Vector(axis), angle)

    scene = bpy.context.scene
    scene.render.fps = 12
    bounds = inspect.bounds()
    for i in range(36):
        phase = math.tau * min(i, 23) / 24
        lift = 0 if i < 24 else math.sin(math.pi * (i - 23) / 13)
        for side, sign in (("Left", 1), ("Right", -1)):
            moving = math.sin(phase) * sign if i < 24 else 0
            rotate(side + "UpLeg", (1, 0, 0), moving * 0.42)
            rotate(side + "Leg", (1, 0, 0), -0.58 * max(0, -moving))
            rotate(side + "Arm", (0, 1, 0), -sign * lift * 1.48)
            arm = lookup[(side + "Arm").lower()]
            basis = (rig.matrix_world @ arm.bone.matrix_local).to_quaternion()
            arm.rotation_quaternion = arm.rotation_quaternion @ Quaternion(
                basis.inverted() @ Vector((1, 0, 0)), -moving * 0.32
            )
            rotate(
                side + "ForeArm", (1, 0, 0), 0.17 + 0.25 * max(0, moving) + 0.16 * lift
            )
        for bone in lookup.values():
            if bone.rotation_mode == "QUATERNION":
                bone.keyframe_insert(data_path="rotation_quaternion", frame=i + 1)
    for i in range(36):
        scene.frame_set(i + 1)
        if i == 0:
            inspect.render(
                out,
                {"bounds": bounds},
                view={"azimuth": 20, "elevation": 2},
                turntable=False,
            )
            (out / "view.png").replace(out / "frame-000001.png")
        else:
            scene.render.filepath = str(out / f"frame-{i + 1:06}.png")
            bpy.ops.render.render(write_still=True)
    return {"fps": 12, "frames": 36, "rig": rig.name}
