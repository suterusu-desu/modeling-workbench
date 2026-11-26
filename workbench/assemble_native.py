"""Native proportion fitting using named, segmented source objects."""

import bpy
import numpy as np
from mathutils import Matrix, Vector
from pathlib import Path
from . import face_fit, inspect
from .blender import load_asset


def assemble(spec, out):
    fit = spec["fit"]
    body = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    source_names = {o.name: o for o in body}
    remove = fit["body_head_parts"]
    if not remove or set(remove) - source_names.keys():
        raise ValueError("Supply exact body head and hair object names")
    old = [source_names[n] for n in remove]
    xyz = np.vstack([face_fit.points(o) for o in old])
    low, high = np.array(inspect.bounds())
    h = high[2] - low[2]
    anchor = np.median(xyz[xyz[:, 2] <= np.quantile(xyz[:, 2], 0.08)], axis=0)
    z = float(fit.get("collar_z", anchor[2]))
    anchor[2] = z
    original = set(bpy.context.scene.objects)
    for o in body:
        o.name = "Body / " + o.name
    load_asset(Path(spec["head"]))
    imported = set(bpy.context.scene.objects) - original
    names = {o.name: o for o in imported if o.type == "MESH"}
    head = names[fit["bare_head"]]
    hair = [names[n] for n in fit["hair"]]
    if not hair or head in hair:
        raise ValueError("Select a separate bare head and at least one hair mesh")
    neck = [names[n] for n in fit.get("neck", [])]
    retained = {head, *hair, *neck}
    for o in list(imported):
        if o.type == "MESH" and o not in retained:
            bpy.data.objects.remove(o, do_unlink=True)
    p = np.vstack([face_fit.points(o) for o in [head, *neck]])
    dest_crown = xyz[:, 2].max()
    head_z = float(fit.get("bust_join_z", np.quantile(p[:, 2], 0.025)))
    lower = p[p[:, 2] <= np.quantile(p[:, 2], 0.07)]
    origin = np.array([*np.median(lower, axis=0)[:2], head_z])
    crown = max(max(face_fit.points(o)[:, 2]) for o in retained)
    ratio = (dest_crown - z) / (crown - head_z) * float(fit.get("head_scale", 1))
    offset = np.asarray(fit.get("neck_offset", [0, 0, 0]), float)
    if (
        not np.isfinite(ratio)
        or ratio <= 0
        or offset.shape != (3,)
        or not np.isfinite(offset).all()
    ):
        raise ValueError("Invalid bust registration")
    if fit.get("body_face"):
        # Align two independently generated heads by ear span and anterior nose tip.
        # The bottom of a segmented face can be an arbitrary cut above the neck.
        native_face = face_fit.points(source_names[fit["body_face"]])
        new_face = face_fit.points(head)

        def registration(face):
            width = np.ptp(np.quantile(face[:, 0], [0.005, 0.995]))
            mid = np.median(face[:, 0])
            center = face[np.abs(face[:, 0] - mid) < 0.12 * width]
            nose = center[center[:, 1] <= np.quantile(center[:, 1], 0.015)]
            return width, np.median(nose, axis=0)

        original_width, old_nose = registration(native_face)
        new_width, new_nose = registration(new_face)
        ratio = original_width / new_width * float(fit.get("head_scale", 1))
        origin = new_nose
        anchor = old_nose
    xf = Matrix.Translation(Vector(anchor + offset - ratio * origin)) @ Matrix.Scale(
        ratio, 4
    )
    for o in retained:
        mat = xf @ o.matrix_world
        o.parent = None
        o.matrix_world = mat
    head.name = "Bare head"
    for i, obj in enumerate(neck, 1):
        obj.name = f"Bust neck {i}"
    for i, o in enumerate(sorted(hair, key=lambda o: o.name)):
        o.name = f"Hair {i + 1}"
    for o in old:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()
    bare_bounds = inspect.bounds()
    bpy.ops.export_scene.gltf(filepath=str(out / "bare.glb"), export_animations=False)
    if spec.get("garment"):
        start = set(bpy.context.scene.objects)
        load_asset(Path(spec["garment"]))
        garment = [
            o for o in set(bpy.context.scene.objects) - start if o.type == "MESH"
        ]
        if not garment:
            raise ValueError("No mesh parts in garment slot")
        g = np.vstack([face_fit.points(o) for o in garment])
        new_range = fit.get("garment_height_range", [0.35, 0.855])
        upper, outer = low[2] + new_range[1] * h, low[2] + new_range[0] * h
        s = (upper - outer) / np.ptp(g[:, 2])
        mid = (g.min(0) + g.max(0)) * 0.5
        delta = np.array([anchor[0], anchor[1], (upper + outer) / 2]) - mid * s
        for o in garment:
            m = Matrix.Translation(Vector(delta)) @ Matrix.Scale(s, 4) @ o.matrix_world
            o.parent = None
            o.matrix_world = m
            o.name = "Outerwear / " + o.name
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(
        filepath=str(out / "assembly.glb"), export_animations=False
    )
    inspect.render(
        out,
        {"bounds": bare_bounds},
        view={
            "target": [float(anchor[0]), float(anchor[1]), z],
            "width": 0.25 * h,
            "azimuth": 20,
            "elevation": 3,
        },
    )
    return {
        "scale": float(ratio),
        "collar_z": z,
        "translation": list(xf.translation),
        "head": head.name,
        "hair": [o.name for o in hair],
        "neck_offset": offset.tolist(),
    }
