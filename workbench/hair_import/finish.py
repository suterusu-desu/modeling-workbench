"""Reopen the private artist scene and preserve it as a self-contained Curve Sculpt document."""

import json
from pathlib import Path


def sculpt_copy(path):
    import bpy

    from .interchange import curve_points
    from .studio import select_only

    scene = bpy.context.scene
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    strands = [
        o for o in scene.objects if o.type == "CURVES" and o.name.endswith("_strands")
    ]
    select_only(strands)
    count = 0
    for obj in strands:
        curves, _ = curve_points(obj.data)
        count += len(curves)
        uv = obj.data.attributes["surface_uv_coordinate"]
        if (
            obj.data.surface != head
            or uv.domain != "CURVE"
            or len(uv.data) != len(curves)
            or not head.data.uv_layers.get(obj.data.surface_uv_map)
        ):
            raise ValueError("Invalid Curve Sculpt scalp attachment")
    if not bpy.ops.object.mode_set.poll():
        raise ValueError("Cannot enter native Curve Sculpt mode")
    bpy.ops.object.mode_set(mode="SCULPT_CURVES")
    if bpy.context.object.mode != "SCULPT_CURVES":
        raise ValueError("Native Curve Sculpt mode did not activate")
    bpy.ops.file.pack_all()
    unembedded = [
        i.name
        for i in bpy.data.images
        if i.source == "FILE" and i.filepath and not i.packed_file
    ]
    if unembedded:
        raise ValueError(f"Unpacked artist-scene textures {unembedded}")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    active = bpy.context.view_layer.objects.active
    report = {
        "active": active.name,
        "saved_mode": active.mode,
        "sculpt_mode_exercised": True,
        "attached_curves": count,
        "surface": active.data.surface.name,
        "uv": active.data.surface_uv_map,
        "packed_images": sum(bool(i.packed_file) for i in bpy.data.images),
        "modifiers": [m.name for m in active.modifiers],
    }
    (Path(path).parent / "sculpt-reopen.json").write_text(json.dumps(report, indent=2))
