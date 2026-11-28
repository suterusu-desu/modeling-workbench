"""Import a measured scan without retaining auxiliary objects."""
from pathlib import Path


def registered_scan(guide):
    import bpy
    from mathutils import Matrix, Vector
    from .blender import load_asset
    before = set(bpy.context.scene.objects)
    load_asset(Path(guide["path"]))
    imported = set(bpy.context.scene.objects) - before
    original = next(o for o in imported if o.type == "MESH" and o.name == guide["mesh"])
    world = (
        Matrix.Translation(Vector(guide["translation"]))
        @ Matrix.Scale(float(guide["scale"]), 4)
        @ original.matrix_world
    )
    original.parent = None
    original.matrix_world = world
    for obj in imported - {original}:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()
    return original
