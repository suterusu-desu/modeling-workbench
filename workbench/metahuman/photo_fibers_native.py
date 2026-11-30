"""Blender-native LSS display of verified, triangle-bound facial curves."""

from pathlib import Path

import numpy as np

from ..strand_binding import transport
from ..strand_studio import hair_material


class FaceFibers:
    def __init__(self, root, triangles):
        import bpy

        root = Path(root)
        with np.load(root / "facial-hair/attachment.npz") as f:
            self.data = dict(f)
        self.rest = np.load(root / "lookdev/surface.npz")["xyz"]
        self.tri = triangles
        materials = [hair_material(), hair_material(True)]
        self.objects = {}
        for key in self.data:
            if not key.endswith("_host"):
                continue
            name = key[:-5]
            line = self.data[name]
            curve = bpy.data.hair_curves.new(name)
            curve.add_curves([line.shape[1]] * len(line))
            curve.set_types(type="POLY")
            curve.position_data.foreach_set("vector", line.ravel())
            radius = curve.attributes.new("radius", "FLOAT", "POINT")
            radius.data.foreach_set("value", self.data[name + "_radius"].ravel())
            curve.materials.append(materials[int(name == "Peachfuzz")])
            obj = bpy.data.objects.new(name, curve)
            bpy.context.scene.collection.objects.link(obj)
            self.objects[name] = obj
        for obj in bpy.context.scene.objects:
            if obj.get("riglogic_role") == "eyelashes":
                obj.hide_render = True

    def pose(self, posed):
        for k, obj in self.objects.items():
            line = transport(
                self.data[k],
                self.data[k + "_host"],
                self.data[k + "_bind"],
                self.rest,
                posed,
                self.tri,
            )
            obj.data.position_data.foreach_set("vector", line.ravel())
            obj.data.update_tag()
