# SPDX-License-Identifier: MIT
"""One pigment distribution for the editable native groom and both curve exchanges."""

import math
from dataclasses import asdict, dataclass

LAYERS = ("BaseNape", "MidParietal", "CrownCanopy", "OuterWisps")
MODELS = ("CHIANG", "HUANG")


@dataclass(frozen=True)
class Pigment:
    melanin: float = 0.94
    redness: float = 0.11
    random_color: float = 0.04
    roughness: float = 0.105
    radial: float = 0.145
    coat: float = 0.85
    ior: float = 1.55
    offset_degrees: float = 2.5

    def absorption(self):
        qty = -math.log1p(-self.melanin)
        return [
            qty * ((1 - self.redness) * eu + self.redness * ph)
            for eu, ph in zip((0.506, 0.841, 1.653), (0.343, 0.733, 1.924), strict=True)
        ]

    def exchange(self):
        # Invert the normalized pigment model for readers that select Color absorption.
        # NV's Color mode clamps each input to 1e-4; the normalized mode avoids that loss.
        n = self.radial
        scale = (
            5.969
            - 0.215 * n
            + 2.532 * n**2
            - 10.73 * n**3
            + 5.574 * n**4
            + 0.245 * n**5
        )
        color = [math.exp(-scale * math.sqrt(v)) for v in self.absorption()]
        return {
            "baseColor": color,
            "melanin": self.melanin,
            "melaninRedness": self.redness,
            "longitudinalRoughness": self.roughness,
            "azimuthalRoughness": self.radial,
            "diffuseReflectionWeight": 0.0,
            "diffuseReflectionTint": [0.0, 0.0, 0.0],
            "ior": self.ior,
            "cuticleAngle": self.offset_degrees,
        }

    def mapping(self, chosen):
        if chosen not in MODELS:
            raise ValueError("Select a native CHIANG or HUANG closure")
        return {
            "cyclesModel": chosen,
            "cyclesParametrization": "MELANIN",
            "pigment": asdict(self),
            "absorptionAtMeanMelanin": self.absorption(),
            "rtxcrAbsorptionModel": 2,
            "rtxcrAbsorptionModeName": "RTXCR_HairAbsorptionModel_Normalized",
            "crossSection": "Circular physical LSS, Huang aspect ratio 1.0",
            "roughnessMapping": "Native longitudinal and azimuthal roughness are exported directly. Chiang's R-only coat cannot be expressed by scaling all NV lobes.",
            "rendererOnly": "Blender uses per-strand ±4% color randomization. Donut imports a single mean melanin; runtime variation and normalized absorption are separate application settings.",
            "modelDifference": "Huang has full reflection, transmission and secondary reflection. Separate coat and radial roughness are enabled only by Chiang. RTXCR provides Chiang and its own far-field model.",
            "blenderSource": "https://github.com/blender/blender/blob/blender-v5.2-release/intern/cycles/kernel/osl/shaders/node_principled_hair_bsdf.osl",
            "rtxcrSource": "https://github.com/NVIDIA-RTX/RTXCR-Material-Library/blob/main/shaders/include/rtxcr/HairMaterial.hlsli",
            "gltfReader": "https://github.com/NVIDIA-RTX/Donut/blob/main/src/engine/GltfImporter.cpp",
        }

    def apply(self, material, model):
        if model not in MODELS:
            raise ValueError("Unsupported hair closure")
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        node = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
        node.model = model
        node.parametrization = "MELANIN"
        values = {
            "Melanin": self.melanin,
            "Melanin Redness": self.redness,
            "Random Color": self.random_color,
            "Roughness": self.roughness,
            "Radial Roughness": self.radial,
            "Coat": self.coat,
            "IOR": self.ior,
            "Offset": math.radians(self.offset_degrees),
            "Random Roughness": 0.0,
            "Aspect Ratio": 1.0,
            "Reflection": 1.0,
            "Transmission": 1.0,
            "Secondary Reflection": 1.0,
        }
        for socket in node.inputs:
            if socket.name in values and socket.enabled:
                socket.default_value = values[socket.name]
        node.inputs["Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(node.outputs[0], output.inputs["Surface"])


def shader_state(material):
    tree = material.node_tree
    if len(tree.nodes) != 2 or len(tree.links) != 1:
        raise ValueError(
            "Expected one native hair closure directly connected to the surface"
        )
    node = tree.links[0].from_node
    if node.type != "BSDF_HAIR_PRINCIPLED" or node.parametrization != "MELANIN":
        raise ValueError("Non-pigment scalp shader")
    return {
        "model": node.model,
        "parametrization": node.parametrization,
        "parameters": {
            s.name: float(s.default_value)
            for s in node.inputs
            if s.enabled
            and s.name
            in (
                "Melanin",
                "Melanin Redness",
                "Random Color",
                "Roughness",
                "Radial Roughness",
                "Coat",
                "IOR",
                "Offset",
                "Random Roughness",
                "Aspect Ratio",
                "Reflection",
                "Transmission",
                "Secondary Reflection",
            )
        },
    }
