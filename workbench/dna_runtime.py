"""Evaluate Epic's native DNA and RigLogic bindings inside Blender's Python process."""

import os
import sys
from pathlib import Path

import numpy as np


def envelope(t, close=0.080, hold=0.035, opening=0.165):
    """Minimum-jerk travel with zero velocity and acceleration at both landings."""
    phase = np.clip(t / close if t < close else 1 - (t - close - hold) / opening, 0, 1)
    return float(phase**3 * (10 + phase * (-15 + 6 * phase)))


def controls(frame, fps=200):
    """Raw MetaHuman expression controls; lateral targets are conjugate across both eyes."""
    t = frame / fps - 0.12

    def step(start, duration):
        u = np.clip((t - start) / duration, 0, 1)
        return float(u * u * (3 - 2 * u))

    horizontal = 0.055 * step(-0.095, 0.025) - 0.093 * step(0.190, 0.030)
    vertical = -0.036 * step(-0.090, 0.025) + 0.066 * step(0.195, 0.030)
    values = {}
    for side, shift in (("L", 0), ("R", 1 / fps)):
        time = t - shift
        for key, value in (
            ("eyeBlink", envelope(time)),
            ("eyeLookLeft", max(horizontal, 0)),
            ("eyeLookRight", max(-horizontal, 0)),
            ("eyeLookUp", max(vertical, 0)),
            ("eyeLookDown", max(-vertical, 0)),
            ("browDown", 0.030 * envelope(time - 0.015, opening=0.190)),
            ("eyeCheekRaise", 0.050 * envelope(time - 0.020, opening=0.185)),
            ("eyeSquintInner", 0.042 * envelope(time - 0.010, opening=0.180)),
        ):
            values["CTRL_expressions." + key + side] = value
    return values


class Runtime:
    def __init__(self, bindings, path):
        bindings = str(Path(bindings).resolve())
        sys.path.insert(0, bindings)
        self.dll = os.add_dll_directory(bindings) if os.name == "nt" else None
        import dna
        import riglogic

        self.stream = dna.FileStream(
            str(path), dna.FileStream.AccessMode_Read, dna.FileStream.OpenMode_Binary
        )
        self.reader = d = dna.BinaryStreamReader(self.stream, dna.DataLayer_All)
        d.read()
        if not dna.Status.isOk():
            raise ValueError(dna.Status.get().message)
        config = riglogic.Configuration()
        config.rotationType = riglogic.RotationType_Quaternions
        self.logic = riglogic.RigLogic(d, config)
        self.instance = riglogic.RigInstance(self.logic)
        self.instance.setLOD(0)
        self.version = riglogic.VersionInfo.getVersionString()
        self.names = [d.getRawControlName(i) for i in range(d.getRawControlCount())]
        self.index = {name: i for i, name in enumerate(self.names)}
        self.parents = np.array(
            [d.getJointParentIndex(i) for i in range(d.getJointCount())]
        )
        self.neutral = np.asarray(self.logic.getNeutralJointValues()).reshape(-1, 10)
        axes = d.getCoordinateSystem()
        vectors = {
            dna.Direction_left: (0, 1, 0),
            dna.Direction_up: (0, 0, 1),
            dna.Direction_front: (1, 0, 0),
            dna.Direction_right: (0, -1, 0),
            dna.Direction_down: (0, 0, -1),
            dna.Direction_back: (-1, 0, 0),
        }
        self.to_blender = np.array(
            [vectors[x] for x in (axes.x, axes.y, axes.z)], float
        )
        self.to_blender *= {dna.TranslationUnit_cm: 0.01, dna.TranslationUnit_m: 1}[
            d.getTranslationUnit()
        ]
        self.expected = (
            d.getJointCount() * 10,
            d.getPSDCount(),
            d.getBlendShapeChannelCount(),
            d.getAnimatedMapCount(),
        )

    def evaluate(self, inputs):
        raw = np.zeros(len(self.names))
        for k, v in inputs.items():
            raw[self.index[k]] = v
        for index, value in enumerate(raw):
            self.instance.setRawControl(index, float(value))
        self.logic.calculate(self.instance)
        outputs = tuple(
            np.asarray(a, dtype=float)
            for a in (
                self.instance.getJointOutputs(),
                self.instance.getPSDControlValues(),
                self.instance.getBlendShapeOutputs(),
                self.instance.getAnimatedMapOutputs(),
            )
        )
        if tuple(a.size for a in outputs) != self.expected or not all(
            np.isfinite(a).all() for a in outputs
        ):
            raise ValueError("Native output counts or values invalid for this DNA")
        return outputs

    def global_joints(self, output):
        from mathutils import Matrix, Quaternion, Vector

        result = np.empty((len(self.parents), 4, 4))
        for i, (rest, delta) in enumerate(
            zip(self.neutral, output.reshape(-1, 10), strict=True)
        ):
            orientation = Quaternion(rest[[6, 3, 4, 5]]) @ Quaternion(
                delta[[6, 3, 4, 5]]
            )
            local = np.asarray(
                Matrix.LocRotScale(
                    Vector(rest[:3] + delta[:3]),
                    orientation,
                    Vector(rest[7:] + delta[7:]),
                )
            )
            parent = self.parents[i]
            if parent > i:
                raise ValueError("Expected parent-before-child DNA joint order")
            result[i] = local if parent == i else result[parent] @ local
        return result


class Surface:
    """Apply DNA corrective deltas in bind space before weighted joint deformation."""

    def __init__(self, d, mesh):
        self.name = d.getMeshName(mesh)

        def axes(prefix, *args):
            return np.column_stack(
                [getattr(d, prefix + axis + "s")(*args) for axis in "XYZ"]
            )

        self.rest = axes("getVertexPosition", mesh)
        layout = np.asarray(d.getVertexLayoutPositionIndices(mesh))
        tex_layout = np.asarray(d.getVertexLayoutTextureCoordinateIndices(mesh))
        loops = [
            d.getFaceVertexLayoutIndices(mesh, i) for i in range(d.getFaceCount(mesh))
        ]
        self.faces = [layout[f].tolist() for f in loops]
        uv = np.array(
            [
                d.getVertexTextureCoordinate(mesh, i)
                for i in range(d.getVertexTextureCoordinateCount(mesh))
            ]
        )
        self.uv = uv[tex_layout[np.concatenate(loops)]]
        ids, weights, verts = [], [], []
        for i in range(len(self.rest)):
            w = d.getSkinWeightsValues(mesh, i)
            ids.extend(d.getSkinWeightsJointIndices(mesh, i))
            weights.extend(w)
            verts.extend([i] * len(w))
        self.vertices = np.asarray(verts, dtype=int)
        self.joints = np.asarray(ids, dtype=int)
        self.weights = np.asarray(weights)
        self.total = np.bincount(
            self.vertices, weights=self.weights, minlength=len(self.rest)
        )
        if np.any((self.total > 0) & (abs(self.total - 1) > 0.001)):
            raise ValueError("Non-normalized DNA skin weights")
        self.correctives = [
            (
                d.getBlendShapeChannelIndex(mesh, i),
                d.getBlendShapeTargetVertexIndices(mesh, i),
                axes("getBlendShapeTargetDelta", mesh, i),
            )
            for i in range(d.getBlendShapeTargetCount(mesh))
        ]

    def deform(self, transforms, coefficients):
        source = self.rest.copy()
        for index, indices, delta in self.correctives:
            if coefficients[index]:
                source[indices] += coefficients[index] * delta
        result = np.zeros_like(source)
        poses = transforms[self.joints]
        samples = (
            np.einsum("nij,nj->ni", poses[:, :3, :3], source[self.vertices])
            + poses[:, :3, 3]
        )
        np.add.at(result, self.vertices, self.weights[:, None] * samples)
        result[self.total == 0] = source[self.total == 0]
        return result
