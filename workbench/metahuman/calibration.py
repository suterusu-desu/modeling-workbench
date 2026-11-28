"""Evaluate a calibrated DNA pose and maintain anterior lid clearance against its live globes."""

import json
from pathlib import Path

import numpy as np

from ..layer_review import contact_pairs, tessellate
from .runtime import Runtime, Surface, controls


class NativePerformer:
    """Evaluate only serialized DNA and the supplied primary skeleton animation."""

    def __init__(self, bindings, dna, root):
        self.root = Path(root)
        self.rt = rt = Runtime(bindings, dna)
        reg = json.loads((self.root / "lookdev/registration.json").read_text())
        self.basis = rt.to_blender @ np.array(reg["rotation"])
        self.origin = np.array(reg["translation"])
        self.parts = {
            rt.reader.getMeshName(i).split("_")[0]: Surface(rt.reader, i)
            for i in rt.reader.getMeshIndicesForLOD(0)
        }
        self.tri = {
            k: tessellate(s.rest, np.asarray(s.faces, dtype=object))[0]
            for k, s in self.parts.items()
            if k in ("head", "eyeLeft", "eyeRight")
        }
        self.inverse = np.linalg.inv(rt.global_joints(rt.evaluate({})[0]))
        self.rest = {
            k: s.rest @ self.basis + self.origin for k, s in self.parts.items()
        }
        self.neck = {
            rt.reader.getJointName(i): i
            for i in range(rt.reader.getJointCount())
            if rt.reader.getJointName(i) in ("neck_01", "neck_02", "head")
        }

    def evaluate(self, inputs, quats=None):
        out = self.rt.evaluate(inputs)
        joint = out[0].copy().reshape(-1, 10)
        for name, q in (quats or {}).items():
            idx = self.neck[name]
            if np.linalg.norm(joint[idx, 3:6]) < 1e-6:
                joint[idx, 3:7] = [q.x, q.y, q.z, q.w]
        skel = self.rt.global_joints(joint) @ self.inverse
        geom = {
            k: (s.deform(skel, out[2]) @ self.basis + self.origin).astype("f4")
            for k, s in self.parts.items()
        }
        return geom, out, inputs

    def aperture(self, geom):
        from mathutils.bvhtree import BVHTree

        head = geom["head"]
        skin = BVHTree.FromPolygons(
            head.tolist(), self.tri["head"].tolist(), all_triangles=True
        )
        result = {}
        for side in ("Left", "Right"):
            k = "eye" + side
            eye = geom[k]
            s = self.parts[k]
            ids = np.concatenate(s.faces)
            rad = np.linalg.norm(s.uv - 0.5, axis=1)
            ring = eye[np.unique(ids[abs(rad - 0.15) < 0.016])]
            y = np.median(ring[:, 1])
            top = ring[:, 2].max()
            bottom = ring[:, 2].min()
            globe = BVHTree.FromPolygons(
                eye.tolist(), self.tri[k].tolist(), all_triangles=True
            )
            for z in np.linspace(top + 0.004, bottom, 300):
                a = skin.ray_cast((1, y, z), (-1, 0, 0))[3]
                b = globe.ray_cast((1, y, z), (-1, 0, 0))[3]
                if b is not None and (a is None or b < a):
                    result[side[0]] = float((top - z) / (top - bottom))
                    break
        return result


class Performer(NativePerformer):
    """Authoring evaluator for comparison with an existing calibrated showcase."""

    def __init__(self, bindings, dna, root):
        super().__init__(bindings, dna, root)
        self.cal = json.loads((self.root / "calibration.json").read_text())
        # Restore the static socket registration lost between Identity and Character
        # using identical UV vertex correspondences on the solved Identity template.
        receiver = np.load(self.root / "lookdev/receiver.npy")
        neutral = self.rest["head"]
        self.offsets = {k: np.zeros_like(v) for k, v in self.rest.items()}
        self.socket = {}
        for role in ("eyeLeft", "eyeRight"):
            center = self.rest[role].mean(0)
            radius = np.ptp(self.rest[role][:, 1]) / 2
            support = (np.linalg.norm(neutral - center, axis=1) < 1.65 * radius) & (
                neutral[:, 0] > center[0] + 0.30 * radius
            )
            shift = np.median((receiver - neutral)[support], axis=0)
            self.socket[role] = (shift * 1000).tolist()
            for k, pts in self.rest.items():
                dist = np.linalg.norm(pts - center, axis=1) / radius
                w = np.clip((3.0 - dist) / 1.4, 0, 1)
                self.offsets[k] += (w * w * (3 - 2 * w))[:, None] * shift
            self.offsets[role][:, 1] += (
                self.cal.get("globe_lateral_shift_mm", {}).get(role, 0.0) / 1000
            )

    def evaluate(self, inputs, quats=None, clear=True):
        raw = {
            k: v * self.cal.get("gaze_gains", {}).get(k, 1.0) for k, v in inputs.items()
        }
        for k, v in self.cal["controls"].items():
            raw[k] = min(1, raw.get(k, 0) + v)
        for side, w in self.cal.get("rest_blink", {}).items():
            k = "CTRL_expressions.eyeBlink" + side
            u = raw.get(k, 0)
            u = u + 4 * self.cal.get("half_phase_advance", 0) * u * (1 - u)
            raw[k] = max(w, 0) + (1 - max(w, 0)) * u * self.cal.get("blink_stop", 1.0)
            if w < 0:
                raw["CTRL_expressions.eyeWiden" + side] = -w * (1 - u)
        out = self.rt.evaluate(raw)
        joint = out[0].copy()
        if quats:
            for name, q in quats.items():
                if self.cal["direct_quaternion_response"][name] < 1e-6:
                    # These rotations are external skeletal inputs. RigLogic consumes a
                    # second copy for neck correctives but returns no head-joint rotation.
                    joint.reshape(-1, 10)[self.neck[name], 3:7] = [q.x, q.y, q.z, q.w]
        skel = self.rt.global_joints(joint) @ self.inverse
        geom = {
            k: (s.deform(skel, out[2]) @ self.basis + self.origin).astype("f4")
            for k, s in self.parts.items()
        }
        head_rot = (
            np.linalg.inv(self.basis) @ skel[self.neck["head"], :3, :3].T @ self.basis
        )
        for k in geom:
            geom[k] += self.offsets[k] @ head_rot
        if "portrait_registration" in self.cal:
            self.register_portrait(geom)
        if clear:
            self.clearance(geom)
        return geom, out, raw

    def register_portrait(self, geom):
        """Register photographed socket depth and aperture before native serialization.

        The globe moves rigidly with its socket. Compress the lid envelope about
        the measured upper margin, fading the adjustment into stationary bone.
        """
        for role, fit in self.cal["portrait_registration"].items():
            eye = geom[role]
            center = eye.mean(0).copy()
            radius = np.ptp(eye[:, 1]) / 2
            for key in ("head", role, "eyeshell", "eyeEdge", "eyelashes", "cartilage"):
                points = geom[key]
                distance = np.linalg.norm(points - center, axis=1) / radius
                w = np.clip((2.75 - distance) / 1.1, 0, 1)
                w = w * w * (3 - 2 * w)
                shift = np.broadcast_to(fit["translation_m"], points.shape).copy()
                if key != role and key != "eyeshell":
                    pivot = fit["upper_margin_z_m"]
                    shift[:, 2] += (points[:, 2] - pivot) * (fit["aperture_scale"] - 1)
                points += w[:, None] * shift

    def clearance(self, geom):
        from mathutils.bvhtree import BVHTree

        for name in ("eyeLeft", "eyeRight"):
            globe = geom[name]
            center = (globe.min(0) + globe.max(0)) / 2
            rad = np.ptp(globe, axis=0) / 2
            tree = BVHTree.FromPolygons(
                globe.tolist(), self.tri[name].tolist(), all_triangles=True
            )
            for role in ("head", "eyeEdge", "eyelashes"):
                pts = geom[role]
                v = (pts - center) / rad
                if self.cal.get("radial_margin_mm"):
                    size = np.linalg.norm(v, axis=1)
                    angular = v[:, 0] / np.maximum(size, 1e-9)
                    active = np.flatnonzero(
                        (angular > -0.16) & (size < 1.23) & (size > 0.24)
                    )
                    margin = self.cal["radial_margin_mm"] * 0.001
                    for i in active:
                        direction = pts[i] - center
                        distance = np.linalg.norm(direction)
                        direction /= distance
                        hit = tree.ray_cast(center + direction * 0.035, -direction)[0]
                        if hit is None:
                            continue
                        radius = np.linalg.norm(np.asarray(hit) - center)
                        depth = radius + margin - distance
                        weight = np.clip((angular[i] + 0.16) / 0.28, 0, 1)
                        # Soft maximum preserves radial ordering within the eyelid lining.
                        lift = min(
                            self.cal.get("max_lid_lift_mm", 1.0) * 0.001,
                            0.00035 * np.logaddexp(0.0, depth / 0.00035),
                        )
                        pts[i] += direction * (
                            lift * weight * weight * (3 - 2 * weight)
                        )
                    continue
                active = np.flatnonzero(
                    (v[:, 0] > 0.40) & (np.sum(v[:, 1:] ** 2, axis=1) < 0.97)
                )
                for i in active:
                    x, y, z = pts[i]
                    hit = tree.ray_cast((center[0] + 2 * rad[0], y, z), (-1, 0, 0))[0]
                    if hit is None:
                        continue
                    depth = hit.x - x
                    # Leave posterior socket tissue alone. Compress only the shallow
                    # inner lid shell; the smooth ramp keeps adjacent tissue continuous.
                    if -0.00025 < depth < 0.004:
                        v = float(np.clip((0.004 - depth) / 0.0015, 0, 1))
                        lift = (depth + 0.00025) * (0.90 * v * v * (3 - 2 * v))
                        pts[i, 0] += lift


def rest_aperture(bindings, dna, root, target=0.225):
    p = Performer(bindings, dna, root)
    p.cal.pop("rest_blink", None)
    samples = []
    values = (-0.20, -0.10, 0, 0.12, 0.25, 0.38)
    for blink in values:
        control = "eyeWiden" if blink < 0 else "eyeBlink"
        geom, _, _ = p.evaluate(
            {"CTRL_expressions." + control + s: abs(blink) for s in "LR"}
        )
        samples.append(p.aperture(geom))
    p.cal["rest_blink"] = {
        s: float(np.interp(target, [row[s] for row in samples], values)) for s in "LR"
    }
    p.cal["iris_coverage_before"] = samples[2]
    p.cal["iris_coverage_after"] = p.aperture(p.evaluate({})[0])
    (Path(root) / "calibration.json").write_text(json.dumps(p.cal, indent=2))


def balance(root):
    root = Path(root)
    path = root / "calibration.json"
    cal = json.loads(path.read_text())
    audit = json.loads((root / "optical-verification.json").read_text())["after"]
    neutral = np.load(root / "poses/neutral.npz")
    gains = {}
    offsets = {}
    for direction in ("Left", "Right"):
        angles = {
            eye: abs(
                measure["yaw_pitch_deg"][0] - audit["neutral"][eye]["yaw_pitch_deg"][0]
            )
            for eye, measure in audit["gaze-" + direction.lower()].items()
        }
        goal = np.mean(list(angles.values()))
        for eye, response in angles.items():
            gains["CTRL_expressions.eyeLook" + direction + eye[3]] = float(
                goal / response
            )
    for eye, measurement in audit["neutral"].items():
        radius = float(np.ptp(neutral[eye][:, 1]) / 2)
        fraction = measurement["pupil_fraction_across_visible_globe"]
        # Correct apparent decentration on the actual aperture, with the owner's
        # 3-degree lateral limbus offset as the allowed translation at the cornea.
        offsets[eye] = float(
            1000
            * np.clip(
                (0.5 - fraction) * 2 * radius,
                -radius * np.tan(np.deg2rad(3)),
                radius * np.tan(np.deg2rad(3)),
            )
        )
    cal.update(gaze_gains=gains, globe_lateral_shift_mm=offsets)
    path.write_text(json.dumps(cal, indent=2))


def select(bindings, dna, root):
    from mathutils.bvhtree import BVHTree

    p = Performer(bindings, dna, root)
    raw = controls(44)

    def tree(xyz, key):
        return BVHTree.FromPolygons(
            xyz.tolist(), p.tri[key].tolist(), all_triangles=True
        )

    records = []
    for scale in (0.86, 0.90, 0.94, 0.97, 1.0):
        p.cal["blink_stop"] = scale
        geo, _, _ = p.evaluate(raw)
        head = geo["head"]
        skin = tree(head, "head")
        tris = p.tri["head"]
        centers = head[tris].mean(1)
        pairs = contact_pairs(head, tris)
        envelope = np.zeros(len(tris), bool)
        exposed = total = 0
        contacts = []
        for k in ("eyeLeft", "eyeRight"):
            eye = geo[k]
            c = eye.mean(0)
            radius = np.linalg.norm(eye - c, axis=1).max()
            envelope |= (np.linalg.norm(centers - c, axis=1) < 1.6 * radius) & (
                centers[:, 0] > c[0]
            )
            g = tree(eye, k)
            hits = np.array(skin.overlap(g), int).reshape(-1, 2)
            anterior = (
                eye[p.tri[k]].mean(1)[:, 0]
                > eye[:, 0].min() + np.ptp(eye[:, 0]) * 2 / 3
            )
            contacts.append(int(anterior[hits[:, 1]].sum()))
            for y in np.linspace(c[1] - 0.83 * radius, c[1] + 0.83 * radius, 89):
                for z in np.linspace(c[2] - 0.60 * radius, c[2] + 0.45 * radius, 119):
                    a = skin.ray_cast((1, y, z), (-1, 0, 0))[3]
                    b = g.ray_cast((1, y, z), (-1, 0, 0))[3]
                    total += b is not None
                    exposed += b is not None and (a is None or b < a)
        records.append(
            dict(
                stop=scale,
                interior=int(envelope[pairs].all(1).sum()),
                anterior=contacts,
                exposed=exposed,
                rays=total,
            )
        )
    minimum = min(x["exposed"] for x in records)
    best = min(
        (x for x in records if x["exposed"] == minimum),
        key=lambda x: x["interior"] + sum(x["anterior"]),
    )
    p.cal["blink_stop"] = best["stop"]
    p.cal["socket_translation_mm"] = p.socket
    p.cal["closed_candidates"] = records
    p.cal["iris_coverage_after"] = p.aperture(p.evaluate({})[0])
    (Path(root) / "calibration.json").write_text(json.dumps(p.cal, indent=2))
