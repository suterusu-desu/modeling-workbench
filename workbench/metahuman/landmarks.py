"""Transfer measured neutral margin discrepancies into the Character sculpt handles."""

import argparse
import json
from pathlib import Path

import numpy as np


def plan(pilot, fit, output):
    pilot, output = Path(pilot), Path(output)
    frame = np.array(json.loads((pilot / "input/export.json").read_text())["frame"])
    reg = json.loads((pilot / "lookdev/registration.json").read_text())
    rot = np.array(reg["rotation"])
    src = json.loads(Path(fit).read_text())["landmarks"]
    source = (
        np.array([src[str(i)] for i in range(36, 48)]) @ frame[:3, :3].T + frame[:3, 3]
    )
    marks = np.array(json.loads((output / "inspect-ue.json").read_text())["landmarks"])
    world = 0.01 * marks[:, [1, 0, 2]] @ rot + reg["translation"]
    trace = (
        np.load(pilot / "poses/upper-margin.npz")["24"] @ frame[:3, :3].T + frame[:3, 3]
    )
    order = trace[:, 1].argsort()
    trace = trace[order]
    pose = np.load(pilot / "poses/neutral.npz")
    edits = []
    for side, upper, corners, crease in (
        ("Left", 20, (19, 18), (36, 35)),
        ("Right", 44, (33, 22), (52, 51)),
    ):
        side_marks = source[6:10] if side == "Left" else source[:4]
        side_marks = side_marks[side_marks[:, 1].argsort()]
        center = pose["eye" + side].mean(0)
        order_y = world[upper, 1]
        # The stored trace is the anatomical left eye; evaluate the opposite margin
        # at its corresponding offset relative to the neutral globe center.
        y = pose["eyeLeft"].mean(0)[1] + (order_y - center[1]) * (
            1 if side == "Left" else -1
        )
        native_z = np.interp(y, trace[:, 1], trace[:, 2])
        target_z = np.interp(order_y, side_marks[:, 1], side_marks[:, 2])
        dz = target_z - native_z

        def add(i, dz):
            delta = np.array([0.0, 0.0, dz]) @ rot.T * 100
            edits.append(
                dict(index=i, delta=delta[[1, 0, 2]].tolist(), capture_dz_mm=1000 * dz)
            )

        add(upper, dz)
        for i in crease:
            add(i, dz * 0.55)
        for i in corners:
            target = side_marks[np.argmin(abs(side_marks[:, 1] - world[i, 1]))]
            add(i, float(target[2] - world[i, 2]))
    (output / "lid-sculpt.json").write_text(json.dumps(edits, indent=2))
    return edits


def portrait_edits(pilot, output, captures):
    """Translate annotated cage/render margin pairs in a shared orthographic camera."""
    output = Path(output)
    registration = json.loads((Path(pilot) / "lookdev/registration.json").read_text())
    basis = np.asarray(registration["rotation"])
    handles = json.loads((output / "inspect-ue.json").read_text())["landmarks"]
    edits = []
    for row in captures["handles"]:
        index = row["index"]
        if not 0 <= index < len(handles):
            raise ValueError("Unknown Character sculpt handle")
        dz = (
            (row["render_y"] - row["cage_y"]) * captures["width_m"] / captures["pixels"]
        )
        delta = np.array([0, 0, dz]) @ basis.T * 100
        edits.append(
            dict(index=index, delta=delta[[1, 0, 2]].tolist(), capture_dz_mm=dz * 1000)
        )
    (output / "lid-sculpt.json").write_text(json.dumps(edits, indent=2))
    return edits


def sample(source, output, resolution=512):
    from math import cos, radians, sin

    import bpy
    from mathutils import Vector

    from ..blender import load_asset

    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(Path(source))
    surfaces = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(surfaces) != 1:
        raise ValueError("Expected one combined static mesh")
    mesh = surfaces[0]
    mesh.data.transform(mesh.matrix_world)
    from mathutils import Matrix

    mesh.matrix_world = Matrix.Identity(4)
    bpy.context.view_layer.update()
    width = 0.285
    samples = (np.arange(resolution) + 0.5 - resolution / 2) * width / resolution
    results = {}
    for name, angle in (("front", 0), ("three-quarter", 45), ("left-profile", 90)):
        theta = radians(angle)
        to_camera = Vector((cos(theta), sin(theta), 0))
        right = Vector((-sin(theta), cos(theta), 0))
        up = Vector((0, 0, 1))
        center = Vector((0.012, 0, 0.12))
        light = (to_camera + right * 0.45 + up * 0.7).normalized()
        depth = np.full((resolution, resolution), np.nan, dtype=np.float32)
        clay = np.zeros_like(depth, dtype=np.uint8)
        for row, z in enumerate(-samples):
            base = center + to_camera + up * float(z)
            for col, x in enumerate(samples):
                hit, point, normal, _ = mesh.ray_cast(
                    base + right * float(x), -to_camera
                )
                if hit:
                    depth[row, col] = (point - center).dot(to_camera) * 1000
                    clay[row, col] = 54 + 190 * max(0, normal.dot(light))
        results[name + "_clay"] = clay
        results[name + "_depth"] = depth
    np.savez_compressed(output, **results)


def review(source, template, output, resolution=512):
    from PIL import Image

    from ..trials import run_native

    output.mkdir(parents=True, exist_ok=True)
    results = {
        "projection": "orthographic",
        "width_mm": 285,
        "resolution": resolution,
        "metric": "Absolute first-hit depth difference in millimeters on shared visible rays",
    }
    layers = []
    for label, path in (("source", source), ("template", template)):
        archive = output / (label + "-rays.npz")
        run_native(
            None,
            "from workbench.metahuman.landmarks import sample; "
            "sample(sys.argv[-3], sys.argv[-2], int(sys.argv[-1]))",
            [path, archive, resolution],
            timeout=220,
        )
        with np.load(archive) as data:
            layers.append(dict(data))
    for view in ("front", "three-quarter", "left-profile"):
        a, b = [layer[view + "_depth"] for layer in layers]
        common = np.isfinite(a) & np.isfinite(b)
        delta = np.abs(a - b)
        strength = np.clip(np.nan_to_num(delta) / 3, 0, 1)
        diff = np.uint8(np.stack((strength, strength**3, strength * 0), axis=-1) * 255)
        diff[np.isfinite(a) & ~np.isfinite(b)] = (20, 90, 220)
        diff[np.isfinite(b) & ~np.isfinite(a)] = (140, 45, 170)
        panels = [
            Image.fromarray(layer[view + "_clay"]).convert("RGB") for layer in layers
        ]
        panels.append(Image.fromarray(diff))
        triplet = Image.new("RGB", (3 * resolution, resolution))
        for i, panel in enumerate(panels):
            triplet.paste(panel, (i * resolution, 0))
        triplet.save(output / (view + "-geometry.png"))
        results[view] = {
            "shared_rays": int(common.sum()),
            "median_mm": float(np.median(delta[common])),
            "p95_mm": float(np.percentile(delta[common], 95)),
        }
    (output / "geometry.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "template", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    review(args.source, args.template, args.output)
