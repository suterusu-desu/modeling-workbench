"""Drive native LOD0 DNA geometry and record each evaluated channel beside a blink movie."""

import json
import shutil
from pathlib import Path

import numpy as np

from .dna_runtime import Runtime, Surface, controls


def _mesh(surface, rt, maps):
    import bpy

    mesh = bpy.data.meshes.new(surface.name)
    mesh.from_pydata((surface.rest @ rt.to_blender).tolist(), [], surface.faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    uv = mesh.uv_layers.new(name="DNA")
    uv.uv.foreach_set("vector", surface.uv.astype("f4").ravel())
    obj = bpy.data.objects.new(surface.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    role = surface.name.split("_")[0]
    # The optical occlusion shell and tearline require their DCC component shaders.
    # For the motion witness, expose the real iris and sclera behind those shells.
    obj.hide_render = role not in {"head", "eyeLeft", "eyeRight", "teeth", "eyelashes"}
    prefix = "eyes" if role in {"eyeLeft", "eyeRight"} else role
    color = maps / (prefix + "_color_map.tga")
    if not obj.hide_render and color.is_file():
        from .conform_export import material

        normal = maps / (prefix + "_normal_map.tga")
        mat = material(role, color, normal if normal.is_file() else None)
        mesh.materials.append(mat)
        tree = mat.node_tree
        shader = tree.nodes.get("Principled BSDF")
        if prefix == "eyelashes":
            node = shader.inputs["Base Color"].links[0].from_node
            tree.links.remove(shader.inputs["Base Color"].links[0])
            # Epic's lash atlas is a white coverage mask over transparent black.
            shader.inputs["Base Color"].default_value = (0.035, 0.015, 0.009, 1)
            shader.inputs["Roughness"].default_value = 0.60
            tree.links.new(node.outputs["Alpha"], shader.inputs["Alpha"])
        if prefix == "eyes":
            shader.inputs["Roughness"].default_value = 0.18
    return obj


def run(
    bindings,
    dna_path,
    texture_folder,
    output,
    *,
    frames=None,
    resolution=448,
    samples=10,
):
    import hashlib

    import bpy

    from .conform_review import studio, view

    output = Path(output)
    images = output / "frames"
    images.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rt = Runtime(bindings, dna_path)
    d = rt.reader
    indices = d.getMeshIndicesForLOD(0)
    surfaces = [Surface(d, i) for i in indices]
    meshes = [_mesh(s, rt, Path(texture_folder)) for s in surfaces]
    base = rt.evaluate({})
    bind = rt.global_joints(base[0])
    inverse = np.linalg.inv(bind)
    # Use both actual eye meshes to frame the same anatomical region for any head DNA.
    eyes = [
        s.rest.mean(0) @ rt.to_blender
        for s in surfaces
        if s.name.split("_")[0] in {"eyeLeft", "eyeRight"}
    ]
    if len(eyes) != 2:
        raise ValueError("Could not locate both DNA LOD0 globe meshes")
    width = float(np.linalg.norm(eyes[1] - eyes[0]) * 3.05)
    center = np.mean(eyes, axis=0)
    center[2] -= width * 0.07
    scene = studio(center, width, resolution, samples)
    scene.render.film_transparent = False
    view(scene, center, width, 0)
    board = bpy.data.objects.new("CTRL_expressions", None)
    scene.collection.objects.link(board)
    for name in rt.names:
        board[name] = 0.0
    neutral_error = max(
        float(
            np.max(
                np.linalg.norm(
                    (s.deform(bind @ inverse, base[2]) - s.rest) @ rt.to_blender, axis=1
                )
            )
        )
        * 1000
        for s in surfaces
    )
    if neutral_error > 0.01:
        raise ValueError(f"Bind-pose reconstruction differs by {neutral_error} mm")
    types = ("joints", "PSD", "blendshapes", "animated_maps")
    # Probe all authored outputs independently of the deliberately small set excited by a blink.
    maxima = [np.zeros_like(a) for a in base]
    for inputs in [{name: 1} for name in rt.names] + [dict.fromkeys(rt.names, 1.0)]:
        for peak, value, rest in zip(maxima, rt.evaluate(inputs), base):
            np.maximum(peak, abs(value - rest), out=peak)
    gaze_response = {}
    names = [d.getJointName(i).lower() for i in range(d.getJointCount())]
    for direction in ("Up", "Down", "Left", "Right"):
        gaze = {
            "CTRL_expressions.eyeLook" + direction + side: 0.10 for side in ("L", "R")
        }
        pose = rt.global_joints(rt.evaluate(gaze)[0])
        movement = (
            np.linalg.norm((pose[:, :3, 3] - bind[:, :3, 3]) @ rt.to_blender, axis=1)
            * 1000
        )
        eyelids = [i for i, n in enumerate(names) if "eyelid" in n]
        eyes = [i for i, n in enumerate(names) if n.endswith(("l_eye", "r_eye"))]
        if not eyes or not eyelids:
            raise ValueError("Missing eye joint landmarks")
        angles = []
        for i in eyes:
            from mathutils import Matrix

            rot = (
                Matrix(pose[i, :3, :3])
                .to_quaternion()
                .rotation_difference(Matrix(bind[i, :3, :3]).to_quaternion())
            )
            angles.append(float(np.degrees(rot.angle)))
        gaze_response[direction] = {
            "eye_degrees": angles,
            "max_lid_joint_travel_mm": float(movement[eyelids].max()),
        }
        if min(angles) <= 0 or movement[eyelids].max() <= 0:
            raise ValueError("Eye target did not drive both globes and lid follow")
    board_names = list(controls(0))
    series = {k: [] for k in types}
    raw_series = []
    frames = list(range(105) if frames is None else frames)
    previous = None
    previous_path = None
    frame_paths = []
    for frame in frames:
        inputs = controls(frame)
        for name, value in inputs.items():
            board[name] = value
        outputs = rt.evaluate({k: board[k] for k in board_names})
        for k, values in zip(types, outputs):
            series[k].append(values)
        raw_series.append([inputs[k] for k in board_names])
        destination = images / f"{frame:04d}.png"
        if previous == inputs:
            shutil.copyfile(previous_path, destination)
        else:
            transforms = rt.global_joints(outputs[0]) @ inverse
            for s, obj in zip(surfaces, meshes, strict=True):
                positions = (s.deform(transforms, outputs[2]) @ rt.to_blender).astype(
                    "f4"
                )
                obj.data.vertices.foreach_set("co", positions.ravel())
                obj.data.update()
            scene.render.filepath = str(destination)
            bpy.ops.render.render(write_still=True)
        previous, previous_path = inputs, destination
        frame_paths.append(str(destination))
    if not all(np.max(np.abs(x)) > 0 for x in maxima):
        raise ValueError("An entire output family failed to respond")
    np.savez_compressed(
        output / "evaluation.npz",
        frame=frames,
        raw=raw_series,
        raw_names=board_names,
        joint_names=[d.getJointName(i) for i in range(d.getJointCount())],
        blendshape_names=[
            d.getBlendShapeChannelName(i) for i in range(d.getBlendShapeChannelCount())
        ],
        animated_map_names=[
            d.getAnimatedMapName(i) for i in range(d.getAnimatedMapCount())
        ],
        **series,
    )

    def changed(arr, baseline):
        active = np.abs(arr - baseline) > 1e-6
        if active.ndim > 1:
            active = active.any(0)
        return active

    lod = {
        "joints": d.getJointIndicesForLOD(0),
        "PSD": list(range(d.getPSDCount())),
        "blendshapes": d.getBlendShapeChannelIndicesForLOD(0),
        "animated_maps": d.getAnimatedMapIndicesForLOD(0),
    }
    coverage = {}
    for key, mx, neutral in zip(types, maxima, base):
        motion = changed(np.asarray(series[key]), neutral)
        active = mx > 1e-6
        if key == "joints":
            motion, active = [v.reshape(-1, 10).any(1) for v in (motion, active)]
        coverage[key] = {
            "lod0_count": len(lod[key]),
            "responded_to_probes": int(active[lod[key]].sum()),
            "changed_in_clip": int(motion[lod[key]].sum()),
        }
    receipt = {
        "dna": str(dna_path),
        "sha256": hashlib.sha256(Path(dna_path).read_bytes()).hexdigest(),
        "bindings": str(bindings),
        "riglogic": rt.version,
        "blender": bpy.app.version_string,
        "dna_generation": d.getFileFormatGeneration(),
        "dna_version": d.getFileFormatVersion(),
        "lod": 0,
        "raw_controls": len(rt.names),
        "meshes": [s.name for s in surfaces],
        "coverage": coverage,
        "isolated_gaze": gaze_response,
        "neutral_max_error_mm": neutral_error,
        "frames": frames,
        "fps": 200,
        "left_onset_frame": 24,
        "right_onset_frame": 25,
        "close_ms": 80,
        "hold_ms": 35,
        "open_ms": 165,
        "wrinkle_weights": "Native animated-map outputs recorded per frame; preview uses static sample maps.",
        "images": frame_paths,
    }
    (output / "evaluation.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def encode(output):
    import av
    from PIL import Image

    output = Path(output)
    receipt = json.loads((output / "evaluation.json").read_text())
    frames = receipt["frames"]
    if frames != list(range(len(frames))):
        raise ValueError("Movie requires consecutive evaluated frames")
    path = output / "living-blink.mp4"
    with av.open(str(path), "w") as movie:
        stream = movie.add_stream("libx264", rate=receipt["fps"])
        for i, frame in enumerate(receipt["images"]):
            with Image.open(frame) as image:
                if i == 0:
                    stream.width, stream.height = image.size
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"crf": "14"}
                for packet in stream.encode(
                    av.VideoFrame.from_image(image.convert("RGB"))
                ):
                    movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    with av.open(str(path)) as movie:
        frames_read = list(movie.decode(video=0))
    times = [float(f.pts * f.time_base) for f in frames_read]
    if len(times) != len(frames) or not np.allclose(
        times, np.asarray(frames) / receipt["fps"]
    ):
        raise ValueError("Encoded times differ from evaluated frames")
    errors = []
    for frame, original in zip(frames_read, receipt["images"], strict=True):
        with Image.open(original) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=float)
        errors.append(float(np.abs(frame.to_ndarray(format="rgb24") - rgb).mean()))
    (output / "movie.json").write_text(
        json.dumps(
            {
                "decoded_frames": len(times),
                "fps": receipt["fps"],
                "duration_s": len(times) / receipt["fps"],
                "max_timestamp_error_s": float(
                    np.max(np.abs(times - np.asarray(frames) / receipt["fps"]))
                ),
                "mean_absolute_codec_error_8bit": float(np.mean(errors)),
                "max_frame_mean_error_8bit": max(errors),
            },
            indent=2,
        )
    )
    return path


def main():
    import argparse

    from .trials import run_native

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bindings", "dna", "textures", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run_native(
        None,
        "from workbench.dna_smoke import run; run(*sys.argv[-4:], samples=24)",
        [p.resolve() for p in (args.bindings, args.dna, args.textures, args.output)],
        threads=8,
        timeout=600,
    )
    print(encode(args.output))


if __name__ == "__main__":
    main()
