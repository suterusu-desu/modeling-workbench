"""Time-based facial animation for registered ARKit morphs. No cloud call by default."""

import csv
import json
import math
from pathlib import Path

from .face_rig import SHAPES

CANONICAL = {s.casefold(): s for s in SHAPES}


def sample(time, values):
    time = float(time)
    if not math.isfinite(time) or time < 0:
        raise ValueError("Expected a nonnegative sample time in seconds")
    weights = {}
    for name, v in values.items():
        key = CANONICAL.get(name.strip().casefold())
        if not key:
            continue
        v = float(v)
        if not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("Invalid blendshape coefficient: " + name)
        weights[key] = v
    if not weights:
        raise ValueError("No matching ARKit channels")
    return {"time": time, "weights": weights}


def validate(frames):
    if not frames or any(b["time"] <= a["time"] for a, b in zip(frames, frames[1:])):
        raise ValueError("Expected strictly increasing facial sample times")
    return frames


def coefficients(path, fps=30):
    path = Path(path)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid sample rate")
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            field = next(
                (
                    k
                    for k in reader.fieldnames or []
                    if k.strip().lower()
                    in ("timecode", "time_code", "time", "time(s)", "time (seconds)")
                ),
                None,
            )
            return validate(
                [
                    sample(row[field] if field else i / fps, row)
                    for i, row in enumerate(reader)
                ]
            )
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and "weightMat" in data:
        rate = float(data.get("exportFps", fps))
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid Audio2Face exportFps")
        return validate(
            [
                sample(i / rate, dict(zip(data["facsNames"], row, strict=True)))
                for i, row in enumerate(data["weightMat"])
            ]
        )
    rows = data["frames"] if isinstance(data, dict) else data
    return validate(
        [
            sample(
                row.get("time", row.get("timeCode", i / fps)),
                row.get("weights", row.get("blendshapes", row)),
            )
            for i, row in enumerate(rows)
        ]
    )


def video_track(path, model):
    import av
    import mediapipe as mp

    tasks = mp.tasks
    conf = tasks.vision.FaceLandmarkerOptions(
        base_options=tasks.BaseOptions(
            model_asset_path=str(model), delegate=tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    frames = []
    with (
        av.open(str(path)) as movie,
        tasks.vision.FaceLandmarker.create_from_options(conf) as detector,
    ):
        start = None
        prev = -1
        for frame in movie.decode(video=0):
            if frame.time is None:
                raise ValueError("Video needs frame presentation timestamps")
            if start is None:
                start = frame.time
            ms = round((frame.time - start) * 1000)
            if ms <= prev:
                continue
            prev = ms
            im = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=frame.to_ndarray(format="rgb24")
            )
            found = detector.detect_for_video(im, ms).face_blendshapes
            if not found:
                raise ValueError(f"Portrait tracking lost the face at {ms} ms")
            # Face Landmarker has a neutral category and no tongue-out estimate.
            frames.append(
                sample(ms / 1000, {v.category_name: v.score for v in found[0]})
            )
    return validate(frames)


def generate_portrait_video(image, prompt, out):
    """Explicit one-shot fal job. Persist the request ID before waiting for its result."""
    import fal_client
    import httpx

    endpoint = "fal-ai/kling-video/v2.6/pro/image-to-video"
    out = Path(out)
    receipt = out.with_suffix(".fal.json")
    if out.exists():
        raise ValueError("Choose a new video destination")
    from hashlib import sha256

    inputs = {
        "image_sha256": sha256(Path(image).read_bytes()).hexdigest(),
        "prompt": prompt,
        "endpoint": endpoint,
    }
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if any(saved[k] != v for k, v in inputs.items()):
            raise ValueError("Existing fal receipt refers to different inputs")
        handle = fal_client.get_handle(endpoint, saved["request_id"])
    else:
        url = fal_client.upload_file(str(image))
        handle = fal_client.submit(
            endpoint,
            arguments={
                "start_image_url": url,
                "prompt": prompt,
                "duration": "5",
                "generate_audio": True,
            },
        )
        receipt.write_text(
            json.dumps({**inputs, "request_id": handle.request_id}, indent=2)
        )
    result = handle.get()
    tmp = out.with_suffix(".partial")
    with (
        httpx.stream(
            "GET", result["video"]["url"], follow_redirects=True, timeout=90
        ) as resp,
        tmp.open("wb") as stream,
    ):
        resp.raise_for_status()
        for part in resp.iter_bytes():
            stream.write(part)
    tmp.replace(out)
    return out


def encode(folder, name, fps):
    import av
    from PIL import Image

    with av.open(str(folder / name), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = stream.height = 320
        stream.pix_fmt = "yuv420p"
        for p in sorted(folder.glob("frame-*.png")):
            with Image.open(p) as im:
                frame = av.VideoFrame.from_image(im.convert("RGB"))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def publish(root, key, path, model=None, fps=30):
    import av
    from PIL import Image
    from . import blender, workspace as ws
    from .tripo import digest

    state = ws.read(root)
    entry = state["candidates"][key]
    face = entry["face_test"]
    src = ws.local(root, face["glb"])
    params = json.loads(ws.local(root, face["report"]).read_text(encoding="utf-8"))
    if params["export_sha256"] != digest(src):
        raise ValueError("Facial export changed")
    frames = video_track(path, model) if model else coefficients(path, fps)
    if len(frames) < 2 or frames[-1]["time"] <= 0:
        raise ValueError("Motion preview requires two or more samples")
    with ws.artifact(root, "edits") as out:
        (out / "track.json").write_text(json.dumps({"frames": frames}))
        blender.run(
            {
                "source": str(src),
                "output": str(out),
                "motion": {"frames": frames, "fps": fps},
            },
            timeout=max(180, round(30 * frames[-1]["time"])),
        )
        encode(out, "motion.mp4", fps)
        result = {
            k: ws.relative(root, out / v)
            for k, v in {
                "video": "motion.mp4",
                "track": "track.json",
                "glb": "animated.glb",
            }.items()
        }
        if model:
            import shutil

            reference = out / ("reference" + Path(path).suffix.lower())
            shutil.copyfile(path, reference)
            result["reference"] = ws.relative(root, reference)
        result.update(input_sha256=digest(path), face_sha256=params["export_sha256"])
        with ws.change(root, state["revision"]) as updated:
            updated["candidates"][key]["motion"] = result
        return result


def animate(options, out):
    import bpy
    import numpy as np
    from . import inspect
    from .face_native import set_expression

    frames = options["frames"]
    fps = options["fps"]
    scene = bpy.context.scene
    scene.render.fps = fps
    names = {k for row in frames for k in row["weights"]}
    for data in bpy.data.shape_keys:
        for name in names:
            block = data.key_blocks.get(name)
            if block is None:
                continue
            for row in frames:
                block.value = row["weights"].get(name, 0)
                block.keyframe_insert(data_path="value", frame=1 + fps * row["time"])
    scene.frame_end = 1 + math.ceil(fps * frames[-1]["time"])
    scene.frame_set(1)
    bpy.ops.export_scene.gltf(
        filepath=str(out / "animated.glb"),
        export_morph=True,
        export_animations=True,
        export_animation_mode="SCENE",
        export_frame_range=True,
    )
    low, high = np.array(inspect.bounds())
    h = high[2] - low[2]
    eye = [
        o.matrix_world.translation
        for o in scene.objects
        if o.name.startswith("Globe.") and o.type == "MESH"
    ]
    mid = np.mean(eye, axis=0) if eye else (low + high) / 2
    target = [mid[0], mid[1], low[2] + 0.915 * h]
    inspect.render(
        out,
        {"bounds": [low.tolist(), high.tolist()]},
        view={"target": target, "width": 0.20 * h, "azimuth": 0, "elevation": 0},
        turntable=False,
    )
    (out / "view.png").replace(out / "frame-000001.png")
    for i in range(2, scene.frame_end + 1):
        scene.frame_set(i)
        scene.render.filepath = str(out / f"frame-{i:06}.png")
        bpy.ops.render.render(write_still=True)
    return {"frames": scene.frame_end, "fps": fps}
