"""Register native UE editable surfaces to photographic landmarks before Auto-Rig."""

import json
from pathlib import Path

import numpy as np


def render(root, stage):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    from ..blender import load_asset
    from ..face_fit import points
    from ..hair_author.split_registration import uniform_camera
    from ..strand_studio import local_cycles_device
    from .conform import studio

    root = Path(root)
    spec = json.loads((root / "sculpt-photography.json").read_text())
    receipt = json.loads((root / (stage + "-ue.json")).read_text())
    marks = np.asarray(receipt["landmarks"]) * [0.01, -0.01, 0.01]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(Path(receipt["preview"]))
    (mesh,) = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    xyz = points(mesh)
    handles = {str(i): p for i, p in enumerate(marks)}
    eyes = []
    for index, slot in enumerate(mesh.material_slots):
        if "GrayTexture_Eyes" in slot.name:
            ids = {
                j
                for f in mesh.data.polygons
                if f.material_index == index
                for j in f.vertices
            }
            vertices = xyz[sorted(ids)]
            eyes.append(vertices[vertices[:, 1].argmin()])
    if len(eyes) != 2:
        raise ValueError("Expected both native globe surfaces")
    handles["eye_a"], handles["eye_b"] = sorted(eyes, key=lambda p: p[0])
    # Hidden lining, occlusion and lash cards have opaque gray FBX placeholders.
    hidden = {i for i, m in enumerate(mesh.material_slots) if "M_Hide" in m.name}
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bmesh.ops.delete(
        bm, geom=[f for f in bm.faces if f.material_index in hidden], context="FACES"
    )
    bm.to_mesh(mesh.data)
    bm.free()
    for slot in mesh.material_slots:
        color = 0.64 if "GrayTexture_Eyes" in slot.name else 0.34
        material = bpy.data.materials.new("Preview clay")
        material.use_nodes = True
        node = material.node_tree.nodes.get("Principled BSDF")
        node.inputs["Base Color"].default_value = (color, color, color, 1)
        node.inputs["Roughness"].default_value = 0.82
        slot.material = material
    output = root / ("photography-" + stage)
    output.mkdir(exist_ok=True)
    origin = marks[6]
    scene = studio(origin, 0.30, spec["pixels"], 12)
    # The scan studio normally faces +X; the editor FBX faces -Y.
    turn = Matrix.Rotation(-np.pi / 2, 3, "Z")
    for light in (o for o in scene.objects if o.type == "LIGHT"):
        light.location = Vector(origin) + turn @ (light.location - Vector(origin))
        light.rotation_euler = (
            (Vector(origin) - light.location).to_track_quat("-Z", "Y").to_euler()
        )
        if light.name.startswith("Key"):
            light.data.size = 0.25
    local_cycles_device(scene)
    scene.cycles.use_denoising = True
    result = {}
    for view, config in spec["views"].items():
        yaw, pitch = np.radians(config["angles"])
        toward = np.array(
            [np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)]
        )
        right = np.array([np.cos(yaw), np.sin(yaw), 0])
        up = np.cross(toward, right)
        projection = np.stack([right, -up])
        fit = config["fit"]
        native = np.asarray([handles[k] for k in fit]) @ projection.T
        # Use centimetres in the fit to keep its degeneracy check in physical units.
        scale_cm, shift = uniform_camera(100 * native, list(fit.values()))
        scale = 100 * scale_cm
        if stage != "inspect":
            baseline = json.loads(
                (root / "photography-inspect/cameras.json").read_text()
            )[view]
            scale, shift = baseline["px_per_m"], np.array(baseline["translation_px"])
        width = spec["pixels"] / scale
        center = (
            right * (spec["pixels"] / 2 - shift[0]) / scale
            - up * (spec["pixels"] / 2 - shift[1]) / scale
        )
        center += toward * (origin @ toward)
        matrix = (
            Matrix([Vector(right), Vector(up), Vector(toward)]).transposed().to_4x4()
        )
        matrix.translation = Vector(center + toward * 0.9)
        scene.camera.matrix_world = matrix
        scene.camera.data.ortho_scale = width
        scene.render.filepath = str(output / (view + ".png"))
        bpy.ops.render.render(write_still=True)
        screen = {
            k: (scale * (projection @ p) + shift).tolist() for k, p in handles.items()
        }
        residuals = {k: (np.array(screen[k]) - v).tolist() for k, v in fit.items()}
        result[view] = dict(
            px_per_m=scale,
            translation_px=shift.tolist(),
            fit_residual_px=residuals,
            handles_px=screen,
        )
    (output / "cameras.json").write_text(json.dumps(result, indent=2))


def plates(root, stage):
    from PIL import Image, ImageChops, ImageDraw
    from ..tripo_workflow.bakeoff import plate

    root = Path(root)
    config = json.loads((root / "sculpt-photography.json").read_text())
    directory = root / ("photography-" + stage)
    cameras = json.loads((directory / "cameras.json").read_text())
    sheet = Image.new("RGB", (3 * 330, len(cameras) * 330), "#ccc")
    for row, (view, cam) in enumerate(cameras.items()):
        photo = Image.open(config["views"][view]["photo"]).convert("RGB")
        clay = plate(directory / (view + ".png"))[0].convert("RGB")
        split = clay.copy()
        mid = (
            round(config["views"][view]["fit"]["50"][0])
            if view.startswith("front")
            else photo.width // 2
        )
        split.paste(photo.crop((0, 0, mid, photo.height)), (0, 0))
        split.save(directory / (view + "-split.png"))
        overlay = Image.blend(photo, clay, 0.50)
        overlay.save(directory / (view + "-overlay.png"))
        ImageChops.difference(photo, clay).point(lambda x: min(255, x * 4)).save(
            directory / (view + "-diff-4x.png")
        )
        for col, im in enumerate((photo, clay, split)):
            sheet.paste(
                im.resize((330, 330), Image.Resampling.LANCZOS), (330 * col, 330 * row)
            )
        ImageDraw.Draw(sheet).text((6, 330 * row + 6), view, fill="black")
    sheet.save(directory / "comparison.jpg", quality=95)


def measure(root, stage):
    import cv2
    from PIL import Image
    from ..likeness_audit.features import Landmarks
    from ..tripo_workflow.bakeoff import plate
    from ..tripo_workflow.landmarks import matte

    root = Path(root)
    spec = json.loads((root / "sculpt-photography.json").read_text())
    cameras = json.loads((root / ("photography-" + stage) / "cameras.json").read_text())
    observed = json.loads((root / "observed-surface.json").read_text())
    detector = Landmarks()
    report = {}
    try:
        for view, cam in cameras.items():
            photo = np.asarray(Image.open(spec["views"][view]["photo"]).convert("RGB"))
            image, alpha = plate(root / ("photography-" + stage) / (view + ".png"))
            row = {"fit_residual_px": cam["fit_residual_px"]}
            if view.startswith("front"):
                a, b = detector(photo), detector(np.asarray(image))
                if a is None or b is None:
                    raise ValueError("Missing photographic features in " + view)
                row["landmark_displacement_px"] = {
                    label: (b[idx] - a[idx]).tolist()
                    for label, idx in {
                        "chin": 152,
                        "jaw_left": 172,
                        "jaw_right": 397,
                        "upper_lid_left": 159,
                        "upper_lid_right": 386,
                        "lower_lid_left": 145,
                        "lower_lid_right": 374,
                        "upper_lip": 0,
                        "lower_lip": 17,
                        "left_ala": 98,
                        "right_ala": 327,
                        "brow_left": 107,
                        "brow_right": 336,
                    }.items()
                }
            else:
                # Find distances to the actual outside profile in a bounded chin/nasal region.
                source = matte(photo)[1]
                target = np.asarray(alpha) > 127

                def edge(mask):
                    return cv2.morphologyEx(
                        mask.astype("u1"), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")
                    )

                y, x = np.nonzero(edge(source))
                distance = cv2.distanceTransform(
                    1 - edge(target), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
                )
                row["outline_error_px"] = {}
                for name, (x0, y0, x1, y1) in observed[view]["outline_boxes"].items():
                    keep = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
                    if not keep.any():
                        raise ValueError("Empty photographed outline in " + name)
                    row["outline_error_px"][name] = dict(
                        count=int(keep.sum()),
                        median=float(np.median(distance[y[keep], x[keep]])),
                        p95=float(np.percentile(distance[y[keep], x[keep]], 95)),
                    )
            marks = observed[view]["ear_lobe"]
            if stage in marks:
                row["ear_lobe_displacement_px"] = (
                    np.asarray(marks[stage]) - marks["photo"]
                ).tolist()
            report[view] = row
    finally:
        detector.close()
    folder = root / ("photography-" + stage)
    (folder / "residuals.json").write_text(json.dumps(report, indent=2))
    return report


def publish(root, sculpt, portrait):
    """Publish the saved native sculpt alongside the rig and its independent replay."""
    from html import escape
    from os.path import relpath
    from ..tripo_workflow import packs

    root, sculpt, portrait = map(Path, (root, sculpt, portrait))
    initial = root / "photography-inspect"
    final = sculpt / "photography-reopen"
    performance = packs.read(root / "performance.json")
    replay = packs.read(root / "native-replay.json")
    dna = root / "veteran_head.dna"
    if (
        performance["output_sha256"] != replay["output_sha256"]
        or packs.sha(dna) != replay["dna_sha256"]
        or replay["dna_sha256"] != performance["dna_sha256"]
        or performance["frames"] != replay["frames"]
    ):
        raise ValueError(
            "Independent replay does not identify the released DNA and complete performance"
        )
    clearance = packs.read(root / "performance-clearance.json")
    if set(clearance) != {str(i) for i in range(replay["frames"])}:
        raise ValueError("Incomplete exterior clearance sweep")
    peak = max(max(row["exterior_contacts_lr"]) for row in clearance.values())

    def url(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return escape(Path(relpath(path, root)).as_posix(), quote=True)

    def link(path, text):
        return f'<a href="{url(path)}">{escape(text)}</a>'

    def figure(path, label):
        return f'<figure><a href="{url(path)}"><img src="{url(path)}" loading="lazy" alt="{escape(label)}"></a><figcaption>{escape(label)}</figcaption></figure>'

    case = packs.read(root / "sculpt-photography.json")
    rows = []
    ray_fit = (root / "ray-fit.json").is_file()
    for view, spec in case["views"].items():
        views = [
            (
                Path(spec["photo"]),
                "Original haired photograph" if ray_fit else "Approved bare photograph",
            ),
            (
                initial / (view + ".png"),
                "Previous editable Character" if ray_fit else "Stock conformance",
            ),
            (final / (view + ".png"), "Final editable Character"),
            (final / (view + "-split.png"), "Photograph and sculpt split"),
        ]
        rows.append(
            f'<h2>{escape(view)}</h2><div class="row">'
            + "".join(figure(p, t) for p, t in views)
            + "</div><p>"
            + link(final / (view + "-overlay.png"), "50% overlay")
            + " · "
            + link(final / (view + "-diff-4x.png"), "4× RGB difference")
            + "</p>"
        )
    mouth_split = portrait / "lower-face-gate/lips-and-stubble-split.png"
    portrait_review = portrait / "review.html"
    portrait_links = []
    if mouth_split.is_file() and portrait_review.is_file():
        portrait_links = [
            (mouth_split, "Native mouth and chin split"),
            (portrait_review, "Full portrait and groom review"),
        ]
    records = [
        *portrait_links,
        (dna, "Standalone head DNA"),
        *[
            (root / name, label)
            for name, label in (
                ("measurements.json", "Native head measurements"),
                ("inspection.json", "Visual inspection"),
                ("registration-audit.json", "Fixed photo cameras"),
            )
            if (root / name).is_file()
        ],
        (Path(packs.read(root / "export-ue.json")["packages"][0]), "DCC head DNA"),
        (root / "export-ue.json", "UE Character export"),
        (initial / "residuals.json", "Stock measurements"),
        (final / "residuals.json", "Sculpted measurements"),
        (sculpt / "reopened-fit-audit.json", "Reopened pre-rig fit"),
        *(
            [(root / "ray-fit.json", "Five-view native landmark rays")]
            if (root / "ray-fit.json").is_file()
            else []
        ),
        (root / "native-replay.json", "Standalone replay"),
        (root / "performance.json", "Blender replay"),
        (root / "performance-clearance.json", "Every performance frame"),
        (root / "exterior-replay.json", "Blink and speech sweep"),
    ]
    movie = portrait / "blink/quarter-speed.mp4"
    lower = portrait / "lower-face-gate"
    caption = (
        "The original cameras stay fixed. The lip seal and chin use front and profile observations. "
        "The beard obscures part of the underlying chin."
        if lower.exists()
        else "Each view keeps the same eye, nose and mouth camera through both native sculpt stages. Profile chin and ear measurements are held out."
    )
    lower_plates = []
    if lower.is_dir():
        lower_plates = [
            '<h2>Lower-face gate at native scale</h2><div class="row">',
            *[
                figure(lower / ("lips-and-stubble-" + name + ".png"), label)
                for name, label in (
                    ("photo", "Original photograph"),
                    ("v6", "Native head"),
                    ("split", "Fixed-camera split"),
                    ("diff-4x", "4× RGB difference"),
                )
            ],
            "</div>",
        ]
    content = [
        '<!doctype html><meta charset="utf-8"><title>Native head review</title><style>body{font:16px/1.45 system-ui;max-width:1600px;margin:3%;background:#1c2022;color:#eee}a{color:#bcddf2}.row{display:flex;gap:8px;overflow:auto}figure{margin:0;flex:1;min-width:175px}img{display:block;width:100%}video{width:min(94%,750px)}</style>',
        "<h1>Native head review</h1><p>",
        escape(packs.read(root / "export-ue.json")["asset"]),
        "</p>",
        f"<p>{replay['frames']} frames reproduced bit-for-bit in standalone OpenRigLogic {escape(replay['runtime'])}. Peak exterior lid–globe contacts per eye: {peak}. ",
        f"Peak active wrinkle outputs: {max(x['active_wrinkles'] for x in clearance.values())}.</p>",
        f"<p>{caption} Photograph-to-clay differences also include illumination and material.</p>",
        "<p>" + " · ".join(link(p, t) for p, t in records) + "</p>",
        *lower_plates,
        *rows,
        "<h2>Living blink</h2>",
        f'<video controls loop src="{url(movie)}"></video><p>',
        link(portrait / "blink/blink-frames.jpg", "Native eye frames"),
        " · ",
        link(portrait / "review.html", "Full groom and skin review"),
        "</p>",
    ]
    (root / "review.html").write_text("".join(content), encoding="utf8")
