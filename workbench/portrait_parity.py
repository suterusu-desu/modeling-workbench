"""Matched Cycles portraits and foreground-only display-space comparisons."""

import json
from pathlib import Path


def capture(guide, center, width, output, views, *, size=1024, samples=24, illumination="studio",
            arms=("source", "ict"), registration=None, sequence=None, denoise=False):
    """Render the registered source and live ICT meshes through one fixed studio rig."""
    import math
    import bpy
    from mathutils import Vector
    from .blender import studio_lighting
    from .seamless_head import registered_scan

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    scene = bpy.context.scene
    actor = {bpy.data.objects[name] for name in (
        "Wrapped skin", "Mouth cavity and dentition", "Globe.L", "Globe.R", "Cornea.L", "Cornea.R")}
    actor.update(o for o in scene.objects if o.name.startswith("Lid waterline"))
    actor.update(o for o in scene.objects if o.get("workbench_role") in {"facial_hair", "upper_lashes", "lower_lashes"})
    details = {o for o in scene.objects if o.get("workbench_role") == "ict_skin_detail"}
    if details:
        actor.discard(bpy.data.objects["Wrapped skin"])
        actor.update(details)
    scan = registered_scan(guide) if "source" in arms else None
    if registration is not None and scan is not None:
        from mathutils import Matrix
        rotation = Matrix(registration["rotation"]).to_4x4()
        scan.matrix_world = (Matrix.Translation(registration["translation"]) @ rotation @
                             Matrix.Scale(registration["scale"], 4) @ scan.matrix_world)
    for obj in scene.objects:
        if obj.type in {"MESH", "LIGHT"}:
            obj.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = denoise
    scene.cycles.seed = 0
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.world = bpy.data.worlds.new("Parity studio")
    scene.world.use_nodes = True
    center = Vector(center)
    bounds = [list(center - Vector([width / 2] * 3)), list(center + Vector([width / 2] * 3))]
    if illumination == "studio":
        studio_lighting(scene, bounds, center)
    elif illumination == "uniform" or isinstance(illumination, dict):
        # A unit white environment supplies a reproducible diffuse reflectance reference.
        world = scene.world.node_tree.nodes["Background"]
        world.inputs["Color"].default_value = (1, 1, 1, 1)
        world.inputs["Strength"].default_value = 1 if illumination=="uniform" else illumination["environment"]
        if isinstance(illumination, dict):
            light=bpy.data.lights.new("Reference softbox","AREA")
            key=bpy.data.objects.new("Reference softbox",light)
            scene.collection.objects.link(key)
            key.location=center+width*Vector(illumination["offset"])
            key.rotation_euler=(center-key.location).to_track_quat("-Z","Y").to_euler()
            light.energy=illumination["power_per_square_unit"]*width**2
            light.shape="DISK";light.size=illumination["diameter"]*width
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0
        scene.view_settings.gamma = 1
    else:
        raise ValueError("Unknown portrait lighting")
    bpy.context.view_layer.update()
    camera = bpy.data.cameras.new("Parity orthographic")
    obj = bpy.data.objects.new("Parity camera", camera)
    scene.collection.objects.link(obj)
    scene.camera = obj
    camera.type = "ORTHO"
    camera.ortho_scale = width
    camera.clip_start = width / 100
    camera.clip_end = width * 10
    receipt = dict(illumination=illumination, blender=bpy.app.version_string, resolution=size, samples=samples, denoise=denoise,
                   camera_width=width, center=list(center), view_transform=scene.view_settings.view_transform,
                   look=scene.view_settings.look, exposure=scene.view_settings.exposure,
                   gamma=scene.view_settings.gamma, display=scene.display_settings.display_device,
                   lights=[dict(name=o.name, matrix=[list(row) for row in o.matrix_world],
                                energy=o.data.energy, size=o.data.size) for o in scene.objects
                           if o.type == "LIGHT" and not o.hide_render], views={})
    for label, view in views.items():
        spec = view if isinstance(view, dict) else {"angle": view}
        angle = spec["angle"]
        aim = Vector(spec.get("center", center))
        camera.ortho_scale = spec.get("width", width)
        direction = Vector([math.sin(math.radians(angle)), -math.cos(math.radians(angle)), 0])
        obj.location = aim + direction * width * 3
        obj.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        matrix = obj.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=size, y=size) @ obj.matrix_world.inverted()
        receipt["views"][label] = {"matrix_world": [list(row) for row in obj.matrix_world],
                                  "view_projection_matrix": [list(row) for row in matrix],
                                  "resolution": [size, size], "width": camera.ortho_scale, "angle": angle}
        for arm, visible in (("source", {scan}), ("ict", actor)):
            if arm not in arms:
                continue
            for mesh in actor | ({scan} if scan is not None else set()):
                mesh.hide_render = mesh not in visible
            if sequence is None:
                scene.render.filepath = str(output / f"{label}-{arm}.png")
                bpy.ops.render.render(write_still=True)
            else:
                from .reopen_poses import pose
                if arm != "ict":
                    raise ValueError("A blink sequence needs the live ICT arm")
                for frame, values in sequence["poses"].items():
                    if not frame.isdecimal():
                        raise ValueError("Expected numeric frame labels")
                    pose(sequence["reference"], values)
                    scene.render.filepath = str(output / f"{label}-{arm}-{frame}.png")
                    bpy.ops.render.render(write_still=True)
                receipt["sequence"] = sequence
        (output / "studio.json").write_text(json.dumps(receipt, indent=2))


def compare(source, fitted, output):
    """L1, signed channel drift and local luminance SSIM over the union silhouette."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    def load(path):
        with Image.open(path) as im:
            if im.mode != "RGBA":
                raise ValueError("Expected RGBA renders with transparent film")
            rgba = np.asarray(im, dtype=float) / 255
        alpha = rgba[..., 3:]
        return rgba[..., :3] * alpha + 0.5 * (1 - alpha), alpha[..., 0]

    a, alpha = load(source)
    b, beta = load(fitted)
    if a.shape != b.shape:
        raise ValueError("Render dimensions differ")
    mask = np.maximum(alpha, beta) > 0
    if not mask.any() or not alpha.any() or not beta.any():
        raise ValueError("Empty portrait arm")
    ya, yb = (rgb @ [0.2126, 0.7152, 0.0722] for rgb in (a, b))
    def smooth(x):
        return gaussian_filter(x, sigma=1.5, radius=5)
    ma, mb = smooth(ya), smooth(yb)
    va, vb = smooth(ya**2) - ma**2, smooth(yb**2) - mb**2
    cov = smooth(ya * yb) - ma * mb
    ssim = ((2 * ma * mb + .01**2) * (2 * cov + .03**2) /
            ((ma**2 + mb**2 + .01**2) * (va + vb + .03**2)))
    delta = b - a
    l1 = abs(delta).mean(axis=2)
    # Fixed scale across views, black at zero and white at full-range error.
    heat = np.clip(l1[..., None] * 3 - np.array([0, 1, 2]), 0, 1)
    Image.fromarray(np.rint(255 * heat).astype("uint8")).save(output)
    return dict(foreground_pixels=int(mask.sum()), L1=float(l1[mask].mean()), SSIM=float(ssim[mask].mean()),
                mean_delta_RGB_8bit=(255 * delta[mask].mean(axis=0)).tolist())


def front_frame_from_silhouette(render, preview, center, width):
    """Calibrate an orthographic front view from paired silhouette rows in the source preview."""
    import numpy as np
    from PIL import Image
    from scipy.optimize import least_squares
    from scipy.ndimage import label

    with Image.open(render) as im:
        if im.mode != "RGBA":
            raise ValueError("Registered source render needs alpha")
        a = np.asarray(im)[..., 3] >= 128
    with Image.open(preview) as im:
        b = np.asarray(im.convert("RGB"), dtype="int16")
    if a.shape != b.shape[:2] or a.shape[0] != a.shape[1]:
        raise ValueError("Front calibration requires equal square images")
    colors, counts = np.unique(np.vstack((b[:, 0], b[:, -1])), axis=0, return_counts=True)
    background = colors[counts.argmax()]
    b = np.max(abs(b - background), axis=2) > 2
    def spans(mask):
        labels, n = label(mask)
        if not n:
            raise ValueError("Missing silhouette")
        region = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
        y = np.flatnonzero(region.any(1))
        return y, np.c_[region[y].argmax(1), mask.shape[1] - 1 - region[y, ::-1].argmax(1)]
    sy, edges = spans(a)
    ty, target = spans(b)
    def residual(params):
        scale, dx, dy = params
        rows = (ty - dy) / scale
        projected = np.column_stack([np.interp(rows, sy, side) for side in edges.T])
        return (projected * scale + dx - target).ravel()
    # Initialize from the widest head section, then fit both full contours robustly.
    sw, tw = np.ptp(edges, axis=1), np.ptp(target, axis=1)
    i, j = sw.argmax(), tw.argmax()
    scale = tw[j] / sw[i]
    initial = [scale, target[j].mean() - scale * edges[i].mean(), ty[j] - scale * sy[i]]
    fit = least_squares(residual, initial, bounds=([0.25, -a.shape[1], -a.shape[0]],
                        [4, a.shape[1], a.shape[0]]), loss="soft_l1")
    scale, dx, dy = fit.x
    side = a.shape[0]
    origin = (side - 1) / 2
    new_width = width / scale
    c = np.asarray(center).copy().astype(float)
    c[0] -= (dx + (scale - 1) * origin) * new_width / side
    c[2] += (dy + (scale - 1) * origin) * new_width / side
    return {"center": c.tolist(), "width": float(new_width),
            "silhouette_p95_pixels": float(np.quantile(abs(fit.fun), .95)),
            "silhouette_median_pixels": float(np.median(abs(fit.fun))),
            "rows": len(ty)}

def albedo_reference(guide, center, width, output, *, size=1024):
    """Read the source GLB's visible albedo texels in a calibrated front view, without a BSDF."""
    import numpy as np
    from PIL import Image
    from .skin_transfer import scanned_surface, EmbreeScene, TriangleMesh, cast, lookup

    points, _, faces, uv, images = scanned_surface(guide)
    scene = EmbreeScene()
    mesh = TriangleMesh(scene, points, faces)
    result = np.zeros((size, size, 4), dtype="uint8")
    x = (np.arange(size) + .5 - size / 2) * width / size + center[0]
    z = center[2] - (np.arange(size) + .5 - size / 2) * width / size
    for i in range(0, size, 32):
        xx, zz = np.meshgrid(x, z[i:i+32])
        origins = np.c_[xx.ravel(), np.full(xx.size, points[:, 1].min() - width), zz.ravel()]
        hit, bc, _ = cast(scene, origins, np.broadcast_to([0, 1, 0], origins.shape))
        visible = hit >= 0
        tex = np.einsum("ij,ijk->ik", bc[visible], uv[faces[hit[visible]]])
        tile = result[i:i+32].reshape(-1, 4)
        tile[visible, :3] = np.rint(lookup(images[0], tex)).astype("uint8")
        tile[visible, 3] = 255
    Image.fromarray(result).save(output)

def write_review(output, *, findings, galleries, tables, evidence, title, movies=(), native_pixels=False):
    """Publish diagnostic triplets and their measurements as a portable local HTML page."""
    from html import escape
    from urllib.parse import quote
    output = Path(output)
    def link(path, label):
        href = quote(str(path).replace("\\", "/"), safe="/.-")
        return f'<a href="{href}">{escape(label)}</a>'
    def panel(path, label):
        href = quote(str(path).replace("\\", "/"), safe="/.-")
        return (f'<figure><a href="{href}"><img loading="lazy" src="{href}" alt="{escape(label)}"></a>'
                f'<figcaption>{escape(label)}</figcaption></figure>')
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><style>'
            'body{font:16px/1.5 system-ui,sans-serif;background:#191b1e;color:#eee;margin:auto;max-width:1400px;padding:2rem}'
            'h1,h2,h3{line-height:1.2}h2{margin-top:2.5rem}li{margin:.35rem 0}figure{margin:0;min-width:0}'
            '.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:12px}'
            'img{display:block;width:100%;background:#999}figcaption,small{color:#c5c9cb}a{color:#9bcdf4}'
            'table{border-collapse:collapse}td,th{border-bottom:1px solid #555;text-align:left;vertical-align:top;padding:.4rem .8rem}'
            '.scroll{overflow-x:auto}details{margin:1rem 0}summary{cursor:pointer;color:#9bcdf4}</style><main><h1>'+escape(title)+'</h1>']
    if native_pixels:
        html.append('<style>.row img{width:auto;max-width:100%}</style>')
    html.append('<ul>'+''.join('<li>'+escape(x)+'</li>' for x in findings)+'</ul>')
    for caption, path in movies:
        href = quote(str(path).replace(chr(92), "/"), safe="/.-")
        html.append('<h2>'+escape(caption)+'</h2><video style="width:100%;max-height:80vh" controls muted loop playsinline preload="metadata" src="'+href+'"></video>')
    if tables:
        html.append('<details><summary>Measurements and workbench audit</summary>')
    for heading, headers, rows in tables:
        html.append('<h2>'+escape(heading)+'</h2><div class="scroll"><table><thead><tr>'+
                    ''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+
                    ''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+
                    '</tbody></table></div>')
    if tables:
        html.append("</details>")
    for heading, description, rows in galleries:
        html.append('<h2>'+escape(heading)+'</h2><p>'+escape(description)+'</p>')
        for label, images in rows:
            html.append('<h3>'+escape(label)+'</h3><div class="row">'+
                        ''.join(panel(path, caption) for path, caption in images)+'</div>')
    html.append('<h2>Evidence</h2><ul>'+''.join('<li>'+link(path,label)+'</li>' for path,label in evidence)+'</ul></main></html>')
    output.write_text("\n".join(html), encoding="utf-8")
