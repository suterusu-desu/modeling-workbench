"""Place LOD0 DNA in the solved scan frame using identical template UV landmarks."""

import json
from pathlib import Path

import numpy as np


def rigid(a, b):
    ma, mb = a.mean(0), b.mean(0)
    u, _, vh = np.linalg.svd((a - ma).T @ (b - mb))
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    rotation = u @ vh
    return rotation, mb - ma @ rotation


def register(surface, rt, template):
    from .face_fit import points

    p = surface.rest @ rt.to_blender
    q = points(template)
    indices = np.concatenate(surface.faces)

    def lookup(uv, idx):
        # Bilateral and overlapping UVs cannot identify a unique landmark.
        result = {}
        for key, i in zip(map(tuple, np.rint(uv * 1e5).astype(int)), idx):
            previous = result.setdefault(key, i)
            if previous != i:
                result[key] = -1
        return result

    a = lookup(surface.uv.astype("f2").astype("f4"), indices)
    loops = np.empty(len(template.data.loops), "i4")
    template.data.loops.foreach_get("vertex_index", loops)
    candidates = []
    for layer in template.data.uv_layers:
        uv = np.empty((len(loops), 2), "f4")
        layer.uv.foreach_get("vector", uv.ravel())
        for flip in (False, True):
            coords = uv.copy()
            if flip:
                coords[:, 1] = 1 - coords[:, 1]
            b = lookup(coords, loops)
            pairs = np.array(
                sorted(
                    {(a[k], b[k]) for k in a.keys() & b.keys() if min(a[k], b[k]) >= 0}
                )
            )
            if len(pairs) >= 300:
                candidates.append((len(pairs), layer.name, flip, pairs))
    if not candidates:
        raise ValueError("No reliable shared template UV anchors")
    _, layer, flip, pairs = max(candidates, key=lambda c: c[0])
    a, b = p[pairs[:, 0]], q[pairs[:, 1]]
    keep = np.ones(len(a), bool)
    for _ in range(5):
        r, t = rigid(a[keep], b[keep])
        err = np.linalg.norm(a @ r + t - b, axis=1)
        keep = err <= np.percentile(err, 70)
    return (
        r,
        t,
        {
            "uv_layer": layer,
            "flipped_v": flip,
            "shared_landmarks": len(pairs),
            "median_residual_mm": float(1000 * np.median(err)),
            "p95_residual_mm": float(1000 * np.percentile(err, 95)),
        },
    )


def prepare(bindings, dna, root):
    import bpy
    from mathutils import Vector
    from .blender import load_asset
    from .dna_runtime import Runtime, Surface
    from .dna_smoke import _mesh
    from .dna_reproject import bake_skin

    root = Path(root)
    out = root / "lookdev"
    out.mkdir(exist_ok=True)
    rt = Runtime(bindings, dna)
    surface = Surface(rt.reader, rt.reader.getMeshIndicesForLOD(0)[0])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(root / "identity-proof/solved-template.fbx")
    (template,) = bpy.context.selected_objects
    r, t, receipt = register(surface, rt, template)
    from mathutils.kdtree import KDTree
    from .face_fit import points

    layer = template.data.uv_layers[receipt["uv_layer"]]
    uv = np.empty((len(template.data.loops), 2), "f4")
    layer.uv.foreach_get("vector", uv.ravel())
    if receipt["flipped_v"]:
        uv[:, 1] = 1 - uv[:, 1]
    indices = np.empty(len(uv), "i4")
    template.data.loops.foreach_get("vertex_index", indices)
    tree = KDTree(len(uv))
    for i, (u, v) in enumerate(uv):
        tree.insert((u, v, 0), i)
    tree.balance()
    target_indices = np.concatenate(surface.faces)
    source_points = points(template)
    initial = surface.rest @ rt.to_blender @ r + t
    receiver_points = initial.copy()
    uv_error = np.full(len(initial), np.inf)
    for (u, v), index in zip(surface.uv, target_indices):
        hits = tree.find_n((u, v, 0), 12)
        distance = hits[0][2]
        if distance < uv_error[index]:
            candidates = [indices[j] for _, j, dist in hits if dist <= distance + 1e-6]
            best = min(
                candidates,
                key=lambda j: np.linalg.norm(source_points[j] - initial[index]),
            )
            uv_error[index] = distance
            receiver_points[index] = source_points[best]
    if np.max(uv_error) > 0.002:
        raise ValueError(f"Template UV layout mismatch {np.max(uv_error)}")
    receipt["uv_max_error"] = float(uv_error.max())
    np.save(out / "receiver.npy", receiver_points)
    bpy.data.objects.remove(template, do_unlink=True)
    donor_path = Path(
        json.loads((root / "input/export.json").read_text())["candidates"]["bare-head"][
            "path"
        ]
    )
    load_asset(donor_path)
    (donor,) = bpy.context.selected_objects
    target = _mesh(surface, rt, out)
    coords = surface.rest @ rt.to_blender @ r + t
    target.data.vertices.foreach_set("co", np.asarray(coords, "f4").ravel())
    target.data.update()
    bpy.context.view_layer.update()
    inv = donor.matrix_world.inverted()
    distances = []
    for xyz in coords:
        hit, point, _, _ = donor.closest_point_on_mesh(inv @ Vector(xyz))
        distances.append(
            (donor.matrix_world @ point - Vector(xyz)).length if hit else np.nan
        )
    distances = np.array(distances)
    # Crown-to-menton exterior only for projection reach; exclude inner-mouth and cropped neck.
    facial = (coords[:, 2] >= 0) & (coords[:, 0] > 0)
    reach = float(np.nanpercentile(distances[facial], 99))
    receipt.update(
        rotation=r.tolist(),
        translation=t.tolist(),
        reach_m=reach,
        surface_median_mm=float(1000 * np.median(distances[facial])),
        surface_p95_mm=float(1000 * np.percentile(distances[facial], 95)),
    )
    (out / "registration.json").write_text(json.dumps(receipt, indent=2))
    print(receipt, flush=True)
    target.data.vertices.foreach_set("co", receiver_points.astype("f4").ravel())
    target.data.update()
    bpy.context.view_layer.update()
    bake_skin(donor, target, out, reach_m=reach)


def match_iris(root):
    """Match iris stroma color to the registered scan while retaining DCC sclera and pupil."""
    from PIL import Image

    root = Path(root)
    (dcc,) = (root / "ue-dcc-export").glob("*/Maps/Eyes_Color.png")
    native = np.array(Image.open(dcc).convert("RGB"))
    h, w = native.shape[:2]
    y, x = np.mgrid[:h, :w]
    radius = np.hypot((x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5)
    stroma = (radius > 0.065) & (radius < 0.125)
    mask = np.clip((0.162 - radius) / 0.018, 0, 1) * np.clip(
        (radius - 0.039) / 0.012, 0, 1
    )
    for role, side in (("eyeLeft", "L"), ("eyeRight", "R")):
        donor = np.asarray(
            Image.open(root / f"input/textures/eye-{side}.png").convert("RGB")
        )
        h, w = donor.shape[:2]
        # The lower two lateral iris patches in the registered scan avoid the
        # lid occlusion above, the central pupil, and the catchlight.
        patches = np.concatenate(
            [
                donor[int(0.51 * h) : int(0.55 * h), int(a * w) : int(b * w)].reshape(
                    -1, 3
                )
                for a, b in ((0.39, 0.43), (0.56, 0.60))
            ]
        )
        gain = np.median(patches, axis=0) / np.maximum(
            1, np.median(native[stroma], axis=0)
        )
        mixed = native * (1 + mask[..., None] * (gain - 1))
        Image.fromarray(np.uint8(np.clip(mixed, 0, 255))).save(
            root / "lookdev" / (role + ".png")
        )
