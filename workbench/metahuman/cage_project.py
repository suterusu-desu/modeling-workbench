"""Bake a registered donor head onto an exported DNA skin mesh's native UV layout."""

import json
from pathlib import Path

import numpy as np


def bake_skin(
    source,
    target,
    output,
    *,
    reach_m,
    size=4096,
    surface_maps=False,
    mask_only=False,
    direct=False,
):
    """Run on disposable, co-registered static meshes in meter world space.

    The caller supplies the measured projection reach. Occluded anatomy needs
    inspection against the donor after baking and before replacing the DCC maps.
    """
    import bpy

    from ..face_fit import activate

    if source == target or not 0 < reach_m or not target.data.uv_layers.active:
        raise ValueError(
            "Specify separate registered meshes, a UV map and positive projection reach"
        )
    if not source.data.materials or size <= 0:
        raise ValueError("A textured donor and positive image size are required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    temporary = bpy.data.materials.new("DNA projection target")
    temporary.use_nodes = True
    # The caller retains its material assignments and any previously exported images.
    receiver = target.copy()
    receiver.data = target.data.copy()
    scene.collection.objects.link(receiver)
    receiver.data.materials.clear()
    receiver.data.materials.append(temporary)
    tree = temporary.node_tree
    destination = tree.nodes.new("ShaderNodeTexImage")
    tree.nodes.active = destination
    originals = list(source.data.materials)
    paths = {}
    try:
        activate(receiver)
        source.select_set(True)
        passes = [
            ("albedo", {"type": "DIFFUSE", "pass_filter": {"COLOR"}}),
            ("normal", {"type": "NORMAL", "normal_space": "TANGENT"}),
        ]
        if surface_maps:
            passes.append(("roughness", {"type": "ROUGHNESS"}))
            if not direct:
                passes.append(("cavity", {"type": "EMIT"}))
        if "Cage hair relief" in source.data.attributes:
            if mask_only:
                passes = []
            passes.append(("scan-hair", {"type": "EMIT"}))
        for key, args in passes:
            if key == "scan-hair":
                for slot in source.material_slots:
                    # The cavity pass already created private material copies.
                    if slot.material in originals:
                        slot.material = slot.material.copy()
                    tree = slot.material.node_tree
                    attribute = tree.nodes.new("ShaderNodeAttribute")
                    attribute.attribute_name = "Cage hair relief"
                    emission = tree.nodes.new("ShaderNodeEmission")
                    tree.links.new(attribute.outputs["Fac"], emission.inputs["Color"])
                    output_node = next(
                        n
                        for n in tree.nodes
                        if n.type == "OUTPUT_MATERIAL" and n.is_active_output
                    )
                    tree.links.new(emission.outputs[0], output_node.inputs["Surface"])
            if key == "cavity":
                bind_micro_occlusion(source, distance=0.0015)
            img = bpy.data.images.new("DNA " + key, size, size, alpha=True)
            try:
                img.colorspace_settings.name = (
                    "sRGB" if key == "albedo" else "Non-Color"
                )
                destination.image = img
                bpy.ops.object.bake(
                    **args,
                    use_selected_to_active=True,
                    cage_extrusion=reach_m,
                    max_ray_distance=2 * reach_m,
                    uv_layer=receiver.data.uv_layers.active.name,
                    use_clear=True,
                    margin=max(2, size // 256),
                )
                path = output / (key + ".png")
                img.file_format = "PNG"
                img.filepath_raw = str(path)
                img.save()
                paths[key] = str(path)
            finally:
                bpy.data.images.remove(img)
    finally:
        if surface_maps:
            for slot, original in zip(source.material_slots, originals, strict=True):
                temporary_source = slot.material
                if temporary_source != original:
                    slot.material = original
                    if temporary_source.users == 0:
                        bpy.data.materials.remove(temporary_source)
        mesh = receiver.data
        bpy.data.objects.remove(receiver, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(temporary)
    return paths


def rigid(a, b):
    ma, mb = a.mean(0), b.mean(0)
    u, _, vh = np.linalg.svd((a - ma).T @ (b - mb))
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    rotation = u @ vh
    return rotation, mb - ma @ rotation


def register(surface, rt, template):
    from ..face_fit import points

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


def prepare(bindings, dna, root, *, solved_template=None, registration_only=False):
    import bpy
    from mathutils import Vector

    from ..blender import load_asset
    from .runtime import Runtime, Surface
    from .smoke import _mesh

    root = Path(root)
    out = root / "lookdev"
    out.mkdir(exist_ok=True)
    rt = Runtime(bindings, dna)
    surface = Surface(rt.reader, rt.reader.getMeshIndicesForLOD(0)[0])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(Path(solved_template) if solved_template else root / "identity-proof/solved-template.fbx")
    (template,) = bpy.context.selected_objects
    r, t, receipt = register(surface, rt, template)
    from mathutils.kdtree import KDTree

    from ..face_fit import points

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
    if registration_only:
        return receipt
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


def bind_micro_occlusion(source, *, distance):
    """Bake short-range cage occlusion on disposable copies of the scan materials."""
    for slot in source.material_slots:
        material = slot.material.copy()
        slot.material = material
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        occlusion = nodes.new("ShaderNodeAmbientOcclusion")
        occlusion.inputs["Distance"].default_value = distance
        occlusion.samples = 24
        occlusion.only_local = True
        emission = nodes.new("ShaderNodeEmission")
        links.new(occlusion.outputs["AO"], emission.inputs["Color"])
        output = next(
            n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
        )
        links.new(emission.outputs[0], output.inputs["Surface"])


def project_canonical(bindings, dna, root, *, mask_only=False, direct=False):
    import bpy
    from mathutils import Matrix
    from ..mesh_io import registered_scan
    from .runtime import Runtime, Surface
    from .smoke import _mesh

    root = Path(root)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    reg = json.loads((root / "lookdev/registration.json").read_text())
    source = registered_scan(
        json.loads((root / "lookdev/source-registration.json").read_text())
    )
    from ..face_fit import points

    if not direct:
        with np.load(root / "observed-cage.npz") as archive:
            if not np.allclose(points(source), archive["source"], atol=2e-6, rtol=0):
                raise ValueError(
                    "Cage vertices differ from the registered grooming source"
                )
            attr = source.data.attributes.new("Cage hair relief", "FLOAT", "POINT")
            relief = np.clip((archive["relief"] - 0.000045) / 0.00023, 0, 1)
            attr.data.foreach_set("value", relief.astype("f4"))
    frame = json.loads((root / "input/export.json").read_text())["frame"]
    source.matrix_world = Matrix(frame) @ source.matrix_world
    rt = Runtime(bindings, dna)
    part = Surface(rt.reader, rt.reader.getMeshIndicesForLOD(0)[0])
    target = _mesh(part, rt, root / "lookdev")
    xyz = part.rest @ rt.to_blender @ np.array(reg["rotation"]) + reg["translation"]
    target.data.vertices.foreach_set("co", xyz.astype("f4").ravel())
    target.data.update()
    bpy.context.view_layer.update()
    paths = bake_skin(
        source,
        target,
        root / "lookdev",
        reach_m=reg["reach_m"],
        surface_maps=True,
        mask_only=mask_only,
        direct=direct,
    )
    if mask_only:
        return
    (root / "lookdev/pbr.json").write_text(
        json.dumps(
            dict(
                maps=paths,
                size=4096,
                **(
                    {"transfer": "direct-cage"}
                    if direct
                    else {
                        "cavity_source": "Local scan geometry ambient occlusion",
                        "cavity_radius_m": 0.0015,
                    }
                ),
            ),
            indent=2,
        )
    )
