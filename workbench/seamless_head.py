"""Register and bake the complete ICT Light skin in one continuous quad surface."""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import face_fit
from .blender import load_asset


def registered_scan(guide):
    before = set(bpy.context.scene.objects)
    load_asset(Path(guide["path"]))
    imported = set(bpy.context.scene.objects) - before
    original = next(o for o in imported if o.type == "MESH" and o.name == guide["mesh"])
    world = (
        Matrix.Translation(Vector(guide["translation"]))
        @ Matrix.Scale(float(guide["scale"]), 4)
        @ original.matrix_world
    )
    original.parent = None
    original.matrix_world = world
    for obj in imported - {original}:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()
    return original


def wrap(data, pos, scale, scan, options, out, landmarks):
    """Keep a single neutral for both UV tiles, including their coincident vertices."""
    basis = data["basis"].astype(float)
    faces = data["corners"][: data["skin_faces"] * 4].reshape(-1, 4)
    unique, inv = np.unique(basis, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    representatives = np.full(len(unique), -1)
    representatives[inv[faces.ravel()]] = faces.ravel()
    used = np.flatnonzero(representatives >= 0)
    registered = pos[representatives[used]].copy()
    reference = unique[used]
    low = float(options["collar_floor"])
    width = float(options["collar_radius"])
    center = np.asarray(options["collar_center"], dtype=float)
    local = scan.matrix_world.inverted()
    matrix = scan.matrix_world
    tree = BVHTree.FromObject(scan, bpy.context.evaluated_depsgraph_get())
    shifts = np.zeros_like(registered)
    anchors = basis[data["landmarks"]]
    protect = np.minimum(
        np.linalg.norm(reference[:, None] - anchors[None, 36:48], axis=2).min(1),
        np.linalg.norm(reference[:, None] - anchors[None, 48:68], axis=2).min(1),
    )
    for i, (p, ref) in enumerate(zip(registered, reference, strict=True)):
        nearest = tree.find_nearest(local @ Vector(p))[0]
        if nearest is None:
            continue
        delta = np.array(matrix @ nearest) - p
        # The eye sockets and inner lips remain on the articulated template.
        influence = np.clip((protect[i] - 0.003) / 0.012, 0, 1)
        if ref[2] < -0.076:
            influence *= np.clip((ref[2] + 0.115) / 0.039, 0, 1)
        shifts[i] = (
            delta * influence * min(1, 0.024 * scale / max(1e-9, np.linalg.norm(delta)))
        )
    # Regularise displacement over the actual quad adjacency, while preserving openings.
    ids = np.full(len(unique), -1)
    ids[used] = np.arange(len(used))
    indices = ids[inv[faces]]
    a, b = indices.ravel(), np.roll(indices, -1, axis=1).ravel()
    degree = np.bincount(a, minlength=len(used)).clip(1)
    for _ in range(4):
        average = np.stack(
            [
                np.bincount(a, weights=shifts[b, k], minlength=len(used)) / degree
                for k in range(3)
            ],
            axis=1,
        )
        shifts = 0.55 * shifts + 0.45 * average
    registered += shifts
    # Tuck the shoulder end of the ICT neck into the measured opening. The template's
    # original sloping shoulder boundary stays entirely below the collar.
    t = np.clip((-0.076 - reference[:, 2]) / 0.057, 0, 1)
    t = t * t * (3 - 2 * t)
    radial = registered[:, :2] - center
    rho = np.linalg.norm(radial, axis=1)
    inner = center + radial * (np.minimum(rho, width) / np.maximum(rho, 1e-9))[:, None]
    registered[:, :2] += t[:, None] * (inner - registered[:, :2])
    registered[:, 2] += t * (
        low + (reference[:, 2] + 0.134) * 0.16 * scale - registered[:, 2]
    )
    lateral = registered[:, :2] - center
    length = np.linalg.norm(lateral, axis=1).clip(1.0e-9)
    front_to_back = 0.5 + 0.5 * lateral[:, 1] / length
    collar = options.get("collar_front", low + 0.012) + front_to_back * options.get(
        "collar_rise", 0.017
    )
    tuck = np.clip((collar + 0.006 - registered[:, 2]) / 0.010, 0, 1)
    tuck *= reference[:, 2] < -0.070
    taper = np.minimum(1, width / length)
    registered[:, :2] = center + lateral * (1 + tuck * (taper - 1))[:, None]
    import json
    import os
    import subprocess

    cage = out / "master-cage"
    cage.mkdir(exist_ok=True)
    if not options.get("master_sha256"):
        raise ValueError("Whole-head authoring requires the accepted master_sha256")
    guide = options["source_skin"]
    (cage / "master.json").write_text(
        json.dumps(
            {
                "guide": guide,
                **({"surface_target": options["surface_target"]} if "surface_target" in options else {}),
                "sha256": options["master_sha256"],
                "apertures": options.get("apertures", {}),
                "ear_charts": options.get("ear_charts", {}),
                "beard_fringe": bool(
                    options.get("beard_fringe", options.get("beard", False))
                ),
            }
        )
    )
    target = np.array(
        [matrix @ tree.find_nearest(local @ Vector(p))[0] for p in registered]
    )
    # The hidden terminal neck remains inside the measured collar.
    target[reference[:, 2] < -0.095] = registered[reference[:, 2] < -0.095]
    np.savez(
        cage / "seed.npz",
        rest=reference,
        start=registered,
        quads=indices,
        closest=target,
        landmarks=landmarks,
        landmark_rest=basis[data["landmarks"]],
        corner_uv=data["uv"][data["texcoords"][: faces.size]].reshape(-1, 4, 2),
        subdivision_level=1,
    )
    full_bake = int(options.get("texture_size", 4096)) == 4096
    checkpoint = options.get("reviewed_cage" if full_bake else "diagnostic_checkpoint")
    if full_bake or checkpoint:
        from .skin_gate import require_geometry
        import hashlib, shutil

        def digest(path):
            with Path(path).open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        if not checkpoint:
            raise ValueError("A passing diagnostic cage is required for the 4K bake")
        previous = Path(checkpoint)
        prior = previous / "master-cage"
        if full_bake:
            review = json.loads((previous / "overlay/measurement.json").read_text())
            require_geometry(review)
            approval = json.loads((previous / "overlay/visual-review.json").read_text())

            if (
                approval.get("status") != "accepted"
                or approval.get("defects") != []
                or approval.get("measurement_sha256")
                != digest(previous / "overlay/measurement.json")
            ):
                raise ValueError("Diagnostic portrait still needs a 1:1 visual pass")
            for path, key in (
                (Path(guide["path"]), "master_sha256"),
                (prior / "fitted.npy", "fitted_sha256"),
                (prior / "seed.npz", "seed_sha256"),
                (prior / "skin-target.npy", "filtered_target_sha256"),
                (previous / "seamless.blend", "native_fitted_scene"),
            ):
                with path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != review[key]:
                        raise ValueError("Approved diagnostic cage evidence changed")
        else:
            # Resume an interrupted diagnostic bake only when its receiver
            # records the exact previously realized surface and input master.
            stamp = json.loads((prior / "constraints.json").read_text())
            if stamp["master_sha256"] != digest(guide["path"]) or stamp[
                "filtered_target_sha256"
            ] != digest(prior / "skin-target.npy"):
                raise ValueError("Diagnostic source has changed")
            with (
                np.load(prior / "seed.npz") as seed,
                np.load(previous / "skin-maps/receiver.npz") as receiver,
            ):
                expected = np.load(prior / "fitted.npy")[seed["quads"].ravel()]
                if not np.allclose(receiver["pos"], expected, atol=1e-7, rtol=0):
                    raise ValueError("Diagnostic receiver differs from saved fit")
        if json.loads((prior / "master.json").read_text()) != json.loads(
            (cage / "master.json").read_text()
        ):
            raise ValueError("Different guide registration for the 4K bake")
        with (
            np.load(prior / "seed.npz") as old_seed,
            np.load(cage / "seed.npz") as current_seed,
        ):
            if set(old_seed.files) != set(current_seed.files) or any(
                not np.array_equal(old_seed[k], current_seed[k]) for k in old_seed.files
            ):
                raise ValueError(
                    "Neutral topology, landmarks or initialization changed"
                )
        for name in (
            "fitted.npy",
            "skin-target.npy",
            "constraints.json",
            "contact.json",
            "section-locks.npz",
        ):
            shutil.copyfile(prior / name, cage / name)
        if options.get("surface_target") == "raw":
            shutil.copyfile(prior / "exterior-quads.npy", cage / "exterior-quads.npy")
        if (prior / "pre-orbital.npy").is_file():
            shutil.copyfile(prior / "pre-orbital.npy", cage / "pre-orbital.npy")
        registered = np.load(cage / "fitted.npy")
    else:
        subprocess.run(
            [os.environ["MODELING_HOST_PYTHON"], "-m", "workbench.cage_fit", str(cage)],
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
            timeout=500,
        )
        registered = np.load(cage / "fitted.npy")
        if options.get("collar_mesh"):
            cloth = bpy.data.objects[options["collar_mesh"]]
            rim = face_fit.points(cloth)
            dx = rim[:, :2] - center
            angle = np.arctan2(dx[:, 1], dx[:, 0])
            radius = np.linalg.norm(dx, axis=1)
            bands = np.linspace(-np.pi, np.pi, 73)[:-1]
            rim_z, rim_r = [], []
            for theta in bands:
                selected = np.abs(np.angle(np.exp(1j * (angle - theta)))) < np.pi / 13
                selected &= radius < width * 2
                if not selected.any():
                    raise ValueError(
                        "Collar circumference has an unsupported angular sector"
                    )
                top = rim[selected, 2].max()
                rim_z.append(top)
                rim_r.append(
                    np.quantile(radius[selected & (rim[:, 2] > top - 0.005)], 0.85)
                )
            delta = registered[:, :2] - center
            theta = np.arctan2(delta[:, 1], delta[:, 0])
            top = np.interp(theta, bands, rim_z, period=2 * np.pi)
            wall = np.interp(theta, bands, rim_r, period=2 * np.pi)
            length = np.linalg.norm(delta, axis=1).clip(1e-9)
            admit = np.clip((top + 0.007 - registered[:, 2]) / 0.006, 0, 1)
            # The front of the chin may be lower than the back of a raised collar.
            # Restrict clearance to actual neck material and cap radial corrections.
            admit *= np.clip((-0.083 - reference[:, 2]) / 0.012, 0, 1)
            admit *= np.clip((reference[:, 1] + 0.084) / 0.020, 0, 1)
            inward = np.clip(length - (wall - 0.0010), 0, 0.0045)
            registered[:, :2] -= delta * (admit * inward / length)[:, None]
            np.save(cage / "fitted.npy", registered)
        from .contact_fit import fit_without_crossings, advance, contacts

        # The open reference is used only to establish a disjoint embedding: the
        # final position is driven by each character's traced neutral lip contours.
        dense_begin = len(data["basis"]) - len(data["open_reference"])
        open_reference = data["open_reference"][representatives[used] - dense_begin]
        feasible, log = fit_without_crossings(open_reference, registered, indices)
        np.save(cage / "contact-start.npy", feasible)
        subprocess.run(
            [
                os.environ["MODELING_HOST_PYTHON"],
                "-m",
                "workbench.exterior_fit",
                str(cage),
            ],
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
            timeout=420,
        )
        registered = advance(feasible, np.load(cage / "exterior-target.npy"), indices)
        np.save(cage / "fitted.npy", registered)
        subprocess.run(
            [
                os.environ["MODELING_HOST_PYTHON"],
                "-m",
                "workbench.exterior_fit",
                str(cage),
                "--refine",
            ],
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
            timeout=180,
        )
        registered = advance(registered, np.load(cage / "relief-target.npy"), indices)
        np.save(cage / "fitted.npy", registered)
        (cage / "contact.json").write_text(json.dumps(log, indent=2))

    log = json.loads((cage / "contact.json").read_text())
    lid_strength = float(options.get("lid_chart_strength", 1.0))
    changed = (
        log.get("orbital_chart") and log.get("lid_chart_strength", 1.0) != lid_strength
    )
    if not full_bake and (not log.get("orbital_chart") or changed):
        if changed:
            before = cage / "pre-orbital.npy"
            if not before.is_file():
                raise ValueError(
                    "This checkpoint predates the saved pre-orbital surface. Use its parent diagnostic."
                )
            registered = np.load(before)
            np.save(cage / "fitted.npy", registered)
        else:
            np.save(cage / "pre-orbital.npy", registered)
        from .contact_fit import advance, contacts

        subprocess.run(
            [
                os.environ["MODELING_HOST_PYTHON"],
                "-m",
                "workbench.exterior_fit",
                str(cage),
                "--orbits",
                str(lid_strength),
            ],
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
            timeout=120,
        )
        registered = advance(registered, np.load(cage / "orbital-target.npy"), indices)
        log["final_intersecting_vertices"] = len(contacts(registered, indices))
        if log["final_intersecting_vertices"]:
            raise ValueError("Cage contains crossing skin sheets")
        log["orbital_chart"] = True
        log["lid_chart_strength"] = lid_strength
        (cage / "contact.json").write_text(json.dumps(log, indent=2))
        np.save(cage / "fitted.npy", registered)
    pos = pos.copy()
    # Identical positions on both ICT UV tiles receive exactly the same adjustment.
    keep = ids[inv] >= 0
    pos[keep] = registered[ids[inv[keep]]]
    # Anchor dentition and mouth bag in their own rigid anatomical frame.
    # Deep oral vertices have no support for extrapolating a facial RBF.
    sizes = data["sizes"]
    offsets = np.r_[0, np.cumsum(sizes)]
    mouth = np.unique(
        np.concatenate(
            [
                data["corners"][
                    offsets[a + data["skin_faces"] - 11144] : offsets[
                        b + data["skin_faces"] - 11144
                    ]
                ]
                for a, b in ((11144, 13226), (14034, 21496))
            ]
        )
    )
    inner = mouth[~keep[mouth]]
    ref_lips = basis[data["landmarks"][[48, 54]]]
    dst_lips = np.asarray(landmarks)[[48, 54]]
    mouth_scale = np.linalg.norm(dst_lips[1] - dst_lips[0]) / np.linalg.norm(
        ref_lips[1] - ref_lips[0]
    )
    pos[inner] = (basis[inner] - ref_lips.mean(0)) * mouth_scale + dst_lips.mean(0)
    # The posterior side of the neutral skin encloses all upper gums and teeth.
    # Keep the lip seam and lower mouth opening available for articulation.
    start_y = registered[:, 1].min() - 0.03
    for i in inner:
        if pos[i, 2] > dst_lips[:, 2].max() + 0.004 * mouth_scale:
            x, y, z = pos[i]
            hit = tree.ray_cast(
                local @ Vector((x, start_y, z)), local.to_3x3() @ Vector((0, 1, 0))
            )[0]
            if hit is not None:
                pos[i, 1] = max(y, (matrix @ hit).y + 0.003 * mouth_scale)
    return pos


def bake(skin, data, ids, pos, options, out, source_material=None):
    """Bake all maps by sampling the source triangles at each receiver texel."""
    import json
    import os
    import subprocess

    folder = out / "skin-maps"
    folder.mkdir(exist_ok=True)
    size = int(options.get("texture_size", 4096))
    if size not in (256, 512, 1024, 2048, 4096):
        raise ValueError("Unsupported bake resolution")
    mesh = skin.data
    uv = mesh.uv_layers.active
    coords = data["uv"][data["texcoords"][: data["skin_faces"] * 4]].copy()
    second = coords[:, 0] >= 1
    coords[:, 0] = np.where(
        second, 0.73 + (coords[:, 0] - 1) * 0.27, coords[:, 0] * 0.73
    )
    uv.uv.foreach_set("vector", coords.astype("f4").ravel())
    mesh.calc_tangents(uvmap=uv.name)
    mesh.calc_loop_triangles()
    corners = np.array([loop.vertex_index for loop in mesh.loops])
    tri = np.array([t.loops[:] for t in mesh.loop_triangles], dtype="i4")
    lm = data["landmarks"]
    np.savez(
        folder / "receiver.npz",
        pos=face_fit.points(skin)[corners].astype("f4"),
        uv=coords,
        tri=tri,
        normal=np.array([n.vector[:] for n in mesh.corner_normals], dtype="f4"),
        tangent=np.array([l.tangent[:] for l in mesh.loops], dtype="f4"),
        sign=np.array([l.bitangent_sign for l in mesh.loops], dtype="f4"),
        canonical=data["basis"][ids[corners]],
        eye_rims=pos[lm[36:48]].reshape(2, 6, 3),
    )
    (folder / "scan.json").write_text(
        json.dumps(
            dict(
                guide=options["source_skin"],
                source_pbr=options.get("source_pbr", False),
                visible_source=options.get("visible_source", False),
                size=size,
                apertures=options.get("apertures", {}),
            ),
            indent=2,
        )
    )
    subprocess.run(
        [
            os.environ["MODELING_HOST_PYTHON"],
            "-m",
            "workbench.skin_transfer",
            str(folder),
        ],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
        timeout=650,
    )
    if options.get("source_pbr"):
        from .materials import bind_transferred_pbr

        return bind_transferred_pbr(skin, source_material, folder)
    mat = skin.data.materials[0]
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    maps = {}
    for kind, name, socket in (
        ("DIFFUSE", "albedo", "Base Color"),
        ("NORMAL", "normal", "Normal"),
        ("ROUGHNESS", "roughness", "Roughness"),
    ):
        im = bpy.data.images.load(str(folder / (name + ".png")))
        im.colorspace_settings.name = "sRGB" if kind == "DIFFUSE" else "Non-Color"
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = im
        maps[kind] = im.name
        value = tex.outputs["Color"]
        if kind == "NORMAL":
            normal = tree.nodes.new("ShaderNodeNormalMap")
            normal.inputs["Strength"].default_value = 0.45
            tree.links.new(value, normal.inputs["Color"])
            value = normal.outputs["Normal"]
        tree.links.new(value, shader.inputs[socket])
        im.pack()
    polish_maps(skin, data, maps, size, options.get("beard", False))
    return maps


def wet_margins(skin, eyes):
    """Put the tear film on the rolled lower lid itself, with its existing skin UVs."""
    from collections import Counter, defaultdict

    xyz = face_fit.points(skin)
    polygons = skin.data.polygons
    counts = Counter(edge for poly in polygons for edge in poly.edge_keys)
    adjacent = defaultdict(list)
    for (a, b), n in counts.items():
        if n == 1:
            adjacent[a].append(b)
            adjacent[b].append(a)
    pending = set(adjacent)
    loops = []
    while pending:
        path = [min(pending)]
        while True:
            candidates = [
                v for v in adjacent[path[-1]] if len(path) == 1 or v != path[-2]
            ]
            vertex = candidates[0]
            if vertex == path[0]:
                break
            path.append(vertex)
        pending.difference_update(path)
        loops.append(np.asarray(path))
    wet = skin.data.materials[0].copy()
    wet.name = "Wet lower lid margin"
    principled = next(n for n in wet.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    principled.inputs["Coat Weight"].default_value = 0.75
    principled.inputs["Coat Roughness"].default_value = 0.09
    skin.data.materials.append(wet)
    from .face_native import material

    lash = material("Upper lash root", (0.031, 0.019, 0.014), 0.52)
    skin.data.materials.append(lash)
    edges = set()
    upper_edges = set()
    for center, _, _ in eyes.values():
        loop = min(loops, key=lambda v: np.linalg.norm(xyz[v].mean(0) - center))
        loop = np.roll(loop, -np.argmin(xyz[loop, 0]))
        split = np.argmax(xyz[loop, 0])
        lower = min(
            (loop[: split + 1], np.r_[loop[0], loop[: split - 1 : -1]]),
            key=lambda v: xyz[v, 2].mean(),
        )
        edges.update(tuple(sorted(pair)) for pair in zip(lower[:-1], lower[1:]))
        upper_edges.update(
            tuple(sorted(pair))
            for pair in zip(loop, np.roll(loop, -1))
            if tuple(sorted(pair)) not in edges
        )
    for polygon in polygons:
        if any(edge in edges for edge in polygon.edge_keys):
            polygon.material_index = len(skin.data.materials) - 2
        elif any(edge in upper_edges for edge in polygon.edge_keys):
            polygon.material_index = len(skin.data.materials) - 1


def polish_maps(skin, data, maps, size, beard):
    """Damp scan relief in the brow/beard and adjust lip roughness in the baked atlas."""
    corners = data["corners"][: data["skin_faces"] * 4].reshape(-1, 4)
    p = data["basis"].astype(float)
    x, y, z = p.T
    lm = p[data["landmarks"]]

    def region(indices, radii):
        delta = (p[:, None] - lm[None, indices]) / np.asarray(radii)
        d = np.sqrt(np.sum(delta * delta, axis=2)).min(1)
        s = np.clip(1 - d, 0, 1)
        return s * s * (3 - 2 * s)

    brow = region(np.arange(17, 27), (0.014, 0.019, 0.009))
    lips = region(np.arange(48, 68), (0.008, 0.011, 0.005))
    damp = 0.72 * brow
    if beard:
        lower = np.clip((lm[33, 2] - 0.004 - z) / 0.025, 0, 1)
        jaw = np.clip((z + 0.103) / 0.018, 0, 1) * np.clip((-0.005 - y) / 0.032, 0, 1)
        damp = np.maximum(damp, 0.70 * lower * jaw * (1 - lips))
    attributes = np.column_stack((damp, lips)).astype("f4")
    uv = np.empty(len(skin.data.loops) * 2, "f4")
    skin.data.uv_layers.active.uv.foreach_get("vector", uv)
    coords = uv.reshape(-1, 4, 2) * size - 0.5
    out = np.zeros((size, size, 2), "f4")
    for quad, xy in zip(corners, coords, strict=True):
        if not np.any(attributes[quad] > 0.001):
            continue
        for tri in ((0, 1, 2), (0, 2, 3)):
            ids = list(tri)
            a, b, c = xy[ids]
            d1, d2 = b - a, c - a
            det = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(det) < 1.0e-7:
                continue
            low = np.maximum(np.floor(xy[ids].min(0)).astype(int), 0)
            high = np.minimum(np.ceil(xy[ids].max(0)).astype(int) + 1, size)
            if np.any(high <= low):
                continue
            yy, xx = np.ogrid[low[1] : high[1], low[0] : high[0]]
            u = ((xx - a[0]) * d2[1] - (yy - a[1]) * d2[0]) / det
            v = ((yy - a[1]) * d1[0] - (xx - a[0]) * d1[1]) / det
            mask = (u >= 0) & (v >= 0) & (u + v <= 1)
            values = attributes[quad[ids]]
            interp = (
                values[0]
                + u[..., None] * (values[1] - values[0])
                + v[..., None] * (values[2] - values[0])
            )
            tile = out[low[1] : high[1], low[0] : high[0]]
            tile[mask] = interp[mask]
    for key in ("NORMAL", "ROUGHNESS"):
        im = bpy.data.images[maps[key]]
        pixels = np.empty((size, size, 4), "f4")
        im.pixels.foreach_get(pixels.ravel())
        if key == "NORMAL":
            vec = pixels[:, :, :3] * 2 - 1
            sel = out[:, :, 0] > 0.001
            active = vec[sel]
            active[:, :2] *= 1 - out[:, :, 0][sel, None]
            active /= np.maximum(np.linalg.norm(active, axis=1)[:, None], 1e-6)
            pixels[:, :, :3][sel] = (active + 1) * 0.5
        else:
            pixels[:, :, :3] *= 1 - 0.26 * out[:, :, 1, None]
        im.pixels.foreach_set(pixels.ravel())
        im.update()
        im.pack()


def iris_material(mesh, vertices, radius, material, iris_tone, center, upper_lid=None):
    """Pack a polar iris texture so the sclera and iris retain their own surfaces."""
    side = 384
    y, x = np.mgrid[:side, :side]
    x = (x + 0.5 - side / 2) / (side / 2)
    y = (y + 0.5 - side / 2) / (side / 2)
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    fibers = 0.5 + 0.5 * np.sin(117 * a + 3 * np.sin(5 * a) + 8 * r) * np.sin(
        73 * a - 6 * r
    )
    spokes = 0.5 + 0.5 * np.sin(213 * a + np.sin(15 * a) + np.cos(9 * r))
    collarette = 0.47 + 0.025 * np.sin(29 * a + np.sin(6 * a))
    crypt = np.exp(-(((r - collarette) / 0.047) ** 2)) * (
        0.4 + 0.6 * np.cos(41 * a + 3 * r) ** 2
    )
    fibers *= 0.65 + 0.35 * np.cos(28 * a + 6 * r + np.sin(4 * a)) ** 2
    ring = np.clip((1 - r) / 0.16, 0, 1) * np.clip((r - 0.27) / 0.14, 0, 1)
    limbus = 0.17 + 0.83 * np.clip((1 - r) / 0.095, 0, 1)
    value = (0.38 + 0.38 * fibers + 0.24 * spokes) * (0.66 + 0.34 * ring) * limbus

    def lid_transmission(extent):
        if upper_lid is None:
            return 1.0
        line = np.asarray(upper_lid)
        height = np.interp(center[0] + x * extent, line[:, 0], line[:, 1])
        clearance = (height - center[2] - y * extent) / radius
        t = np.clip((clearance + 0.08) / 0.38, 0, 1)
        return 0.16 + 0.84 * t * t * (3 - 2 * t)

    # Resolve pigment bundles at the projected 40--50 px iris diameter.
    # Finer filaments supply the second scale in a closer portrait.
    rng = np.random.default_rng(332 if iris_tone == "hazel" else 701)

    def sector_noise(angle, count):
        samples = rng.uniform(-1, 1, count)
        phase = np.mod(angle / (2 * np.pi), 1) * count
        k = phase.astype(int)
        f = phase - k
        blend = f * f * (3 - 2 * f)
        return samples[k] * (1 - blend) + samples[(k + 1) % count] * blend

    # Collagen bundles branch outward from an irregular collarette. Their
    # widths and directions vary at scales resolved by the native portrait.
    direction = (
        a + 0.044 * sector_noise(a, 11) * (1 - r) + 0.016 * np.sin(4 * r + 5 * a)
    )
    stroma = sector_noise(direction, 39) + 0.60 * sector_noise(
        direction + 0.032 * r, 81
    )
    clouds = sector_noise(a + 0.22 * r, 12)
    value *= np.clip(0.88 + 0.33 * stroma + 0.20 * clouds, 0.30, 1.65) * (
        1 - 0.5 * crypt
    )
    value *= lid_transmission(radius * 11.5 / 24)
    value *= 0.77 + 0.23 * np.sin(18 * a + 0.8 * np.sin(4 * a) + 3 * r) ** 2
    color = np.ones((side, side, 4), dtype="f4")
    pigment = np.array(
        [0.072, 0.055, 0.027] if iris_tone == "hazel" else [0.052, 0.020, 0.009]
    )
    color[:, :, :3] = 1.055 * (value[:, :, None] * pigment) ** (1 / 2.4) - 0.055
    im = bpy.data.images.new("Brown iris fibers", side, side, alpha=False)
    im.pixels.foreach_set(color.ravel())
    im.pack()
    tree = material.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = im
    tex.extension = "EXTEND"
    tree.links.new(
        tex.outputs["Color"], tree.nodes.get("Principled BSDF").inputs["Base Color"]
    )
    uv = mesh.uv_layers.new(name="Iris")
    xyz = np.asarray(vertices)
    atlas = 0.5 + 0.5 * xyz[:, [0, 2]] / (radius * (11.5 / 24))
    uv.uv.foreach_set(
        "vector", atlas[[l.vertex_index for l in mesh.loops]].astype("f4").ravel()
    )

    uv_node = tree.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = uv.name
    tree.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
    for mat in mesh.materials:
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Specular IOR Level"].default_value = 0.10
    if upper_lid is not None:
        sclera = mesh.materials[0]
        nodes = sclera.node_tree
        globe_uv = mesh.uv_layers.new(name="Scleral surface")
        atlas = 0.5 + 0.5 * xyz[:, [0, 2]] / radius
        globe_uv.uv.foreach_set(
            "vector", atlas[[l.vertex_index for l in mesh.loops]].astype("f4").ravel()
        )
        shadow = lid_transmission(radius)
        # Carry the limbus across the material boundary and warm the medial
        # corner. The upper-lid falloff follows the measured aperture.
        limbal = np.clip((r - 11.5 / 24) / 0.092, 0, 1)
        limbal = limbal * limbal * (3 - 2 * limbal)
        corner = np.exp(
            -(((x + np.sign(np.mean(np.asarray(upper_lid)[:, 0])) * 0.90) / 0.30) ** 2)
            - (y / 0.26) ** 2
        )
        shade = (
            np.array([0.36, 0.305, 0.265]) * (1 - corner[:, :, None])
            + np.array([0.49, 0.23, 0.19]) * corner[:, :, None]
        )
        shade = shade * limbal[:, :, None] + pigment * 0.13 * (1 - limbal[:, :, None])
        # Faint branching vessels fade into the warm limbus. Keep the central
        # sclera clearer than the medial and lateral conjunctiva.
        medial = -np.sign(center[0]) * x
        veins = np.zeros_like(x)
        for k in range(13):
            extent = rng.uniform(0.52, 0.88)
            height = rng.uniform(-0.58, 0.58)
            slope = rng.uniform(-0.32, 0.32)
            t = np.clip((abs(x) - extent) / (0.99 - extent), 0, 1)
            course = height + slope * (1 - abs(x)) + 0.032 * np.sin(12 * abs(x) + k)
            veins = np.maximum(
                veins, t * np.exp(-(((y - course) / (0.004 + 0.004 * t)) ** 2))
            )
        shade *= (1 - 0.13 * np.clip(r, 0, 1) ** 2)[:, :, None]
        shade[:, :, 1:] *= 1 - 0.13 * veins[:, :, None]
        shade[:, :, 1:] *= 1 - 0.08 * np.clip(medial, 0, 1)[:, :, None]
        shade *= shadow[:, :, None]
        color[:, :, :3] = 1.055 * shade ** (1 / 2.4) - 0.055
        shell = bpy.data.images.new(
            "Sclera and superior lid occlusion", side, side, alpha=False
        )
        shell.pixels.foreach_set(color.ravel())
        shell.pack()
        tex = nodes.nodes.new("ShaderNodeTexImage")
        tex.image = shell
        tex.extension = "EXTEND"
        coord = nodes.nodes.new("ShaderNodeUVMap")
        coord.uv_map = globe_uv.name
        nodes.links.new(coord.outputs["UV"], tex.inputs["Vector"])
        nodes.links.new(
            tex.outputs["Color"],
            nodes.nodes.get("Principled BSDF").inputs["Base Color"],
        )


def fit_hair(obj, scan, pos, landmarks, scale, taper=False, ear_charts=None):
    """Seat the lower temporal locks on skin while retaining the crown silhouette."""
    xyz = face_fit.points(obj)
    eye = pos[landmarks[36:48]].mean(axis=0)
    ear = pos[landmarks[[0, 16]]].mean(axis=0)
    height = 0.22 * scale
    side = np.abs(xyz[:, 0] - eye[0]) / height
    down = (eye[2] - xyz[:, 2]) / height
    # Jaw landmark 0/16 can sit centimetres in front of the sideburn.
    # Bound the brush by the traced pinna on its own side of the head.
    ear_front = np.full(len(xyz), ear[1])
    traced = {}
    if taper and ear_charts:
        for key, sign in (("L", 1), ("R", -1)):
            if key in ear_charts:
                contour = np.asarray(ear_charts[key])[:, 1, :]
                front = contour[:, 0].min()
                bottom, top = contour[:, 1].min(), contour[:, 1].max()
                traced[sign] = (front, bottom, top)
                ear_front[sign * (xyz[:, 0] - eye[0]) > 0] = front
    forward = (ear_front - xyz[:, 1]) / height

    def ramp(x):
        v = np.clip(x, 0, 1)
        return v * v * (3 - 2 * v)

    influence = (
        ramp((side - 0.24) / 0.09)
        * ramp((down + 0.06) / 0.12)
        * ramp((0.36 - down) / 0.09)
        * ramp((forward + 0.095) / 0.07)
        * ramp((0.31 - forward) / 0.11)
    )
    unique, inv = np.unique(xyz, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    edges = np.empty(len(obj.data.edges) * 2, np.int32)
    obj.data.edges.foreach_get("vertices", edges)
    edges = inv[edges.reshape(-1, 2)]
    a, b = np.concatenate((edges, edges[:, ::-1])).T
    degree = np.bincount(a, minlength=len(unique)).clip(1)
    um = np.zeros(len(unique))
    np.maximum.at(um, inv, influence)
    smoothed = unique.copy()
    tip = np.zeros(len(unique))
    if taper:
        for sign in (-1, 1):
            local = (sign * (unique[:, 0] - eye[0]) > 0) & (um > 0.32)
            if not local.any():
                continue
            lo, hi = np.quantile(unique[local, 2], [0.02, 0.48])
            if sign in traced:
                front, bottom, top = traced[sign]
                span = top - bottom
                lo, hi = bottom + 0.16 * span, bottom + 0.70 * span
                median_y = front - 0.37 * span
            else:
                median_y = np.median(unique[local & (unique[:, 2] < hi), 1])
            tip[local] = ramp((hi - unique[local, 2]) / max(hi - lo, 1e-7)) * um[local]
            smoothed[local, 1] += 0.77 * tip[local] * (median_y - unique[local, 1])
    for _ in range(3):
        near = np.column_stack(
            [
                np.bincount(a, weights=smoothed[b, k], minlength=len(unique)) / degree
                for k in range(3)
            ]
        )
        smoothed += 0.38 * um[:, None] * (near - smoothed)
    tree = BVHTree.FromObject(scan, bpy.context.evaluated_depsgraph_get())
    matrix = scan.matrix_world
    local = matrix.inverted()
    nr = matrix.to_3x3().inverted().transposed()
    for i in np.flatnonzero(um > 0.001):
        point, normal, _, _ = tree.find_nearest(local @ Vector(smoothed[i]))
        if point is None:
            continue
        native = np.array(matrix @ point)
        outward = np.array((nr @ normal).normalized())
        distance = np.linalg.norm(native - smoothed[i])
        if distance < 0.095 * height:
            smoothed[i] += (um[i] * 0.70 + 0.27 * tip[i]) * (
                native + outward * (0.0035 - 0.003 * tip[i]) * height - smoothed[i]
            )
    local = np.asarray(obj.matrix_world.inverted())
    coords = smoothed[inv] @ local[:3, :3].T + local[:3, 3]
    obj.data.vertices.foreach_set("co", coords.astype("f4").ravel())
    obj.data.update()
    return int((um > 0.001).sum())


def seat_collar(cloth, skin, options):
    """Give the garment sidewall measured clearance over the finished neck."""
    center = np.asarray(options["collar_center"])
    radius = options["collar_radius"]
    cloth_xyz = face_fit.points(cloth)

    def surface(obj):
        return BVHTree.FromPolygons(
            face_fit.points(obj).tolist(), [list(f.vertices) for f in obj.data.polygons]
        )

    garment, neck = surface(cloth), surface(skin)
    top = cloth_xyz[:, 2].max()
    angles = np.linspace(-np.pi, np.pi, 120, endpoint=False)
    clearance = np.zeros(len(angles))
    for j, theta in enumerate(angles):
        v = np.array([np.cos(theta), np.sin(theta), 0.0])
        for z in np.linspace(top - 0.027, top, 36):
            origin = Vector(np.r_[center, z] + v * radius * 4)
            wall, normal, _, _ = garment.ray_cast(origin, Vector(-v))
            if wall is None or abs(np.dot(normal, v)) < 0.58:
                continue
            cloth_r = np.dot(np.asarray(wall)[:2] - center, v[:2])
            if not 0.82 * radius < cloth_r < 1.9 * radius:
                continue
            hit = neck.ray_cast(origin, Vector(-v))[0]
            if hit is not None:
                gap = np.dot(np.asarray(hit) - np.asarray(wall), v)
                if gap < 0.36 * radius:
                    clearance[j] = max(clearance[j], gap + 0.0013)
    clearance = np.maximum.reduce(
        [np.roll(clearance, -1), clearance, np.roll(clearance, 1)]
    )
    for _ in range(3):
        clearance = (
            0.25 * np.roll(clearance, -1)
            + 0.5 * clearance
            + 0.25 * np.roll(clearance, 1)
        )
    delta = cloth_xyz[:, :2] - center
    length = np.linalg.norm(delta, axis=1)
    theta = np.arctan2(delta[:, 1], delta[:, 0])
    extent = np.interp(theta, angles, clearance, period=2 * np.pi)
    extent *= np.clip((cloth_xyz[:, 2] - (top - 0.042)) / 0.014, 0, 1) * np.clip(
        (2.1 * radius - length) / (0.35 * radius), 0, 1
    )
    cloth_xyz[:, :2] += delta * (extent / np.maximum(length, 0.9 * radius))[:, None]
    local = np.asarray(cloth.matrix_world.inverted())
    cloth.data.vertices.foreach_set(
        "co", (cloth_xyz @ local[:3, :3].T + local[:3, 3]).astype("f4").ravel()
    )
    cloth.data.update()
    return float(extent.max())


def hair_material(obj):
    """Author the same nonmetallic dark-hair PBR texture in Blender and glTF."""
    for mat in obj.data.materials:
        tree = mat.node_tree
        bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        rough = bs.inputs["Roughness"]
        sep = rough.links[0].from_node if rough.is_linked else None
        tex = None
        if sep and sep.type in {"SEPARATE_COLOR", "SEPRGB"} and sep.inputs[0].is_linked:
            tex = sep.inputs[0].links[0].from_node
        if tex and tex.type == "TEX_IMAGE":
            im = tex.image.copy()
            im.name = "Hair roughness and metallic"
            im.colorspace_settings.name = "Non-Color"
            rgba = np.empty((im.size[1], im.size[0], 4), "f4")
            im.pixels.foreach_get(rgba.ravel())
            rgba[:, :, 1] = 0.57 + 0.08 * rgba[:, :, 1]
            rgba[:, :, 2] = 0
            im.pixels.foreach_set(rgba.ravel())
            im.update()
            im.pack()
            tex.image = im
        else:
            for edge in list(rough.links):
                tree.links.remove(edge)
            rough.default_value = 0.60
        # The segmented photo material contains baked silver streaks in its
        # diffuse map. Compress those highlights on the hair-only material.
        base = bs.inputs["Base Color"]
        if base.is_linked and base.links[0].from_node.type == "TEX_IMAGE":
            source = base.links[0].from_node
            im = source.image.copy()
            rgba = np.empty((im.size[1], im.size[0], 4), "f4")
            im.pixels.foreach_get(rgba.ravel())
            peak = rgba[:, :, :3].max(2)
            compressed = 0.105 * (-np.expm1(-peak / 0.105))
            rgba[:, :, :3] *= (compressed / np.maximum(peak, 1e-8))[:, :, None]
            im.pixels.foreach_set(rgba.ravel())
            im.update()
            im.pack()
            source.image = im
        metallic = bs.inputs["Metallic"]
        for edge in list(metallic.links):
            tree.links.remove(edge)
        metallic.default_value = 0.0
        bs.inputs["IOR"].default_value = 1.42
        bs.inputs["Specular IOR Level"].default_value = 0.25
        bs.inputs["Sheen Tint"].default_value = (0.035, 0.030, 0.028, 1)
        bs.inputs["Sheen Weight"].default_value = 0.055
        bs.inputs["Sheen Roughness"].default_value = 0.60
