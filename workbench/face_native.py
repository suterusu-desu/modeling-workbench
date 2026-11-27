"""Blender-only ICT head construction, Bureau binding and facial evidence."""

import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import face_fit as fit
from .face_rig import ICT, SHAPES


def material(name, color, rough=0.5, transmission=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Transmission Weight"].default_value = transmission
    bs.inputs["IOR"].default_value = 1.376
    if name == "Facial skin":
        bs.inputs["Subsurface Weight"].default_value = 0.065
        bs.inputs["Subsurface Scale"].default_value = 0.00085
    if transmission:
        bs.inputs["Alpha"].default_value = 1.0
        mat.surface_render_method = "DITHERED"
    return mat


def make_part(name, data, pos, jac, regions, mats):
    """Keep seam UVs on loops; coincident OBJ positions share a deforming vertex."""
    corners, sizes = data["corners"], data["sizes"]
    offsets = np.r_[0, np.cumsum(sizes)]
    polygons, loops, slots, unique, ids = [], [], [], {}, []
    for start, end, slot in regions:
        for face in range(start, end):
            span = slice(offsets[face], offsets[face + 1])
            poly = []
            for original in corners[span]:
                original = int(original)
                key = tuple(data["basis"][original])
                if key not in unique:
                    unique[key] = len(ids)
                    ids.append(original)
                poly.append(unique[key])
            polygons.append(poly)
            loops.extend(data["texcoords"][span])
            slots.append(slot)
    ids = np.array(ids)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(pos[ids].tolist(), [], polygons)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for mat in mats:
        mesh.materials.append(mat)
    uv = mesh.uv_layers.new(name="ICT UV")
    # The ICT OBJ uses UDIM tiles. Each anatomical material has its own texture.
    uv.uv.foreach_set("vector", np.mod(data["uv"][loops], 1.0).ravel())
    mesh.polygons.foreach_set("material_index", np.asarray(slots, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(slots), bool))
    obj.shape_key_add(name="Basis")
    for shape in SHAPES:
        sparse = data[shape + "_idx"].astype(int)
        raw = np.zeros_like(pos)
        raw[sparse] = data[shape]
        delta = np.einsum("nij,nj->ni", jac[ids], raw[ids])
        key = obj.shape_key_add(name=shape)
        key.data.foreach_set("co", (pos[ids] + delta).astype("f4").ravel())
    return obj, ids


def bone_rig(body, pos, landmarks, scale, options):
    rig = body.find_armature()
    if rig is None:
        arm = bpy.data.armatures.new("Facial skeleton")
        rig = bpy.data.objects.new("Facial skeleton", arm)
        bpy.context.collection.objects.link(rig)
    head = options.get("head_bone")
    if not head:
        matches = [
            b.name
            for b in rig.data.bones
            if b.name.lower().split(":")[-1].split("_")[-1] == "head"
        ]
        if len(rig.data.bones) and len(matches) != 1:
            raise ValueError("Specify the skeleton head_bone in --fit")
        head = matches[0] if matches else "Head"
    fit.activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    inv = rig.matrix_world.inverted()

    def add(name, location, parent=None):
        if bones.get(name):
            raise ValueError(f"Existing bone {name}; use an unmodified candidate")
        b = bones.new(name)
        b.head = inv @ Vector(location)
        b.tail = inv @ (Vector(location) + Vector((0, 0, 0.006 * scale)))
        if parent:
            b.parent = bones[parent]

    try:
        if head not in bones:
            if len(bones):
                raise ValueError("Unknown head bone")
            add(head, pos[landmarks[30]] + [0, 0.07 * scale, -0.06 * scale])
        add("jaw", pos[landmarks[8]] + [0, 0.08 * scale, 0.04 * scale], head)
        eyes = {}
        for side, start, sclera in [("L", 42, 21451), ("R", 36, 23021)]:
            shell = pos[sclera : sclera + 770]
            center = (shell.max(axis=0) + shell.min(axis=0)) * 0.5
            lid = pos[landmarks[start : start + 6]]
            # Multi-PIE has two upper and two lower rim samples. Interpolate to three
            # per lid so Bureau can select a central lash point and measure aperture.
            upper, lower = lid[[1, 2]], lid[[5, 4]]
            if options.get("front_landmarks"):
                # The scanned eyelid aperture fixes the optical axis in the fitted
                # head. An unconstrained internal RBF extrapolation can put the
                # globe above or below both lids.
                middle = (upper.mean(axis=0) + lower.mean(axis=0)) * 0.5
                eye_width = np.linalg.norm(lid[0] - lid[3])
                center = middle.copy()
                center[1] += 0.50 * eye_width
            optics = options.get("measured_optics", {}).get(side)
            if optics:
                radius = float(optics["radius"])
                center = np.array(optics["pole"]) + [0, radius * 1.026, 0]
            add("eye_" + side, center, head)
            anchors = {}
            for band, pair in (("upper", upper), ("lower", lower)):
                # The skin wraps around the lid rim. Place the controls at the
                # outer surface of that rim so the lash edges meet at full travel.
                rim = pair + np.array(
                    [0.0, 0.0, (0.002 if band == "upper" else -0.002) * scale]
                )
                pts = [rim[0], rim.mean(axis=0), rim[1]]
                for j, p in enumerate(pts):
                    name = f"eyelid_{band}_{side}_{j}"
                    add(name, p, head)
                    anchors[name] = p
            # Size the optical shell from the neutral aperture, leaving room for lids.
            radius = (
                0.56 * eye_width
                if options.get("front_landmarks")
                else min(np.linalg.norm(p - center) for p in lid) * 0.94
            )
            if optics:
                radius = float(optics["radius"])
            eyes[side] = (center, radius, anchors)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    return rig, head, eyes


def bind(obj, rig, head, weights):
    for name, entries in weights.items():
        g = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        for i, w in entries:
            g.add([int(i)], float(w), "REPLACE")
    if not obj.find_armature():
        mod = obj.modifiers.new("Facial skin", "ARMATURE")
        mod.object = rig
    # Parent to the rig for glTF skin association while preserving world position.
    world = obj.matrix_world.copy()
    obj.parent = rig
    obj.matrix_world = world


def weights(obj, ids, pos, data, scale, eyes, head, interior=False):
    raw = np.zeros((len(pos), 3))
    raw[data["jawOpen_idx"]] = data["jawOpen"]
    jaw = np.clip(np.linalg.norm(raw[ids], axis=1) / 0.028, 0, 1)
    xyz = pos[ids]
    all_weights = {"jaw": jaw}
    for side, (center, radius, anchors) in eyes.items():
        expression = "eyeBlink" + ("Left" if side == "L" else "Right")
        closure = np.zeros(len(pos))
        closure[data[expression + "_idx"]] = data[expression][:, 2]
        motion = closure[ids]
        for name, anchor in anchors.items():
            dist = np.linalg.norm(xyz - anchor, axis=1)
            w = np.exp(-0.5 * (dist / (0.0055 * scale)) ** 2)
            w[(xyz[:, 1] > center[1]) | (dist > 0.017 * scale)] = 0
            wrong = xyz[:, 2] < center[2] if "upper" in name else xyz[:, 2] > center[2]
            # The donor blink resolves the overlapping upper/lower lid surfaces.
            wrong = np.where(
                abs(motion) > 0.0006,
                motion > 0 if "upper" in name else motion < 0,
                wrong,
            )
            w[wrong] *= 0.002
            w *= 1 + np.clip(abs(motion) / 0.001, 0, 4)
            all_weights[name] = w if not interior else np.zeros_like(w)
    total = sum(all_weights.values())
    all_weights[head] = np.maximum(1 - total, 0)
    # glTF viewers universally support four influences. Render the same four
    # weights here so Gate 3 evidence matches the exported skin.
    matrix = np.column_stack(list(all_weights.values()))
    order = np.argsort(matrix, axis=1)[:, :-4]
    np.put_along_axis(matrix, order, 0.0, axis=1)
    matrix /= matrix.sum(axis=1)[:, None]
    return {
        name: list(zip(active, column[active]))
        for name, column in zip(all_weights, matrix.T, strict=True)
        if len(active := np.flatnonzero(column > 0))
    }


def eye_layers(
    side,
    center,
    radius,
    rig,
    head,
    optical_axis=None,
    iris_tone="brown",
    upper_lid=None,
):
    """Concentric, forward-facing latitudes define iris, pupil and wet corneal cap."""
    eye = "eye_" + side
    result = []
    for cap in (False, True):
        vs, faces, mat_ids = [], [], []
        rings, steps = (8 if cap else 32), 48
        max_angle = math.asin(11.5 / 24) + 0.13 if cap else math.pi
        vs.append(
            (
                0,
                -radius * (1.026 if cap else (0.865 if upper_lid is not None else 1.0)),
                0,
            )
        )
        iris_angle = math.asin(11.5 / 24)
        pupil_angle = math.asin(3.7 / 24)
        angles = [max_angle * j / rings for j in range(1, rings + 1)]
        if not cap:
            angles = sorted(set(angles + [iris_angle, pupil_angle]))
            rings = len(angles)
        for j, a in enumerate(angles, 1):
            if not cap and j == rings:
                break
            for i in range(steps):
                b = math.tau * i / steps
                t = a / max_angle
                bulge = 1.026 - 0.035 * t * t * (3 - 2 * t) if cap else 1.0
                depth = math.cos(a) * bulge
                if not cap and upper_lid is not None and a <= iris_angle:
                    # A shallow iris dish behind the anterior corneal dome.
                    depth = (
                        0.865
                        + (math.cos(iris_angle) - 0.865)
                        * (math.sin(a) / math.sin(iris_angle)) ** 2
                    )
                vs.append(
                    (
                        radius * math.sin(a) * math.cos(b),
                        -radius * depth,
                        radius * math.sin(a) * math.sin(b),
                    )
                )
            for i in range(steps):
                k = 1 + (j - 1) * steps + i
                l = 1 + (j - 1) * steps + (i + 1) % steps
                faces.append((0, k, l) if j == 1 else (k - steps, k, l, l - steps))
                mat_ids.append(
                    0 if cap or a > iris_angle else 1 if a > pupil_angle else 2
                )
        if not cap:
            vs.append((0, radius, 0))
            for i in range(steps):
                faces.append(
                    (
                        len(vs) - 1,
                        1 + (rings - 2) * steps + (i + 1) % steps,
                        1 + (rings - 2) * steps + i,
                    )
                )
                mat_ids.append(0)
        if cap:
            # Return the ray through the posterior corneal interface. An open
            # refractive dome bends the full view as if the entire orbit were glass.
            count = len(vs)
            front = vs
            vs = front + [tuple(0.994 * x for x in v) for v in front]
            back = [tuple(i + count for i in reversed(f)) for f in faces]
            rim = range(count - steps, count)
            edge = [
                (
                    i,
                    count - steps + (i + 1 - (count - steps)) % steps,
                    count + count - steps + (i + 1 - (count - steps)) % steps,
                    count + i,
                )
                for i in rim
            ]
            faces += back + edge
            mat_ids = [0] * len(faces)
        atlas_vertices = vs
        if optical_axis is not None:
            rotation = Vector((0, -1, 0)).rotation_difference(
                Vector(optical_axis).normalized()
            )
            vs = [rotation @ Vector(v) for v in vs]
        name = ("Cornea." if cap else "Globe.") + side
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vs, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = center
        if cap:
            obj.visible_shadow = False
            obj["cast_shadow"] = False
        else:
            obj["iris_diameter_to_globe"] = 11.5 / 24
        for mat in (
            [material("Wet cornea", (0.99, 0.99, 0.99), 0.03, 1)]
            if cap
            else [
                material("Sclera", (0.59, 0.54, 0.49), 0.36),
                material("Iris", (0.082, 0.043, 0.023)),
                material("Pupil", (0.0008, 0.0006, 0.0005), 0.40),
            ]
        ):
            mesh.materials.append(mat)
        if not cap and optical_axis is not None:
            from .seamless_head import iris_material

            iris_material(
                mesh,
                atlas_vertices,
                radius,
                mesh.materials[1],
                iris_tone,
                center,
                upper_lid,
            )
        for poly, idx in zip(mesh.polygons, mat_ids, strict=True):
            poly.material_index = idx
            poly.use_smooth = True
        bpy.context.view_layer.update()
        bind(obj, rig, head, {eye: [(i, 1.0) for i in range(len(vs))]})
        # Target names must also drive the optical surfaces when no bones are animated.
        obj.shape_key_add(name="Basis")
        for direction, axis, sign in [
            ("Up", "X", -1),
            ("Down", "X", 1),
            ("In", "Z", -1 if side == "L" else 1),
            ("Out", "Z", 1 if side == "L" else -1),
        ]:
            key = obj.shape_key_add(
                name="eyeLook" + direction + ("Left" if side == "L" else "Right")
            )
            rot = Matrix.Rotation(sign * 0.24, 3, axis)
            for v, co in zip(key.data, vs, strict=True):
                v.co = rot @ Vector(co)
        result.append(obj)
    return result


def clean_definition(head):
    # Blender -Y forward maps to glTF +Z forward. glTF +Y is up.
    return {
        "head": head,
        "forward": [0, 0, 1],
        "up": [0, 1, 0],
        "period_s": 4.0,
        "blink_at_s": 2.3,
        "close_s": 0.09,
        "held_s": 0.04,
        "open_s": 0.14,
        "eyes": [
            {
                "joint": "eye_" + s,
                "upper_prefixes": ["eyelid_upper_" + s + "_"],
                "lower_prefixes": ["eyelid_lower_" + s + "_"],
            }
            for s in ("L", "R")
        ],
    }


def author(out, options):
    from .face_bake import bake

    with np.load(ICT / "light.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    objects = [
        o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.vertices
    ]
    source = fit.skin_source(objects, options)
    parts = fit.prepare_parts(source, objects, options)
    if groom := options.get("source_groom"):
        from .seamless_head import registered_scan

        preview = bpy.data.objects[groom["replace"]]
        if preview == source or preview.name not in options.get("hair_objects", []):
            raise ValueError("Choose the registered runtime groom to replace")
        high = registered_scan(groom)
        retained_name = preview.name
        bpy.data.objects.remove(preview, do_unlink=True)
        high.name = retained_name
    objects = [
        o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.vertices
    ]
    pos, jac, scale, report = fit.fit(data, source, objects, options)
    report.update(parts)
    whole = options.get("whole_head", False)
    if whole:
        from . import seamless_head

        from .head_subdivision import subdivide_skin

        data, pos, jac = subdivide_skin(data, pos, jac, SHAPES)
        measured = np.asarray(report["landmarks"])
        if not options.get("apertures"):
            options = {
                **options,
                "apertures": {
                    side: [
                        measured[start + np.asarray(indices)][:, [0, 2]].tolist()
                        for indices in ([0, 1, 2, 3], [0, 5, 4, 3])
                    ]
                    for side, start in (("R", 36), ("L", 42))
                },
            }
        scan = seamless_head.registered_scan(options["source_skin"])
        pos = seamless_head.wrap(
            data, pos, scale, scan, options, out, np.asarray(report["landmarks"])
        )
        measured = np.asarray(report["landmarks"])
        width = np.mean([abs(measured[i, 0] - measured[i + 3, 0]) for i in (36, 42)])
        radius = 0.405 * width
        surface = BVHTree.FromObject(scan, bpy.context.evaluated_depsgraph_get())
        local = scan.matrix_world.inverted()
        optics = {}
        for side, i in (("R", 36), ("L", 42)):
            center = measured[i : i + 6].mean(0)
            if side in options.get("pupil_xz", {}):
                center[[0, 2]] = options["pupil_xz"][side]
            upper, lower = map(np.asarray, options["apertures"][side])
            iris_radius = radius * 11.5 / 24
            top = np.interp(center[0], upper[:, 0], upper[:, 1])
            if options.get("upper_iris_coverage") is not None:
                center[2] = top - iris_radius * (1 - 2 * options["upper_iris_coverage"])
            candidates = []
            for x in np.linspace(
                center[0] - 0.85 * iris_radius, center[0] + 0.85 * iris_radius, 17
            ):
                low, high = [np.interp(x, c[:, 0], c[:, 1]) for c in (lower, upper)]
                for frac in np.linspace(0.2, 0.8, 7):
                    z = low + frac * (high - low)
                    radicand = radius**2 - (x - center[0]) ** 2 - (z - center[2]) ** 2
                    if radicand <= 0:
                        continue
                    hit = surface.ray_cast(
                        local @ Vector((x, center[1] - 0.2, z)),
                        local.to_3x3() @ Vector((0, 1, 0)),
                    )[0]
                    if hit is not None:
                        candidates.append(
                            (scan.matrix_world @ hit).y + np.sqrt(radicand)
                        )
            if len(candidates) < 30:
                raise ValueError(
                    "Too little visible surface to register the optical shell"
                )
            center[1] = np.median(candidates)
            optics[side] = {
                "pole": (center - [0, 1.026 * radius, 0]).tolist(),
                "radius": radius,
                "upper_iris_coverage": float(
                    (center[2] + iris_radius - top) / (2 * iris_radius)
                ),
                "depth_samples": len(candidates),
            }
        report["optical_registration"] = optics
        options = {**options, "measured_optics": optics}
    lm = data["landmarks"]
    rig, head, eyes = bone_rig(source, pos, lm, scale, options)
    facial, ids = make_part(
        "Wrapped skin",
        data,
        pos,
        jac,
        [(0, data["skin_faces"] if whole else 9230, 0)],
        [
            material("Facial skin", (0.48, 0.31, 0.24)),
        ],
    )
    offset = data.get("skin_faces", 11144) - 11144
    inside, oral_ids = make_part(
        "Mouth cavity and dentition",
        data,
        pos,
        jac,
        [
            (a + offset, b + offset, slot)
            for a, b, slot in ((11144, 13226, 0), (14034, 17006, 1), (17006, 21496, 2))
        ],
        [
            material("Oral cavity", (0.085, 0.012, 0.014)),
            material("Gums and tongue", (0.42, 0.084, 0.084)),
            material("Dentition", (0.77, 0.70, 0.57)),
        ],
    )
    bind(facial, rig, head, weights(facial, ids, pos, data, scale, eyes, head))
    bind(
        inside, rig, head, weights(inside, oral_ids, pos, data, scale, eyes, head, True)
    )
    optical = {}
    for side, (center, radius, _) in eyes.items():
        start = 42 if side == "L" else 36
        axis = (
            pos[lm[start : start + 6]].mean(axis=0) - center
            if options.get("front_landmarks")
            else None
        )
        optical[side] = eye_layers(
            side,
            center,
            radius,
            rig,
            head,
            [0, -1, 0] if whole else axis,
            options.get("iris_tone", "brown"),
            options.get("apertures", {}).get(side, [None])[0] if whole else None,
        )
    # Bake against the intact imported skin before removing its original head.
    if whole:
        report["maps"] = seamless_head.bake(facial, data, ids, pos, options, out, scan.data.materials[0])
        report["seamless_head"] = {
            "skin_quads": len(facial.data.polygons),
            "collar_floor": options["collar_floor"],
        }
        for part in objects:
            if part != source and "hair" in part.name.lower():
                report["temporal_hair_vertices"] = seamless_head.fit_hair(
                    part,
                    scan,
                    pos,
                    lm,
                    scale,
                    options.get("taper_sideburns", False),
                    options.get("ear_charts"),
                )
                seamless_head.hair_material(part)
        if options.get("collar_mesh"):
            report["collar_radial_adjustment"] = seamless_head.seat_collar(
                bpy.data.objects[options["collar_mesh"]], facial, options
            )
        objects.remove(source)
        bpy.data.objects.remove(source, do_unlink=True)
        bpy.data.objects.remove(scan, do_unlink=True)
    else:
        if source.data.uv_layers.active:
            facial.data.uv_layers.active.name = source.data.uv_layers.active.name
        from .face_mask import graft, default_rows

        xyz = fit.points(source)
        h = float(np.ptp(xyz[:, 2]))
        contour = options.get("mask_rows") or default_rows(xyz, pos[lm], scale)
        graft_report = graft(
            source,
            facial,
            pos,
            lm,
            h,
            {**options, "mask_rows": contour, "head_bone": head},
            bake,
        )
        report["maps"] = graft_report.pop("maps")
        report["front_graft"] = graft_report
    skin = facial
    # A segmented hair object follows the head without remeshing or rebaking it.
    for obj in objects:
        if obj != source and (
            "hair" in obj.name.lower() or obj.name in options.get("hair_objects", [])
        ):
            if obj.find_armature():
                for mod in list(obj.modifiers):
                    if mod.type == "ARMATURE":
                        obj.modifiers.remove(mod)
            world = obj.matrix_world.copy()
            obj.parent = rig
            obj.parent_type = "BONE"
            obj.parent_bone = head
            bpy.context.view_layer.update()
            obj.matrix_world = world
    if whole and options.get("surface_target") == "raw":
        from .contact_fit import seat_optics

        exterior_quads = np.load(out / "master-cage/exterior-quads.npy")
        skin.data.calc_loop_triangles()
        exterior = exterior_quads[[t.polygon_index for t in skin.data.loop_triangles]]
        report["optical_seating"] = seat_optics(skin, rig, eyes, optical, exterior)
    report["animated_lid_clearance_m"] = fit_optics(
        skin,
        rig,
        eyes,
        optical,
        scale,
        calibrated=bool(options.get("front_landmarks")),
        fixed_neutral=whole,
    )
    if whole and not options.get("source_pbr"):
        seamless_head.wet_margins(skin, eyes)
    report["blender_version"] = bpy.app.version_string
    report.update(
        source_neck_preserved=not whole,
        head_bone=head,
        eyes={
            s: {"center": c.tolist(), "radius": float(r)}
            for s, (c, r, a) in eyes.items()
        },
    )
    bpy.context.view_layer.update()
    definition = clean_definition(head)
    (out / "clean-face.json").write_text(
        json.dumps(definition, indent=2), encoding="utf-8"
    )
    # Export neutral, with all authoring images packed, before posing review shots.
    bpy.ops.export_scene.gltf(
        filepath=str(out / "face.glb"),
        export_format="GLB",
        export_morph=True,
        export_morph_normal=False,
        export_animations=True,
        export_cameras=False,
        export_lights=False,
        export_yup=True,
        export_extras=True,
    )
    if whole:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "seamless.blend"))
    if whole and options.get("neutral_only"):
        from . import inspect

        center = np.mean([eye[0] for eye in eyes.values()], axis=0)
        for angle in (0, 90, 180, 270):
            folder = out / ("neutral-" + str(angle))
            folder.mkdir(exist_ok=True)
            inspect.render(
                folder,
                {
                    "bounds": [
                        (center - 0.13 * scale).tolist(),
                        (center + 0.13 * scale).tolist(),
                    ]
                },
                view={
                    "target": (center + [0, 0, -0.012 * scale]).tolist(),
                    "width": 0.28 * scale,
                    "azimuth": angle,
                    "elevation": 0,
                    "studio": True,
                },
                turntable=False,
            )
    else:
        report.update(check_expressions(out, skin, inside, rig, eyes, optical, scale))
    return report


def set_expression(values):
    for keys in bpy.data.shape_keys:
        for key in list(keys.key_blocks)[1:]:
            key.value = values.get(key.name, 0.0)
    bpy.context.view_layer.update()


def eyelid_triangles(skin, center, radius):
    mesh = skin.data
    mesh.calc_loop_triangles()
    xyz = fit.points(skin)
    # Restrict to the exposed periocular skin, excluding unseen orbital socket walls.
    near = (np.linalg.norm(xyz - center, axis=1) < radius * 1.8) & (
        xyz[:, 1] < center[1] - 0.25 * radius
    )
    tris = np.array([tuple(t.vertices) for t in mesh.loop_triangles])
    return tris[np.any(near[tris], axis=1)].tolist()


def bone_blink(rig, eyes, fraction):
    for side, (center, radius, anchors) in eyes.items():
        angles = {}
        for band in ("upper", "lower"):
            offsets = [p - center for name, p in anchors.items() if band in name]
            width = max(abs(p[0]) for p in offsets)
            values = [
                math.atan2(p[2], -p[1])
                for p in offsets
                if abs(p[0]) <= 0.5 * width and p[1] < 0
            ]
            candidates = [a for a in values if (a > 0 if band == "upper" else a < 0)]
            if not candidates:
                raise ValueError(
                    f"{side} {band} lid cannot bind to the Bureau anatomical frame"
                )
            angles[band] = min(candidates) if band == "upper" else max(candidates)
        up, lo = angles["upper"], angles["lower"]
        seam = lo + 0.2 * (up - lo)
        for name in anchors:
            bone = rig.pose.bones[name]
            angle = seam - (up if "upper" in name else lo)
            center_m = Matrix.Translation(Vector(center))
            rot = (
                center_m
                @ Matrix.Rotation(-angle * fraction, 4, "X")
                @ center_m.inverted()
            )
            bone.matrix = (
                rig.matrix_world.inverted()
                @ rot
                @ rig.matrix_world
                @ bone.bone.matrix_local
            )
    bpy.context.view_layer.update()


def reset_lids(rig):
    for bone in rig.pose.bones:
        if bone.name.startswith("eyelid_"):
            bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def fit_optics(
    skin, rig, eyes, optical, scale, *, calibrated=False, fixed_neutral=False
):
    """Fit the optical envelope inside the animated eyelid triangle surfaces."""
    tris = {s: eyelid_triangles(skin, c, r) for s, (c, r, _) in eyes.items()}
    if calibrated and not fixed_neutral:
        neutral = fit.points(skin).tolist()
        moves = {}
        for side, (center, radius, anchors) in eyes.items():
            lids = BVHTree.FromPolygons(neutral, tris[side], all_triangles=True)
            distances = np.linspace(0, radius * 0.70, 22)
            shift = next(
                (
                    d
                    for d in distances
                    if lids.find_nearest(center + (0, d, 0))[3] >= radius * 0.98
                ),
                distances[-1],
            )
            if shift:
                delta = Vector((0, shift, 0))
                center[1] += shift
                moves["eye_" + side] = delta
                for obj in optical[side]:
                    mat = obj.matrix_world.copy()
                    mat.translation += delta
                    obj.matrix_world = mat
        if moves:
            fit.activate(rig)
            bpy.ops.object.mode_set(mode="EDIT")
            try:
                for name, delta in moves.items():
                    rig.data.edit_bones[name].translate(
                        rig.matrix_world.to_3x3().inverted() @ delta
                    )
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.context.view_layer.update()
    clearance = {s: eyes[s][1] * 1.026 for s in eyes}

    def sample():
        deps = bpy.context.evaluated_depsgraph_get()
        xyz = fit.points(skin.evaluated_get(deps)).tolist()
        for s, (center, _, _) in eyes.items():
            lids = BVHTree.FromPolygons(xyz, tris[s], all_triangles=True)
            clearance[s] = min(clearance[s], lids.find_nearest(center)[3])

    for t in (0, 0.25, 0.5, 0.75, 1):
        set_expression({"eyeBlinkLeft": t, "eyeBlinkRight": t})
        sample()
    for name in ("eyeSquint", "eyeLookIn", "eyeLookOut", "eyeLookUp", "eyeLookDown"):
        set_expression({name + "Left": 1, name + "Right": 1})
        sample()
    set_expression({})
    for t in (0.25, 0.5, 0.75, 1):
        bone_blink(rig, eyes, t)
        sample()
    reset_lids(rig)
    if fixed_neutral:
        return clearance
    for s, (_, radius, _) in eyes.items():
        factor = (clearance[s] - 0.00015 * scale) / (1.026 * radius)
        if factor < 0.78:
            raise ValueError(
                "Eye fit collapses the aperture; inspect landmarks on side " + s
            )
        for obj in optical[s]:
            obj.data.transform(Matrix.Scale(min(1.0, factor), 4), shape_keys=True)
    return clearance


REVIEW_EXPRESSIONS = [
    {},
    {"eyeBlinkLeft": 1, "eyeBlinkRight": 1},
    {"eyeLookOutLeft": 1, "eyeLookInRight": 1},
    {"jawOpen": 0.78, "mouthFunnel": 0.60},
    {
        "browDownLeft": 0.7,
        "browDownRight": 0.7,
        "eyeSquintLeft": 0.5,
        "eyeSquintRight": 0.5,
    },
    {"mouthSmileLeft": 0.42, "mouthSmileRight": 0.42},
]


def check_expressions(out, skin, inside, rig, eyes, optical, scale):
    from . import inspect

    centers = [e[0] for e in eyes.values()]
    mid = np.mean(centers, axis=0)
    target = mid + [0, 0, -0.015 * scale]
    tris = {s: eyelid_triangles(skin, c, r) for s, (c, r, _) in eyes.items()}

    def intersections():
        deps = bpy.context.evaluated_depsgraph_get()
        xyz = fit.points(skin.evaluated_get(deps)).tolist()
        counts = {}
        for s in eyes:
            lids = BVHTree.FromPolygons(xyz, tris[s], all_triangles=True)
            for obj in optical[s]:
                inst = obj.evaluated_get(deps)
                globe = BVHTree.FromPolygons(
                    fit.points(inst).tolist(),
                    [list(f.vertices) for f in inst.data.polygons],
                )
                counts[obj.name] = len(lids.overlap(globe))
        return counts

    expressions = REVIEW_EXPRESSIONS
    hits = {}
    visible = {}

    def visible_optics():
        deps = bpy.context.evaluated_depsgraph_get()
        samples = {}
        for side, (center, radius, _) in eyes.items():
            count = 0
            for x in np.linspace(-0.55, 0.55, 7):
                for z in np.linspace(-0.3, 0.3, 7):
                    origin = Vector(center + radius * np.array([x, -4, z]))
                    hit, _, _, _, obj, _ = bpy.context.scene.ray_cast(
                        deps, origin, Vector((0, 1, 0))
                    )
                    count += int(hit and obj in optical[side])
            samples[side] = count
        return samples

    mouth_hits = 0
    for i, values in enumerate(
        expressions + [{"eyeLookInLeft": 1, "eyeLookOutRight": 1}]
    ):
        set_expression(values)
        hits[str(i)] = intersections()
        if i in (0, 1):
            visible["neutral" if i == 0 else "morph_blink"] = visible_optics()
        if i == 3:
            # Frontal rays through the opened lips must actually see mouth geometry.
            deps = bpy.context.evaluated_depsgraph_get()
            for dx in np.linspace(-0.013, 0.013, 7):
                for dz in np.linspace(-0.117, -0.055, 27):
                    origin = Vector(mid + [dx * scale, -0.35 * scale, dz * scale])
                    hit, _, _, _, obj, _ = bpy.context.scene.ray_cast(
                        deps, origin, Vector((0, 1, 0))
                    )
                    mouth_hits += int(hit and obj == inside)
        # Reuse the native CPU renderer and a fixed frame for every expression.
        if i == 0:
            inspect.render(
                out,
                {
                    "bounds": [
                        (target - 0.13 * scale).tolist(),
                        (target + 0.13 * scale).tolist(),
                    ]
                },
                view={
                    "target": target.tolist(),
                    "width": 0.274 * scale,
                    "azimuth": 0,
                    "elevation": 0,
                },
                turntable=False,
            )
            (out / "view.png").replace(out / "face-0.png")
        else:
            scene = bpy.context.scene
            scene.render.filepath = str(
                out / (f"face-{i}.png" if i < 6 else "gaze-right.png")
            )
            bpy.ops.render.render(write_still=True)
    # Exercise the same eye-centered arc used by clean_face.rs independently of morphs.
    set_expression({})
    for fraction in (0.25, 0.5, 0.75, 1.0):
        bone_blink(rig, eyes, fraction)
        hits["bone-blink-" + str(fraction)] = intersections()
    visible["bone_blink"] = visible_optics()
    bpy.context.scene.render.filepath = str(out / "bone-blink.png")
    bpy.ops.render.render(write_still=True)
    reset_lids(rig)
    return {
        "visible_eye_samples": visible,
        "eyelid_intersections": hits,
        "mouth_interior_visible_rays": mouth_hits,
        "geometry_pass": bool(
            mouth_hits
            and all(visible["neutral"].values())
            and not any(visible["morph_blink"].values())
            and not any(visible["bone_blink"].values())
            and all(not any(c.values()) for c in hits.values())
        ),
    }
