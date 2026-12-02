"""Reversible offsets on imported geometry, with real scalp UVs for Blender Curve Sculpt."""

import json
from pathlib import Path

import numpy as np

from .interchange import _open, curve_points
from .studio import VIEWS, macro, native_curves, select_only


def modifiers():
    import bpy

    tree = bpy.data.node_groups.new(
        "Artist groom · silhouette and damp grouping", "GeometryNodeTree"
    )
    interface = tree.interface
    interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    for name in ("Silhouette", "Damp grouping"):
        slider = interface.new_socket(
            name=name, in_out="INPUT", socket_type="NodeSocketFloat"
        )
        slider.min_value = 0
        slider.max_value = 1
        slider.default_value = 1
    nodes = tree.nodes
    links = tree.links
    source = nodes.new("NodeGroupInput")
    source.location = (-540, 220)
    result = []
    for row, (label, key) in enumerate(
        (("Silhouette", "silhouette"), ("Damp grouping", "damp"))
    ):
        attr = nodes.new("GeometryNodeInputNamedAttribute")
        attr.data_type = "FLOAT_VECTOR"
        attr.inputs["Name"].default_value = "artist_" + key
        attr.location = (-540, -40 - row * 180)
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        scale.label = label
        scale.location = (-290, 20 - row * 160)
        links.new(attr.outputs["Attribute"], scale.inputs[0])
        links.new(source.outputs[label], scale.inputs["Scale"])
        result.append(scale.outputs["Vector"])
    add = nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.location = (-60, -10)
    for i, vector in enumerate(result):
        links.new(vector, add.inputs[i])
    shape = nodes.new("GeometryNodeSetPosition")
    shape.location = (155, 160)
    links.new(add.outputs["Vector"], shape.inputs["Offset"])
    links.new(source.outputs["Geometry"], shape.inputs["Geometry"])
    output = nodes.new("NodeGroupOutput")
    output.location = (390, 160)
    links.new(shape.outputs["Geometry"], output.inputs["Geometry"])
    return tree


def install(obj, offsets, graph):
    for key in ("silhouette", "damp"):
        attr = obj.data.attributes.new("artist_" + key, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", offsets[key].ravel())
    mod = obj.modifiers.new(
        "Roll-02 · set both sliders to zero for the original shape", "NODES"
    )
    mod.node_group = graph
    return mod


def sculpt_surface(obj, head):
    from mathutils.bvhtree import BVHTree

    mesh = head.data
    mesh.calc_loop_triangles()
    verts = np.empty((len(mesh.vertices), 3), "f4")
    mesh.vertices.foreach_get("co", verts.ravel())
    faces = np.empty((len(mesh.loop_triangles), 3), "i4")
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    loops = np.empty_like(faces)
    mesh.loop_triangles.foreach_get("loops", loops.ravel())
    uv = mesh.uv_layers.active
    uvs = np.empty((len(mesh.loops), 2), "f4")
    uv.uv.foreach_get("vector", uvs.ravel())
    counts, xyz = curve_points(obj.data)
    roots = xyz[np.cumsum(counts, dtype=np.int64) - counts]
    matrix = np.asarray(head.matrix_world.inverted() @ obj.matrix_world)
    roots = roots @ matrix[:3, :3].T + matrix[:3, 3]
    tree = BVHTree.FromPolygons(verts.tolist(), faces.tolist(), all_triangles=True)
    # Surface UVs belong to the closest point on the face, including edge hits
    # (unconstrained rest coordinates may extrapolate just past a corner).
    hits = [tree.find_nearest(tuple(p)) for p in roots]
    closest = np.array([hit[0] for hit in hits])
    ids = np.array([hit[2] for hit in hits])
    tri = verts[faces[ids]].astype(float)
    e = tri[:, 1] - tri[:, 0]
    f = tri[:, 2] - tri[:, 0]
    n = np.cross(e, f)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    bary = np.linalg.solve(
        np.stack((e, f, n), axis=-1), (closest - tri[:, 0])[..., None]
    )[..., 0]
    weights = np.column_stack((1 - bary[:, 0] - bary[:, 1], bary[:, :2]))
    coordinates = np.einsum("ij,ijk->ik", weights, uvs[loops[ids]])
    obj.data.surface = head
    obj.data.surface_uv_map = uv.name
    attr = obj.data.attributes.get("surface_uv_coordinate") or obj.data.attributes.new(
        "surface_uv_coordinate", "FLOAT2", "CURVE"
    )
    attr.data.foreach_set("vector", coordinates.astype("f4").ravel())
    return len(roots)


def edited_optics(obj, kind, edit):
    import bpy

    tree = obj.data.materials[0].node_tree
    if kind == "strands":
        shader = next(n for n in tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
        for key, value in (
            ("Melanin", 0.965),
            ("Melanin Redness", 0.025),
            ("Roughness", 0.19),
            ("Radial Roughness", 0.28),
            ("Coat", 0.17),
            ("Random Color", 0),
        ):
            shader.inputs[key].default_value = value
    else:
        shader = tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = 0.23
        shader.inputs["Anisotropic"].default_value = 0.60
        shader.inputs["Specular IOR Level"].default_value = 0.32
        shader.inputs["Coat Weight"].default_value = 0.11
        tex = shader.inputs["Base Color"].links[0].from_node
        tex.image = bpy.data.images.load(
            str(edit / "cards" / "colour-coverage.png"), check_existing=True
        )
        tex.image.alpha_mode = "CHANNEL_PACKED"


def prepared_card_colour(root, style):
    from PIL import Image

    from .pigment import card_srgb

    root = Path(root)
    base = root / style
    records = json.loads((base / "cards/textures/channels.json").read_text())
    if len(records) != 1:
        raise ValueError("Select the atlas matching the card's group")
    folder = base / "cards/textures" / records[0]["folder"]
    with Image.open(folder / "alpha.png") as alpha:
        image = Image.new("RGBA", alpha.size, card_srgb(0.965, 0.025, 0.28) + (255,))
        image.putalpha(alpha)
        dst = base / "roll-02-edit/cards"
        dst.mkdir(exist_ok=True, parents=True)
        image.save(dst / "colour-coverage.png")


def model_points(obj):
    if obj.type == "CURVES":
        return curve_points(obj.data)[1]
    xyz = np.empty((len(obj.data.vertices), 3), "f4")
    obj.data.vertices.foreach_get("co", xyz.ravel())
    return xyz


def make(root, style, face, kind, box):
    import bpy

    from ..hair_author.finalist_studio import camera
    from .witness import locked_objects

    root, face = Path(root), Path(face)
    rel = Path(style) / "roll-02-edit"
    edit = root / rel
    out = edit / kind
    out.mkdir(exist_ok=True)
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    witness = locked_objects()
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    objects = [
        o
        for o in scene.objects
        if (kind == "cards" and o.name.startswith("card-g"))
        or (kind == "strands" and o.type == "CURVES" and o.name.endswith("_strands"))
    ]
    if not objects:
        raise ValueError("No imported scalp objects in stock assembly")
    graph = modifiers()
    checks = {}
    raw_curves = {}

    def attach(obj):
        base = model_points(obj)
        with np.load(edit / (obj.name + ".npz")) as offsets:
            intended = base + offsets["silhouette"] + offsets["damp"]
            install(obj, offsets, graph)
        roots = None
        if obj.type == "CURVES":
            counts, _ = curve_points(obj.data)
            roots = np.cumsum(counts, dtype=np.int64) - counts
            sculpt_surface(obj, head)
        bpy.context.view_layer.update()
        got = model_points(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        error = np.linalg.norm(got - intended, axis=1).max()
        if error > 1e-6 or not np.array_equal(model_points(obj), base):
            raise ValueError(
                f"Base or evaluated artist geometry mismatch in {obj.name}: {error}"
            )
        record = {
            "points": len(base),
            "max_displacement_mm": float(
                1000 * np.linalg.norm(got - base, axis=1).max()
            ),
            "rest_points_bit_exact": True,
            "modifier_max_error_mm": float(error * 1000),
        }
        if roots is not None:
            if not np.array_equal(base[roots], got[roots]):
                raise ValueError("A strand root moved")
            record.update(
                curves=len(roots), fixed_roots=len(roots), max_root_displacement_mm=0.0
            )
            raw_curves[obj.name] = (counts, got)
        checks[obj.name] = record

    for obj in objects:
        attach(obj)
        edited_optics(obj, kind, edit)
    guide_objs = []
    if kind == "strands":
        with np.load(root / "mesh/mount.npz") as xf:
            for path in sorted((root / style / "native").glob("*_guides.bin")):
                guide, _ = native_curves(path, xf, objects[0].data.materials[0])
                attach(guide)
                guide_objs.append(guide)
        select_only(guide_objs)
        bpy.ops.wm.alembic_export(
            filepath=str(out / "guides.abc"),
            selected=True,
            start=1,
            end=1,
            as_background_job=False,
        )
        collection = bpy.data.collections.new("Native simulation guides")
        scene.collection.children.link(collection)
        for guide in guide_objs:
            for col in list(guide.users_collection):
                col.objects.unlink(guide)
            collection.objects.link(guide)
        collection.hide_render = True
        collection.hide_viewport = True
    select_only(objects)
    if kind == "strands":
        bpy.ops.wm.alembic_export(
            filepath=str(out / "hair.abc"),
            selected=True,
            start=1,
            end=1,
            as_background_job=False,
        )
    else:
        bpy.ops.export_scene.gltf(
            filepath=str(out / "hair.glb"),
            use_selection=True,
            export_apply=True,
            export_tangents=True,
        )
    if locked_objects() != witness:
        raise ValueError("Facial geometry changed")
    (out / "geometry-check.json").write_text(json.dumps(checks, indent=2))
    cams = json.loads((face / "studio-cameras.json").read_text())
    camera(scene, cams["front"])
    # Store a useful opening view and active editable native curves. The artist
    # can sculpt the base directly and toggle the two non-destructive modifiers.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(out / "artist-editable.blend"), compress=True
    )
    for name in VIEWS:
        camera(scene, cams[name])
        scene.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)
    macro(root, str(rel), face, kind, box)
    if kind == "strands":
        # A separate reread checks that the archive contains the evaluated edit.
        for fname in ("hair", "guides"):
            for obj in _open(out / (fname + ".abc")):
                counts, p = curve_points(obj.data)
                original, expected = raw_curves[obj.name]
                if not np.array_equal(counts, original) or not np.allclose(
                    p, expected, atol=1e-7, rtol=0
                ):
                    raise ValueError(
                        f"Evaluated Alembic did not preserve the authored edit: {obj.name}"
                    )
        (out / "alembic-reopen.json").write_text(
            json.dumps(
                {"evaluated_archive_points_verified": True, "groups": list(raw_curves)},
                indent=2,
            )
        )
