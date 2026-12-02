"""Assemble private imported grooms on a signed head and render its locked cameras."""

import json
import os
from pathlib import Path

import numpy as np

from ..strand_ue_fit import read_curves
from . import pigment
from .cards import read_card

VIEWS = ("front", "front-right", "right", "front-left", "left", "back")


def strand_material():
    import bpy

    mat = bpy.data.materials.new("Dark lightly damp hair")
    mat.use_nodes = True
    tree = mat.node_tree
    shader = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.model = "CHIANG"
    shader.parametrization = "MELANIN"
    for name, value in (
        ("Melanin", pigment.MELANIN),
        ("Melanin Redness", pigment.REDNESS),
        ("Roughness", pigment.ROUGHNESS),
        ("Radial Roughness", pigment.RADIAL),
        ("Coat", pigment.COAT),
        ("Random Color", 0),
        ("Random Roughness", 0),
        ("IOR", 1.55),
    ):
        shader.inputs[name].default_value = value
    tree.links.new(shader.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return mat


def native_curves(source, xf, mat):
    import bpy

    from ..strand_blender_nodes import attribute

    counts, p, radius, uv, _ = read_curves(source)
    if np.any(counts < 2):
        raise ValueError("Invalid native curve with fewer than two vertices")
    hair = bpy.data.hair_curves.new(source.stem)
    hair.add_curves(counts.tolist())
    inv = np.linalg.inv(xf["linear"]).astype("f4")
    p = (p - xf["shift"].astype("f4")) @ inv
    hair.position_data.foreach_set("vector", p.astype("f4").ravel())
    hair.set_types(type="POLY")
    # The exporter preserves original streams; the renderer needs nonnegative radii.
    attribute(hair, "radius", "POINT", "FLOAT", np.maximum(radius, 0) * 0.01)
    if len(uv) == len(counts):
        attr = hair.attributes.new("groom_root_uv", "FLOAT2", "CURVE")
        attr.data.foreach_set("vector", uv.ravel())
    hair.materials.append(mat)
    obj = bpy.data.objects.new(source.stem, hair)
    bpy.context.scene.collection.objects.link(obj)
    return obj, {
        "curves": len(counts),
        "points": len(p),
        "negative_source_radii": int((radius < 0).sum()),
    }


def cards_material(folder):
    import bpy

    mat = bpy.data.materials.new("Dark damp cards")
    mat.use_nodes = True
    mat.use_backface_culling = False
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = 0.28
    shader.inputs["Coat Weight"].default_value = 0.09
    shader.inputs["Anisotropic"].default_value = 0.5
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(
        str(folder / "colour-coverage.png"), check_existing=True
    )
    texture.image.alpha_mode = "CHANNEL_PACKED"
    tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(texture.outputs["Alpha"], shader.inputs["Alpha"])
    normal = tree.nodes.new("ShaderNodeTexImage")
    normal.image = bpy.data.images.load(str(folder / "normal.png"), check_existing=True)
    normal.image.colorspace_settings.name = "Non-Color"
    bump = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(normal.outputs["Color"], bump.inputs["Color"])
    tree.links.new(bump.outputs[0], shader.inputs["Normal"])
    flow = tree.nodes.new("ShaderNodeTexImage")
    flow.image = bpy.data.images.load(
        str(folder / "tangent-opengl.png"), check_existing=True
    )
    flow.image.colorspace_settings.name = "Non-Color"
    axis = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(flow.outputs["Color"], axis.inputs["Color"])
    tree.links.new(axis.outputs[0], shader.inputs["Tangent"])
    return mat


def native_card(path, xf, material):
    import bpy

    p, n, _, _, uv, faces = read_card(path)
    inv = np.linalg.inv(xf["linear"])
    p = (p - xf["shift"]) @ inv
    normals = n @ xf["linear"].T
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    edge = p[faces]
    winding = np.einsum(
        "ij,ij->i",
        np.cross(edge[:, 1] - edge[:, 0], edge[:, 2] - edge[:, 0]),
        normals[faces[:, 0]],
    )
    if np.median(winding) < 0:
        faces = faces[:, ::-1]
    mesh = bpy.data.meshes.new(path.stem)
    mesh.vertices.add(len(p))
    mesh.vertices.foreach_set("co", p.astype("f4").ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype("i4").ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype="i4"))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    uv = uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    layer = mesh.uv_layers.new(name="UVMap")
    layer.uv.foreach_set("vector", uv[faces].ravel())
    mesh.update(calc_edges=True)
    mesh.normals_split_custom_set_from_vertices(normals.tolist())
    mesh.materials.append(material)
    obj = bpy.data.objects.new(path.stem, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def select_only(objects):
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def prepare(root, name, face, kind, samples=64):
    import bpy

    from ..hair_author.finalist_studio import camera
    from ..metahuman.paired_studio import build_scene

    os.environ["WORKBENCH_CYCLES_DEVICE"] = "cpu"
    root, face = Path(root), Path(face)
    out = root / name / kind
    out.mkdir(exist_ok=True, parents=True)
    scene, _ = build_scene(face)
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = False
    scene.cycles.transparent_max_bounces = 24
    cams = json.loads((face / "studio-cameras.json").read_text())
    source = root / "baked" / name
    objects = []
    counts = []
    with np.load(root / "mesh/mount.npz") as xf:
        if kind == "strands":
            mat = strand_material()
            for path in sorted(source.glob("*_strands.bin")):
                obj, info = native_curves(path, xf, mat)
                objects.append(obj)
                counts.append(info)
        elif kind == "cards":
            atlas = out / "textures"
            descriptors = json.loads((atlas / "card-assets.json").read_text())
            for path in sorted(source.glob("card-g*-lod0.bin")):
                group = int(path.stem.split("-")[1][1:])
                rec = next(
                    r
                    for r in descriptors
                    if (
                        r["group"] == group and r["lod"] == 0
                        if "group" in r
                        else f"Group{group}_LOD0." in r["mesh"]
                    )
                )
                tex = atlas / Path(rec["textures"][0]["file"]).stem
                obj = native_card(path, xf, cards_material(tex))
                objects.append(obj)
                counts.append(
                    {
                        "triangles": len(obj.data.polygons),
                        "vertices": len(obj.data.vertices),
                    }
                )
        else:
            raise ValueError("Expected cards or strands")
    if not objects:
        raise ValueError("Missing native asset")
    select_only(objects)
    if kind == "cards":
        bpy.ops.export_scene.gltf(
            filepath=str(out / "hair.glb"), use_selection=True, export_tangents=True
        )
    else:
        bpy.ops.wm.alembic_export(
            filepath=str(out / "hair.abc"),
            selected=True,
            start=1,
            end=1,
            curves_as_mesh=False,
            as_background_job=False,
        )
    camera(scene, cams["front"])
    (out / "source.json").write_text(
        json.dumps(
            {
                "style": name,
                "type": kind,
                "groups": counts,
                "device": "CPU",
                "samples": int(samples),
                "denoiser": False,
                "dna_sha256": json.loads((face / "case.json").read_text())[
                    "dna_sha256"
                ],
            },
            indent=2,
        )
    )
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "fitted.blend"), compress=True)
    for view in VIEWS:
        camera(scene, cams[view])
        scene.render.filepath = str(out / (view + ".png"))
        bpy.ops.render.render(write_still=True)


def macro(root, name, face, kind, box, samples=256):
    """Render the same native pixel frustum as the supplied reference crop."""
    from copy import deepcopy

    import bpy

    from ..hair_author.finalist_studio import camera

    out = Path(root) / name / kind
    cam = deepcopy(
        json.loads((Path(face) / "studio-cameras.json").read_text())["front"]
    )
    x, y, right, bottom = box
    width, height = cam["size"]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError("Reference macro lies outside registered camera")
    projection = np.asarray(cam["projection"])
    projection[:, 3] -= [x, y]
    cam.update(projection=projection.tolist(), size=[right - x, bottom - y])
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    camera(scene, cam)
    scene.render.filepath = str(out / "part-and-fringe.png")
    bpy.ops.render.render(write_still=True)
    (out / "macro-camera.json").write_text(
        json.dumps(
            {
                "source": "front",
                "box": box,
                "projection": cam,
                "samples": samples,
                "device": scene.cycles.device,
                "denoising": scene.cycles.use_denoising,
            },
            indent=2,
        )
    )
