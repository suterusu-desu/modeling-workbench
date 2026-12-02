"""Native integration of one-pigment four-layer editing on an original planar hair swatch."""

import json
from pathlib import Path

import numpy as np

from workbench.hair_engine.layered_optics import LAYERS, Pigment


def fixture(root):
    knots = 18
    t = np.linspace(0, 1, knots, dtype="f4")
    rng = np.random.default_rng(451)
    data = {}
    macros, meso, parents, labels = [], [], [], []
    for layer, name in enumerate(LAYERS):
        x = -0.015 + layer * 0.01
        macro = np.stack(
            [x + 0.003 * t * t, 0.014 - 0.031 * t, 0.005 * np.sin(np.pi * t)], axis=-1
        ).astype("f4")
        macros.append(macro)
        lines = macro[None] + np.array([[[-0.0018, 0, 0]], [[0.0018, 0, 0]]], "f4")
        meso.extend(lines)
        parents.extend([layer] * 2)
        labels.extend([layer] * 2)
        n = 64
        ids = np.arange(n) % 2
        xyz = lines[ids] + rng.uniform(-0.001, 0.001, (n, 1, 3)).astype(
            "f4"
        ) * np.array([1, 1, 0], "f4")
        data[name] = xyz
        data[name + "_radius"] = np.broadcast_to(
            np.linspace(0.00005, 0.000001, knots, dtype="f4"), (n, knots)
        ).copy()
        data[name + "_lock"] = layer * 2 + ids
        data[name + "_host"] = np.zeros(n, "i4")
        data[name + "_bind"] = np.zeros((n, 3), "f4")
        data[name + "_uv"] = np.full((n, 2), 0.5, "f4")
        data[name + "_ids"] = np.tile((layer * 2 + ids)[:, None], (1, 3)).astype("u4")
        data[name + "_weights"] = np.tile([1.0, 0, 0], (n, 1)).astype("f4")
    for suffix in ("", "_radius", "_lock", "_host", "_bind", "_uv"):
        data["Guides" + suffix] = np.concatenate(
            [data[name + suffix][:2] for name in LAYERS]
        )
    np.savez(root / "bound.npz", **data)
    np.savez(
        root / "layer-guides.npz",
        meso=np.array(meso),
        macro=np.array(macros),
        parent=parents,
        layer=labels,
        macro_layer=np.arange(4),
    )


def native_probe(folder):
    import bpy
    from mathutils import Vector

    from workbench.hair_engine.layered_curves import (
        install_curves,
        locations,
        readback,
        verify_native,
    )
    from workbench.hair_engine.layered_optics import shader_state
    from workbench.hair_engine.layered_studio import MATERIAL, configure

    root = Path(folder)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=0.4)
    skin = bpy.context.object
    skin.hide_render = True
    material = bpy.data.materials.new(MATERIAL)
    pigment = Pigment()
    pigment.apply(material, "CHIANG")
    with (
        np.load(root / "bound.npz") as data,
        np.load(root / "layer-guides.npz") as guides,
    ):
        install_curves(data, guides, skin, material)
    assert verify_native(root) == {layer: 64 for layer in LAYERS}
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "full-head.blend"))

    # The actual evaluated fibre object must follow a moved macro via its native meso,
    # with a fixed follicle and the other layers exactly unaffected.
    broad = bpy.data.objects[LAYERS[0] + " · macro"]
    first = bpy.data.objects[LAYERS[0]]
    baseline = locations(first, True).copy()
    before = locations(bpy.data.objects[LAYERS[1]], True).copy()
    p = broad.data.position_data[8]
    p.vector = Vector(p.vector) + Vector((0, 0, 0.002))
    broad.data.update_tag()
    bpy.context.view_layer.update()
    moved = locations(first, True)
    edit = float((moved - baseline)[:, :, 2].max())
    assert edit > 0.0019, edit
    assert np.array_equal(moved[:, 0], baseline[:, 0])
    assert np.array_equal(locations(bpy.data.objects[LAYERS[1]], True), before)
    readback(root, root / "edited-guides.npz")
    with (
        np.load(root / "layer-guides.npz") as a,
        np.load(root / "edited-guides.npz") as b,
    ):
        assert (b["meso"][0] - a["meso"][0])[:, 2].max() > 0.0019

    configure(scene, 2, 16)
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.render.film_transparent = True
    camera = bpy.data.cameras.new("Swatch")
    obj = bpy.data.objects.new("Swatch", camera)
    scene.collection.objects.link(obj)
    camera.type = "ORTHO"
    camera.ortho_scale = 0.045
    camera.clip_start = 0.001
    obj.location = (0, 0, 0.1)
    scene.camera = obj
    lamp = bpy.data.lights.new("Raking area", "AREA")
    lamp.energy = 1.3
    lamp.shape = "DISK"
    lamp.size = 0.04
    area = bpy.data.objects.new("Raking area", lamp)
    scene.collection.objects.link(area)
    area.location = (0.02, 0.02, 0.055)
    area.rotation_euler = (-area.location).to_track_quat("-Z", "Y").to_euler()
    scene.world = bpy.data.worlds.new("Dim reflection room")
    scene.world.color = (0.1, 0.1, 0.1)
    response = {}
    for model in ("CHIANG", "HUANG", "CHIANG"):
        pigment.apply(material, model)
        suffix = "-repeat" if model in response else ""
        filename = root / (model + suffix + ".png")
        scene.render.filepath = str(filename)
        bpy.ops.render.render(write_still=True)
        response[model] = shader_state(material)
    (root / "fixture-proof.json").write_text(
        json.dumps({"guide_edit_m": edit, "shaders": response})
    )


def test_native_family_edit_and_two_closures(tmp_path):
    import hashlib

    from workbench.trials import run_native

    fixture(tmp_path)
    statement = (
        "import runpy;runpy.run_path(sys.argv[-2])['native_probe'](sys.argv[-1])"
    )
    run_native(
        None, statement, [Path(__file__).resolve(), tmp_path], threads=2, timeout=120
    )
    from PIL import Image

    digest = lambda name: hashlib.sha256(
        np.asarray(Image.open(tmp_path / name)).tobytes()
    ).hexdigest()
    assert digest("CHIANG.png") == digest("CHIANG-repeat.png")
    assert digest("CHIANG.png") != digest("HUANG.png")
    chiang = np.array(Image.open(tmp_path / "CHIANG.png")).astype(float)
    huang = np.array(Image.open(tmp_path / "HUANG.png")).astype(float)
    opaque = (chiang[..., 3] > 180) & (huang[..., 3] > 180)
    assert opaque.sum() > 800
    assert np.mean(np.abs(chiang[opaque, :3] - huang[opaque, :3])) > 0.5
    proof = json.loads((tmp_path / "fixture-proof.json").read_text())
    assert "Coat" in proof["shaders"]["CHIANG"]["parameters"]
    assert "Coat" not in proof["shaders"]["HUANG"]["parameters"]
    assert max(Pigment().exchange()["baseColor"]) < 0.005


def test_uniform_portable_curve_round_trip(tmp_path):
    from workbench.hair_engine.layered_exchange import encode

    fixture(tmp_path)
    with np.load(tmp_path / "bound.npz") as a:
        data = dict(a)
    # One native scalp triangle contains every original swatch follicle.
    xyz = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0, 0.1, 0]], "f4")
    tri = np.array([[0, 1, 2]], "i4")
    uv = np.array([[[0, 0], [1, 0], [0.5, 1]]], "f4")
    groups = (*LAYERS, "Guides")
    for i, g in enumerate(groups):
        p = data[g][:, 0]
        b = (p[:, 1] + 0.1) / 0.2
        a = (p[:, 0] + 0.1 - 0.1 * b) / 0.2
        bind = np.column_stack((a, b, np.zeros(len(p), "f4"))).astype("f4")
        data[g + "_bind"] = bind
        data[g + "_uv"] = np.column_stack((a + 0.5 * b, b))
        for k, v in (
            ("_optical", 0),
            ("_mat", 0),
            ("_roughness", 0.105),
            ("_pigment", 0.94),
            ("_layer", i),
            ("_pop", 2),
        ):
            data[g + k] = np.full(
                len(p), v, "f4" if k in ("_roughness", "_pigment") else "u4"
            )
        data[g + "_export_family"] = data[g + "_lock"].astype("u4")
    np.savez(tmp_path / "bound.npz", **data)
    (tmp_path / "full-head.blend").write_bytes(b"fixture identity")
    cfg = {
        "dnaSHA256": "a" * 64,
        "simulation": {"substeps": 4},
        "collisionCapsules": [{"radius": 0.04}],
        "lod": [{"minDistance_m": 0, "strandFraction": 1, "radiusScale": 1}],
    }
    result = encode(tmp_path, {"xyz": xyz, "triangles": tri, "uv": uv}, cfg, "CHIANG")
    assert result["passed"]
    assert all(result["groups"][g]["rtxcrReadback"] for g in LAYERS)
