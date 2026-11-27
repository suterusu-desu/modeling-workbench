import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from workbench import blender
from workbench.portrait_parity import compare


def test_foreground_comparison_detects_color_and_silhouette_loss(tmp_path):
    rgba = np.zeros((40, 40, 4), dtype="uint8")
    rgba[10:30, 10:30] = [180, 120, 90, 255]
    a, b, heat = (tmp_path / name for name in ("a.png", "b.png", "diff.png"))
    Image.fromarray(rgba).save(a)
    rgba[:5, :, 0] = 255  # RGB outside the transparent silhouette has no weight.
    Image.fromarray(rgba).save(b)
    same = compare(a, b, heat)
    assert same["SSIM"] == pytest.approx(1)
    assert same["L1"] == 0
    rgba[10:20, 10:30, 0] += 30
    Image.fromarray(rgba).save(b)
    changed = compare(a, b, heat)
    assert changed["mean_delta_RGB_8bit"] == pytest.approx([15, 0, 0])
    assert changed["L1"] == pytest.approx(5 / 255)
    assert changed["SSIM"] < 1
    rgba[10:20, :, 3] = 0
    Image.fromarray(rgba).save(b)
    assert compare(a, b, heat)["foreground_pixels"] == 400


def test_native_source_pbr_preserves_glTF_shader_and_packed_channels(tmp_path):
    try:
        exe = blender.executable()
    except ValueError:
        pytest.skip("Blender unavailable")
    for f, color in (("albedo", (160, 110, 75)), ("normal", (128, 128, 255)),
                     ("metallic-roughness", (0, 34, 210))):
        Image.new("RGB", (4, 4), color).save(tmp_path / (f + ".png"))
    expr = """
import bpy,sys
from pathlib import Path
sys.path.insert(0,sys.argv[-2])
from workbench.materials import bind_optical_albedo, bind_transferred_pbr
from workbench.contact_fit import clear_sphere
from mathutils.bvhtree import BVHTree
folder=Path(sys.argv[-1])
skin=bpy.data.objects['Cube']
src=bpy.data.materials.new('Source')
src.use_nodes=True
skin.data.materials.clear()
skin.data.materials.append(src)
t=src.node_tree
bs=t.nodes.get('Principled BSDF')
bs.inputs['IOR'].default_value=1.57
normal=t.nodes.new('ShaderNodeNormalMap')
normal.inputs['Strength'].default_value=.91
packed=t.nodes.new('ShaderNodeSeparateColor')
t.links.new(normal.outputs[0],bs.inputs['Normal'])
t.links.new(packed.outputs['Green'],bs.inputs['Roughness'])
t.links.new(packed.outputs['Blue'],bs.inputs['Metallic'])
for name,socket,space in [('color',bs.inputs['Base Color'],'sRGB'),
                          ('normal',normal.inputs['Color'],'Non-Color'),
                          ('mr',packed.inputs[0],'Non-Color')]:
    n=t.nodes.new('ShaderNodeTexImage')
    n.image=bpy.data.images.new(name,4,4)
    n.image.colorspace_settings.name=space
    t.links.new(n.outputs['Color'],socket)
maps=bind_transferred_pbr(skin,src,folder)
dst=skin.data.materials[0]
assert dst!=src
s=dst.node_tree.nodes.get('Principled BSDF')
assert abs(s.inputs['IOR'].default_value-1.57)<1e-6
assert abs(s.inputs['Normal'].links[0].from_node.inputs['Strength'].default_value-.91)<1e-6
assert s.inputs['Metallic'].links[0].from_socket.name=='Blue'
assert s.inputs['Roughness'].links[0].from_socket.name=='Green'
for role,image in maps.items():
    im=bpy.data.images[image]
    assert im.packed_file and im.colorspace_settings.name==('sRGB' if role=='DIFFUSE' else 'Non-Color')
assert set(n.image.name for n in src.node_tree.nodes if n.type=='TEX_IMAGE')=={'color','normal','mr'}
# A globe cutting a flat lid moves posterior; one already clear stays fixed.
plane=BVHTree.FromPolygons([(-1,0,-1),(1,0,-1),(1,0,1),(-1,0,1)],[(0,1,2,3)])
goal,depth=clear_sphere(plane,[0,.1,0],.2,1e-5)
assert .100009 < depth < .10002 and goal[0]==0 and goal[2]==0
assert clear_sphere(plane,goal,.2,1e-5)[1]==0
bind_optical_albedo(skin, folder/'albedo.png',[0,0,0],1)
opt=skin.data.materials[0]
mix=opt.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].links[0].from_node
tex=mix.inputs[0].links[0].from_node
assert tex.extension=='CLIP' and mix.inputs[0].links[0].from_socket.name=='Alpha'
assert mix.inputs[1].is_linked and tex.inputs['Vector'].links[0].from_node.uv_map in skin.data.uv_layers
assert tex.image.packed_file and tex.image.colorspace_settings.name=='sRGB'

"""
    proc = subprocess.run([exe, "-b", "--factory-startup", "-t", "1", "--python-exit-code", "7",
                           "--python-expr", expr, "--", str(Path(__file__).resolve().parents[1]),
                           str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_fold_rays_distinguish_outward_fold_from_back_wall():
    from workbench.construction_diagnostics import front_fold_rays
    patch = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], dtype="f4")
    p = np.vstack((patch, patch + [0, .25, 0]))
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    folded = front_fold_rays(p, np.vstack((tri, tri + 4)), .05)
    assert folded["samples"] == folded["double_hits"] and folded["samples"] > 0
    assert folded["max_separation_world"] == pytest.approx(.25)
    backed = front_fold_rays(p, np.vstack((tri, tri[:, ::-1] + 4)), .05)
    assert backed["double_hits"] == 0


def test_raw_gate_requires_bidirectional_limit_and_resolved_optics_and_folds():
    from workbench.skin_gate import REGIONS, require_geometry
    rows = {k: dict(samples=8, p95_mm=.29, max_mm=.5) for k in REGIONS}
    folds = {k: dict(samples=5, double_hits=0) for k in ("outer eyelids", "outer lip vermilion")}
    optics = {p + s: 0 for p in ("Globe.", "Cornea.") for s in ("L", "R")}
    receipt = dict(mask_version="visible-area-raw-skin-v1", status="awaiting visual review", skin_quads=44576,
                   intersecting_exterior_triangles=0, fitted_to_master=rows, master_to_fitted=rows,
                   frontal_exterior_folds=folds, exterior_optical_triangle_pairs=optics)
    require_geometry(receipt)
    with pytest.raises(ValueError):
        require_geometry({**receipt, "exterior_optical_triangle_pairs": {**optics, "Globe.L": 1}})
    with pytest.raises(ValueError):
        require_geometry({**receipt, "master_to_fitted": {**rows, "brows": dict(samples=8,p95_mm=.35,max_mm=.5)}})


def test_calibration_recovers_cropped_orthographic_frame(tmp_path):
    from PIL import ImageDraw
    from workbench.portrait_parity import front_frame_from_silhouette
    source = Image.new("RGBA", (256,256))
    points = [(82,48),(160,44),(198,85),(180,170),(151,201),(128,216),(86,188),(63,127)]
    ImageDraw.Draw(source).polygon(points, fill=(150,80,50,255))
    target = Image.new("RGB", source.size, (100,100,100))
    ImageDraw.Draw(target).polygon([(round(1.2*x-22),round(1.2*y-30)) for x,y in points], fill=(150,80,50))
    source.save(tmp_path / "source.png")
    target.save(tmp_path / "ref.png")
    frame = front_frame_from_silhouette(tmp_path/"source.png",tmp_path/"ref.png",[0,0,0],1.)
    assert frame["width"] == pytest.approx(1/1.2,abs=.008)
    assert frame["silhouette_p95_pixels"] < 2

def test_visible_transfer_samples_outer_layer_and_respects_receiver_occlusion():
    from workbench.skin_transfer import EmbreeScene, TriangleMesh, visible_correspondence
    triangle = np.array([[-1,-1,0],[1,-1,0],[0,1,0]],dtype="f4")
    receiver = EmbreeScene()
    source = EmbreeScene()
    two = np.array([[0,1,2],[3,4,5]],dtype="i4")
    rec = TriangleMesh(receiver,np.vstack((triangle,triangle-[0,0,.5])).astype("f4"),two)
    src = TriangleMesh(source,np.vstack((triangle,triangle+[0,0,.2])).astype("f4"),two)
    index, hit, bary = visible_correspondence(receiver,source,np.array([[0,0,0],[0,0,-.5]]),
                                              np.array([[0,0,1],[0,0,1]]),np.array([0,1]),2)
    np.testing.assert_array_equal(index,[0])
    np.testing.assert_array_equal(hit,[1])
    np.testing.assert_allclose(bary.sum(1),[1])
