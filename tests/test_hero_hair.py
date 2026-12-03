import json

import numpy as np
import pytest
from PIL import Image

from workbench.cli import parser
from workbench.hair_import.asset_pipeline import assert_clearance, stage
from workbench.hair_import.asset_scene import load_case, private_path
from workbench.hair_import.channels import normalize, uv_transform
from workbench.hair_import.conform import landmark_offsets
from workbench.hair_import.lss_delivery import guide_points, subdivide
from workbench.trials import run_native


def atlas(root, axis="+v"):
    u, v = np.meshgrid(np.arange(32), np.arange(32))
    ramp = ({"-v": 31 - v, "+v": v, "+u": u, "-u": 31 - u}[axis] * 8).astype("u1")
    packed = np.stack((ramp, np.full_like(ramp, 255), 31 - ramp // 8), axis=-1)
    Image.fromarray(packed).save(root / "packed.png")
    Image.new("RGB", (32, 32), (128, 220, 230)).save(root / "normal.png")
    return {
        "alpha": {"file": str(root / "packed.png"), "component": "G"},
        "root": {"file": str(root / "packed.png"), "component": "R"},
        "normal": str(root / "normal.png"),
    }


@pytest.mark.parametrize("axis", ["-v", "+v", "-u", "+u"])
def test_atlas_and_uv_transform_together(tmp_path, axis):
    out = tmp_path / "normalized"
    result = normalize(atlas(tmp_path, axis), out)
    assert result["source_axis"] == axis and result["observed_after"] == "-v"
    q = np.array([[5, 9], [13, 20], [0, 0], [31, 31]])
    p = (uv_transform(q / 31, axis) * 31).round().astype(int)
    original = np.asarray(Image.open(tmp_path / "packed.png"))
    mapped = np.asarray(Image.open(out / "root.png"))
    np.testing.assert_array_equal(
        original[q[:, 1], q[:, 0], 0], mapped[p[:, 1], p[:, 0]]
    )
    if axis == "-v":
        assert Image.open(out / "normal.png").getpixel((0, 0)) == (128, 35, 230)


def test_artist_conform_and_polyline_transport_preserve_source():
    src = np.vstack((np.zeros(3), np.eye(3)))
    p = np.array([[0.0, 0, 0], [0.03, 0.01, 0], [0.05, 0.005, 0.03]])
    delta = np.array([0.01, 0.02, -0.02])
    np.testing.assert_allclose(
        landmark_offsets(p, src, src + delta), np.tile(delta, (len(p), 1)), atol=1e-9
    )
    r = np.array([0.4, 0.3, 0.01])
    x, y = subdivide(p, r, 9)
    for v, radius in zip(p, r, strict=True):
        assert np.any((np.linalg.norm(x - v, axis=1) < 1e-7) & np.isclose(y, radius))
    x2, _ = guide_points(x, y, 4)
    np.testing.assert_allclose(x2[[0, -1]], p[[0, -1]])
    assert_clearance(
        {"hair": {"turn": {"native_root_exits": 12, "shaft_contacts": 0}}}, ["turn"]
    )
    with pytest.raises(ValueError, match="turn"):
        assert_clearance(
            {"hair": {"turn": {"radius_contacts_after_emergence": 1}}}, ["turn"]
        )


def test_private_external_sources_and_cli(tmp_path):
    repo = tmp_path / "code"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside Git"):
        private_path(repo / "hair.abc")
    cfg = {
        "poses": dict.fromkeys(
            ("neutral", "turn", "tilt", "speech", "blink"), "poses.npz"
        ),
        "layers": [
            {
                "name": "Groom",
                "role": "strands",
                "objects": ["One"],
                "source": str(repo / "hair.abc"),
            }
        ],
    }
    case = tmp_path / "case.json"
    case.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="outside Git"):
        load_case(case)
    assert parser().parse_args(["hero-hair", "verify", str(case)]).recipe == case


def blender_required():
    from workbench.blender import executable

    try:
        executable()
    except ValueError:
        pytest.skip("Requires headless Blender")


def test_photo_masks_only_trim_visible_follicles(tmp_path):
    from workbench.hair_import.corridors import Skin
    from workbench.hair_import.photo_mask import sample_masks

    xyz = np.array(
        [
            [-1, -1, 0],
            [1, -1, 0],
            [1, 1, 0],
            [-1, 1, 0],
            [-1, -1, -0.1],
            [1, -1, -0.1],
            [1, 1, -0.1],
        ]
    )
    skin = Skin(xyz, np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]]))
    cam = {
        "size": [16, 16],
        "toward_camera": [0, 0, 1],
        "projection": [[7.0, 0, 0, 8], [0, 7.0, 0, 8]],
    }
    image = np.zeros((16, 16), "uint8")
    image[:, 8:] = 255
    path = tmp_path / "density.png"
    Image.fromarray(image).save(path)
    feet = np.array([[-0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.7, -0.1]])
    keep = sample_masks(
        skin, feet, np.array([1, 0, 2]), {"front": cam}, {"front": path}
    )
    np.testing.assert_array_equal(keep, [0, 1, 1])


def test_real_card_formats_and_external_actor_deployment(tmp_path):
    blender_required()
    # The artist donor is independent of the recipient. Reopen each published
    # interchange format through the same object selector used by the CLI.
    fixture = """
import bpy,numpy as np
from pathlib import Path
from workbench.hair_import.interchange import _open,card_checks
from workbench.hair_import.studio import select_only
root=Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=.06)
head=bpy.context.object;head.name='Recipient'
m=head.data;m.calc_loop_triangles()
t=np.array([tuple(f.vertices) for f in m.loop_triangles]);v=np.array([tuple(a.co) for a in m.vertices])
uv=np.array([[m.uv_layers.active.data[j].uv[:] for j in f.loops] for f in m.loop_triangles])
np.savez(root/'head.npz',xyz=v,triangles=t,uv=uv,head=v)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'actor.blend'))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_plane_add(size=.018,location=(0,0,.032));o=bpy.context.object;o.name='ArtistCard'
mat=bpy.data.materials.new('Artist fiber');mat.use_nodes=True;o.data.materials.append(mat)
select_only([o]);bpy.ops.wm.save_as_mainfile(filepath=str(root/'donor.blend'))
bpy.ops.export_scene.gltf(filepath=str(root/'donor.glb'),use_selection=True,export_tangents=True)
bpy.ops.export_scene.fbx(filepath=str(root/'donor.fbx'),use_selection=True)
bpy.ops.wm.alembic_export(filepath=str(root/'donor.abc'),selected=True,start=1,end=1,as_background_job=False)
for ext in ('blend','fbx','glb','abc'):
    objs=_open(root/('donor.'+ext),['ArtistCard'])
    assert len(objs)==1 and card_checks(objs[0].data)['triangles']==2,ext
"""
    run_native(None, fixture, [tmp_path], threads=1)
    inputs = atlas(tmp_path)
    from workbench.hair_import.studio import VIEWS

    cameras = {}
    for view, angle in zip(VIEWS, [0, 45, 90, -45, -90, 180], strict=True):
        a = np.deg2rad(angle)
        cameras[view] = {
            "size": [32, 32],
            "pixel_scale_per_m": 350,
            "toward_camera": [np.sin(a), -np.cos(a), 0],
            "projection": [[350 * np.cos(a), 350 * np.sin(a), 0, 16], [0, 0, -350, 16]],
        }
        Image.new("RGB", (32, 32), "gray").save(tmp_path / (view + ".png"))
    (tmp_path / "cameras.json").write_text(json.dumps(cameras))
    cfg = {
        "actor": "actor.blend",
        "head_object": "Recipient",
        "surface": "head.npz",
        "poses": dict.fromkeys(
            ("neutral", "turn", "tilt", "speech", "blink"), "head.npz"
        ),
        "rigid_vertices": list(range(8)),
        "layers": [
            {
                "name": "ScalpCards",
                "role": "cards",
                "objects": ["ArtistCard"],
                "source": "donor.glb",
                "edits": [
                    {
                        "name": "Ear tuck",
                        "method": "brush",
                        "center_m": [0, 0, 0.032],
                        "radius_m": 0.05,
                        "delta_m": [0, 0, 0.001],
                    }
                ],
            }
        ],
        "card_maps": inputs,
        "card_optics": {"Roughness": 0.34, "Coat Weight": 0.055},
        "samples": 1,
        "cameras": "cameras.json",
        "references": ".",
    }
    path = tmp_path / "case.json"
    path.write_text(json.dumps(cfg))
    root, cfg = load_case(path)
    for act in ("import", "edit", "verify", "export", "review"):
        stage(act, path, root, cfg, 2)
    report = json.loads((root / "deployment/card-readback.json").read_text())
    assert (
        report["triangles"] == 2
        and report["primitives"][0]["geometric_axis_positive_fraction"] == 1
    )
    assert not (root / "deployment/groom.glb").exists()
    optics = json.loads((root / "qualified/objects.json").read_text())["ArtistCard"][
        "card_optics"
    ]
    assert next(iter(optics.values()))["Roughness"] == pytest.approx(0.34)
    assert (
        len(json.loads((root / "canonical.json").read_text())["reference_images"]) == 6
    )


def test_native_blender_geometry_nodes_groom_keeps_artist_source(tmp_path):
    blender_required()
    fixture = """
import bpy,numpy as np
from workbench.hair_import.asset_scene import hair_curves
from workbench.hair_import.facial_studio import make_curves
from workbench.hair_import.interchange import curve_points
from workbench.hair_import.studio import strand_material
bpy.ops.wm.read_factory_settings(use_empty=True)
xyz=np.array([[0,0,0],[0,.01,.02],[0,.02,.035]],'f4')
groom=make_curves('ArtistGuide',np.array([3]),xyz,np.array([.0001,.00008,.00001]),strand_material())
bpy.ops.mesh.primitive_plane_add();obj=bpy.context.object;obj.name='BGENExport'
tree=bpy.data.node_groups.new('Artist groom output','GeometryNodeTree')
tree.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
tree.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
node=tree.nodes.new('GeometryNodeObjectInfo');node.inputs['Object'].default_value=groom
out=tree.nodes.new('NodeGroupOutput');tree.links.new(node.outputs['Geometry'],out.inputs[0])
obj.modifiers.new('BGEN export','NODES').node_group=tree
native=hair_curves(obj)
assert native.name=='BGENExport' and native.type=='CURVES' and obj.hide_render
n,p=curve_points(native.data);assert n.tolist()==[3] and np.array_equal(p,xyz)
from workbench.hair_import.studio import select_only
from workbench.hair_import.interchange import _open
from pathlib import Path
cache=Path(sys.argv[-1])/'groom.abc'
select_only([native]);bpy.ops.wm.alembic_export(filepath=str(cache),selected=True,start=1,end=1,as_background_job=False)
loaded=_open(cache)
assert len(loaded)==1
reopened=hair_curves(loaded[0])
n,p=curve_points(reopened.data)
assert n.tolist()==[3] and np.allclose(p,xyz,atol=1e-7)
"""
    run_native(None, fixture, [tmp_path], threads=1)
