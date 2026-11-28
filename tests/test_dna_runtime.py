import numpy as np

from workbench.metahuman.runtime import Surface, controls, envelope


def test_asymmetric_timing_and_gaze():
    assert [envelope(t) for t in (-0.1, 0, 0.08, 0.1, 0.115, 0.3)] == [0, 0, 1, 1, 1, 0]
    assert abs(envelope(0.04) - 0.5) < 1e-12
    assert abs(envelope(0.1975) - 0.5) < 1e-12
    for frame in range(1, 104):
        assert np.isclose(
            controls(frame)["CTRL_expressions.eyeBlinkR"],
            controls(frame - 1)["CTRL_expressions.eyeBlinkL"],
        )
    assert controls(43)["CTRL_expressions.eyeCheekRaiseL"] > 0
    assert controls(20)["CTRL_expressions.eyeLookLeftL"] > 0
    assert controls(99)["CTRL_expressions.eyeLookRightL"] > 0


def test_correctives_are_applied_before_joint_transforms():
    skin = Surface.__new__(Surface)
    skin.rest = np.array([[1.0, 0, 0], [2.0, 0, 0]])
    skin.correctives = [(0, [0], np.array([[1.0, 0, 0]]))]
    skin.vertices = np.array([0])
    skin.joints = np.array([0])
    skin.weights = np.ones(1)
    skin.total = np.array([1.0, 0])
    rotate = np.eye(4)[None]
    rotate[0, :2, :2] = [[0, -1], [1, 0]]
    np.testing.assert_allclose(skin.deform(rotate, [0.5]), [[0, 1.5, 0], [2, 0, 0]])


def test_blender_reprojects_color_and_rotates_tangent_normal(tmp_path):
    import pytest
    from PIL import Image

    from workbench import blender, trials

    try:
        blender.executable()
    except (FileNotFoundError, RuntimeError):
        pytest.skip("Blender is unavailable")
    # Source U follows +X. Rotate the receiver UVs so +X is its -V tangent.
    code = """
import bpy
from workbench.metahuman.cage_project import bake_skin
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_plane_add()
source = bpy.context.object
mat = bpy.data.materials.new("Test source")
mat.use_nodes = True
source.data.materials.append(mat)
t = mat.node_tree
shader = t.nodes["Principled BSDF"]
uv = t.nodes.new("ShaderNodeTexCoord")
split = t.nodes.new("ShaderNodeSeparateXYZ")
t.links.new(uv.outputs["UV"],split.inputs[0])
t.links.new(split.outputs["X"],shader.inputs["Base Color"])
bump = t.nodes.new("ShaderNodeNormalMap")
bump.inputs["Color"].default_value=(.8,.5,.9,1)
t.links.new(bump.outputs[0],shader.inputs["Normal"])
receiver = source.copy()
receiver.data = source.data.copy()
bpy.context.scene.collection.objects.link(receiver)
receiver.location.z = -.001
for value in receiver.data.uv_layers.active.uv:
    u,v = value.vector
    value.vector = (v,1-u)
bake_skin(source,receiver,sys.argv[-1],size=64,reach_m=.005)
"""
    trials.run_native(None, code, [tmp_path], timeout=60)
    color = np.asarray(Image.open(tmp_path / "albedo.png").convert("RGB"))
    normal = np.asarray(Image.open(tmp_path / "normal.png").convert("RGB"))
    assert color[48, 32, 0] - int(color[16, 32, 0]) > 55
    assert abs(int(normal[32, 32, 0]) - 128) < 4
    assert normal[32, 32, 1] < 65 and normal[32, 32, 2] > 220
