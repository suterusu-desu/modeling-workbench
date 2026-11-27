import numpy as np
import pytest
from PIL import Image
from workbench import motion, reopen_poses, trials, overlap_views


def test_reopen_rejects_changed_connectivity_and_missing_mesh():
    capture={'0::skin::co':np.eye(3),'0::skin::tri':np.array([[0,1,2]])}
    changed={**capture,'0::skin::tri':np.array([[0,2,1]])}
    with pytest.raises(ValueError,match='polygon witness'):
        reopen_poses.compare(capture,changed)
    with pytest.raises(ValueError,match='Mismatched'):
        reopen_poses.compare(capture,{})
    perturbed={**capture,'0::skin::co':capture['0::skin::co']+.01}
    assert not reopen_poses.compare(capture,perturbed)['passed']


def test_slow_review_reuses_real_samples_and_decodes(tmp_path):
    paths=[]
    for k,color in enumerate(['black','red','white']):
        f=tmp_path/f'{k}.png'
        Image.new('RGB',(64,48),color).save(f)
        paths.append(f)
    options={'fps':12,'close':.25,'hold':.25,'reopen':.25,'rest':.25}
    one=motion.encode({'baseline':paths,'candidate':paths},[0.,.5,1.],tmp_path/'normal.mp4',**options)
    slow=motion.encode({'baseline':paths,'candidate':paths},[0.,.5,1.],tmp_path/'slow.mp4',speed=.25,**options)
    assert len(slow['source_indices'])==4*len(one['source_indices'])
    assert set(slow['source_indices'])=={0,1,2}


def test_trial_forks_scene_and_round_trips_evaluated_poses(tmp_path):
    import subprocess
    from workbench import blender
    try:
        executable = blender.executable()
    except (FileNotFoundError, RuntimeError):
        pytest.skip("Blender is unavailable")
    source = tmp_path / "accepted.blend"
    capture = tmp_path / "pose.npz"
    subprocess.run([executable, "--factory-startup", "-b", "-t", "1",
                    "--python-exit-code", "7", "--python-expr",
                    "import bpy,sys; o=bpy.data.objects['Cube']; o.shape_key_add(name='Basis'); "
                    "k=o.shape_key_add(name='lift'); k.data[0].co.z+=.25; "
                    "bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])", "--", str(source)],
                   check=True, capture_output=True, timeout=60)
    stamp = trials.fingerprint(source)
    native = trials.begin(source, tmp_path / "trial")
    controls = {"shape_keys":{"object":"Cube","keys":["lift"]}}
    poses = {"0":{"lift":0}, "1":{"lift":1}}
    trials.run_native(native, "from workbench.reopen_poses import evaluate,save; "
                      f"save(sys.argv[-1],evaluate(['Cube'],{poses!r},{controls!r}))", [capture])
    with np.load(capture) as measured:
        assert np.isclose(np.max(abs(measured['1::Cube::co']-measured['0::Cube::co'])), .25)
    assert reopen_poses.verify(native, capture, ["Cube"], poses, controls)["passed"]
    assert trials.fingerprint(source) == stamp
    with pytest.raises(FileExistsError):
        trials.begin(source, native.parent)
