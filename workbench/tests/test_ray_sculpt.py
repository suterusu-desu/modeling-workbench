import numpy as np
import pytest

pytest.importorskip("scipy")
from workbench.metahuman.ray_sculpt import camera, solve
from workbench.tripo_workflow import packs


def test_native_centimetres_recovered_from_locked_pixel_rays(tmp_path):
    views = {
        k: {"angles": [yaw, 4.0]}
        for k, yaw in (("front", 0), ("left", 90), ("right", -87))
    }
    cameras = {v: {"px_per_m": 3500, "translation_px": [600, 630]} for v in views}
    baseline = np.array([2, 10, 161.7])
    goal = baseline + [0.11, 0.07, -0.14]

    def observe(k):
        m, offset = camera(views[k], cameras[k])
        return (m @ goal + offset).tolist()

    (tmp_path / "photography-inspect").mkdir()
    packs.write(tmp_path / "photography-inspect/cameras.json", cameras)
    packs.write(tmp_path / "sculpt-photography.json", {"views": views})
    packs.write(
        tmp_path / "inspect-ue.json",
        {"asset": "test", "landmarks": [baseline.tolist()]},
    )
    handle = {
        "index": 0,
        "region": "upper lid",
        "pixels": {k: observe(k) for k in views},
        "bounds_mm": [[-3] * 3, [3] * 3],
    }
    packs.write(tmp_path / "ray-observations.json", {"handles": [handle]})
    solve(tmp_path)
    assert np.allclose(
        packs.read(tmp_path / "sculpt-targets.json")["targets"][0]["target_cm"], goal
    )
    handle["pixels"] = {"front": observe("front")}
    packs.write(tmp_path / "ray-observations.json", {"handles": [handle]})
    with pytest.raises(ValueError, match="independent rays"):
        solve(tmp_path)
