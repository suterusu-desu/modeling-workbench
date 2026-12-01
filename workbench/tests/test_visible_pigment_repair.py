import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
pytest.importorskip("embreex")
from workbench.metahuman.portrait_repair import repair
from workbench.tripo_workflow import packs


def test_visible_pigment_repair_leaves_alpha_and_surroundings_exact(tmp_path):
    root = tmp_path / "candidate"
    floor = tmp_path / "head"
    prior = tmp_path / "prior"
    for stage in (root, floor, prior):
        (stage / "lookdev").mkdir(parents=True)
    xyz = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="f4")
    tri = np.array([[0, 1, 2], [0, 2, 3]], dtype="i4")
    np.savez(floor / "lookdev/surface.npz", xyz=xyz, triangles=tri, uv=xyz[tri, :2])
    packs.write(root / "case.json", {"floor": str(floor), "previous": str(prior)})
    packs.write(
        root / "studio-cameras.json",
        {
            "front": {
                "projection": [[90, 0, 0, 0], [0, -90, 0, 90]],
                "toward_camera": [0, 0, 1],
                "size": [91, 91],
            }
        },
    )
    packs.write(
        root / "pigment-traces.json",
        {"view": "front", "strokes": [[[45, 34], [45, 57]]], "width_px": 5},
    )
    im = np.full((91, 91, 4), 127, "u1")
    im[:, :, 3] = np.arange(91, dtype="u1")
    im[34:58, 44:47, :3] = 42
    Image.fromarray(im).save(prior / "lookdev/skin-albedo.png")
    repair(root)
    out = np.array(Image.open(root / "lookdev/skin-albedo.png"))
    mask = np.array(Image.open(root / "lookdev/bridge-repair-mask.png")) > 0
    assert np.array_equal(out[:, :, 3], im[:, :, 3])
    assert np.array_equal(out[~mask], im[~mask])
    assert out[45, 45, 0] > im[45, 45, 0]
