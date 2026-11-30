import json

import numpy as np
import pytest

from workbench.hair_author.photo_fair import angle, fair
from workbench.hair_author.photo_fringe import pathways
from workbench.hair_author.photo_pass import destinations


def test_physical_fairing_retains_tip_and_root_at_unequal_station_spacing():
    t = np.linspace(0, 1, 24) ** 1.6
    q = np.column_stack((t, np.zeros_like(t), 0.05 * np.sin(t * np.pi)))
    q[12, 1] = 0.11
    result, before = fair(q[None].astype("f4"), limit=42)
    np.testing.assert_array_equal(result[:, [0, -1]], q.astype("f4")[None, [0, -1]])
    assert before[0] > 75
    assert angle(result)[0] < 42.1


def test_photo_fringe_cannot_cross_skin_to_reach_an_isolated_dark_island():
    mask = np.zeros((90, 120), bool)
    mask[27:44, 7:102] = True
    mask[61:79, 64:108] = True
    deficit = np.zeros_like(mask)
    deficit[30:41, 77:96] = True
    deficit[64:75, 80:99] = True
    guides = np.array([[[13.0, 34.0]]])
    paths = pathways(
        mask,
        np.zeros_like(mask, dtype=float),
        guides,
        np.ones((1, 1), bool),
        deficit,
        8,
        np.random.default_rng(11),
    )
    assert paths
    for anchor, path in paths:
        assert anchor == 0
        assert 27 <= path[:, 1].min() <= path[:, 1].max() < 44
        assert path[-1, 0] >= 74


def test_sibling_output_must_never_contain_a_protected_head(tmp_path):
    configs = dict(
        neutral=str(tmp_path / "face" / "poses" / "neutral.npz"),
        baseline_hair=str(tmp_path / "old-groom"),
        pack=str(tmp_path / "photos"),
        floor=str(tmp_path / "floor"),
    )
    case = tmp_path / "input.json"
    case.write_text(json.dumps(configs))
    for output in [tmp_path, tmp_path / "face", tmp_path / "old-groom" / "new"]:
        with pytest.raises(ValueError):
            destinations(case, output)
    _, face, chosen = destinations(case, tmp_path / "new-groom")
    assert face == tmp_path / "face"
    assert chosen.is_dir()


def test_corresponding_lock_controls_cannot_cut_through_the_visible_face():
    from workbench.hair_author.photo_section import reconstruct

    cams = [
        dict(projection=[[1000, 0, 0, 13], [0, 1000, 0, 13]], toward_camera=[0, 0, 1]),
        dict(
            projection=[[800, 0, -600, 13], [0, 1000, 0, 13]],
            toward_camera=[0.6, 0, 0.8],
        ),
    ]
    obs = np.array([[[12, 7], [12, 11], [12, 15], [12, 19]]] * 2)
    depth = [np.full((30, 30), 0.006), np.full((30, 30), -1.0)]
    visible, triangulated = reconstruct(obs, cams, depth)
    assert np.all(triangulated[:, 2] < 0.006)
    assert np.min(visible[:, 2]) >= 0.007999


def test_skin_donor_distinguishes_a_dark_wisp_from_a_genuinely_darker_cheek():
    from workbench.hair_author.photo_underlay import localized_donor

    donor = np.full((256, 256, 3), [187, 136, 112], "u1")
    current = np.full_like(donor, [154, 111, 90])
    current[70:125, 90:99] = [55, 44, 36]
    patch, gains = localized_donor(current, donor)
    assert patch[95, 94, 0] > 0.96
    assert patch[190, 130, 0] == 0
    repaired = donor[95, 94] * gains[95, 94]
    np.testing.assert_allclose(repaired, current[190, 130], atol=2)


def test_sampling_control_creates_its_own_directory_and_keeps_the_native_grid(
    tmp_path, monkeypatch
):
    from PIL import Image
    from workbench.hair_author import photo_capture

    case = dict(
        neutral=str(tmp_path / "face" / "poses" / "neutral.npz"),
        floor=str(tmp_path / "face-floor"),
        baseline_hair=str(tmp_path / "hair-floor"),
        cameras=str(tmp_path / "cameras.json"),
        pack=str(tmp_path / "photo"),
    )
    casefile = tmp_path / "case.json"
    casefile.write_text(json.dumps(case))
    ref = tmp_path / "photo" / "normalized"
    ref.mkdir(parents=True)
    Image.new("RGB", (21, 21)).save(ref / "front.png")

    def native(face, groom, dst, opts):
        assert str(groom) == case["baseline_hair"]
        assert opts["resolution"] == 42
        (dst / "overcast").mkdir()
        for suffix in (".png", "-alpha.png"):
            Image.new("RGBA", (42, 42)).save(dst / "overcast" / ("front" + suffix))

    monkeypatch.setattr(photo_capture, "render", native)
    out = tmp_path / "candidate"
    photo_capture.capture(casefile, out, "control", labels=["front"])
    assert Image.open(out / "registered-floor/overcast/front.png").size == (21, 21)
    assert not (out / "sampling-control.json").exists()
