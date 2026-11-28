import hashlib
import json
from fractions import Fraction

import numpy as np
from PIL import Image

import pytest

from workbench.metahuman.direct_transfer import prepare


def test_prepare_only_copies_inputs_into_separate_material_case(tmp_path):
    baseline, trial = tmp_path / "approved", tmp_path / "trial"
    baseline.mkdir()
    trial.mkdir()
    dna = b"locked head"
    sha = hashlib.sha256(dna).hexdigest()
    case = {"dna_name": "head.dna", "approved_dna_sha256": sha}
    (baseline / "head.dna").write_bytes(dna)
    (baseline / "native-replay.json").write_text(json.dumps({"dna_sha256": sha}))
    for name in (
        "audio.wav",
        "speech.json",
        "performance.npz",
        "performance.json",
        "anatomy.json",
        "input/export.json",
        "lookdev/source-registration.json",
        "lookdev/registration.json",
        "appearance/eyeLeft.png",
        "appearance/eyeRight.png",
    ):
        path = baseline / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    for name in ("poses", "ue-dcc-export", "lookdev/ue-graphs"):
        (baseline / name).mkdir(parents=True)
    (baseline / "appearance/groom.npz").touch()
    (baseline / "lookdev/skin-hair-mask.png").touch()
    prepare(trial, baseline, case)
    assert (trial / "head.dna").read_bytes() == dna
    assert (trial / "poses").resolve() == baseline / "poses"
    assert not (trial / "appearance/groom.npz").exists()
    assert not (trial / "lookdev/skin-hair-mask.png").exists()
    assert (
        json.loads((trial / "appearance/material.json").read_text())["transfer"]
        == "direct-cage"
    )
    with pytest.raises(ValueError, match="separate sibling"):
        prepare(baseline, baseline, case)
    (baseline / "head.dna").write_bytes(b"different character")
    with pytest.raises(ValueError, match="approved digest"):
        prepare(trial, baseline, case)


def test_quarter_speed_keeps_every_audio_sample(tmp_path):
    from workbench.metahuman.movies import encode

    frames = [Image.new("RGB", (32, 32), (16 * i, 80, 100)) for i in range(5)]
    t = np.arange(19200) / 48000
    wave = (0.2 * np.sin(2 * np.pi * (200 * t + 100 * t**2))).astype("f4")
    report = encode(tmp_path / "slow.mp4", frames, Fraction(25, 2), wave)
    assert report["duration"] == pytest.approx(0.4)
    assert report["frames"] == 5 and report["decoded_audio_correlation"] > 0.97
