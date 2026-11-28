from fractions import Fraction
import numpy as np
from PIL import Image
from workbench.metahuman.movies import encode, soundtrack
from workbench.metahuman.groom import smooth
from workbench.metahuman.performance import beat


def test_acting_envelopes_return_to_rest():
    assert beat(1.4, 1.5, 1.9, 2.7, 3.1) == 0
    assert beat(2.2, 1.5, 1.9, 2.7, 3.1) == 1
    assert beat(3.2, 1.5, 1.9, 2.7, 3.1) == 0
    np.testing.assert_array_equal(
        smooth(np.array([-1.0, 0.0, 0.5, 1.0, 2.0])), [0, 0, 0.5, 1, 1]
    )


def test_decode_timestamps_and_dialogue(tmp_path):
    import wave

    path = tmp_path / "line.wav"
    x = np.arange(4410) / 22050
    with wave.open(str(path), "wb") as s:
        s.setparams((1, 2, 22050, 0, "NONE", ""))
        s.writeframes((np.sin(2 * np.pi * 538 * x) * 15000).astype("<i2").tobytes())
    audio = soundtrack(path)
    assert np.all(audio[:216000] == 0)
    assert np.ptp(audio[216000:225000]) > 0.2
    short = audio[216000 : 216000 + 960 * 10]
    frames = [Image.new("RGB", (32, 32), (20 * i, 0, 0)) for i in range(10)]
    receipt = encode(tmp_path / "sound.mp4", frames, 50, short)
    assert receipt["frames"] == 10 and receipt["decoded_audio_correlation"] > 0.97
    assert encode(tmp_path / "slow.mp4", frames, Fraction(25, 2))["duration"] == 0.8
