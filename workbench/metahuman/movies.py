"""Encode real-time sound and quarter-speed native-pixel acting callouts."""

import json
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample_poly

from .media import dialogue, rgb
from .performance import COUNT, FPS


def soundtrack(path):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError("Expected a mono PCM16 dialogue recording")
        src = (
            np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(
                "f4"
            )
            / 32768
        )
        rate = source.getframerate()
    common = np.gcd(48000, rate)
    line = resample_poly(src, 48000 // common, rate // common)
    audio = np.zeros(COUNT * 48000 // FPS, "f4")
    start = int(4.5 * 48000)
    audio[start : start + len(line)] = line
    return audio


def encode(path, frames, rate, audio=None):
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as mux:
        v = mux.add_stream("libx264", rate=rate)
        v.pix_fmt = "yuv420p"
        v.options = {"crf": "16", "preset": "fast"}
        if audio is not None:
            a = mux.add_stream("aac", rate=48000)
            a.layout = "mono"
            a.bit_rate = 128000
        for i, im in enumerate(frames):
            if i == 0:
                v.width, v.height = im.size
            for pkt in v.encode(av.VideoFrame.from_image(im)):
                mux.mux(pkt)
            if audio is not None:
                block = int(Fraction(48000, 1) / rate)
                sample = av.AudioFrame.from_ndarray(
                    audio[None, i * block : (i + 1) * block].copy(),
                    format="fltp",
                    layout="mono",
                )
                sample.sample_rate = 48000
                sample.time_base = Fraction(1, 48000)
                sample.pts = i * block
                for pkt in a.encode(sample):
                    mux.mux(pkt)
        for pkt in v.encode():
            mux.mux(pkt)
        if audio is not None:
            for pkt in a.encode():
                mux.mux(pkt)
    with av.open(str(path)) as verify:
        times = np.array([float(f.pts * f.time_base) for f in verify.decode(video=0)])
        if len(times) != i + 1 or not np.allclose(
            times, np.arange(i + 1) / float(rate)
        ):
            raise ValueError(f"Incorrect video timestamps in {path}")
    result = dict(
        frames=len(times),
        fps=float(rate),
        duration=(i + 1) / float(rate),
        audio=audio is not None,
    )
    if audio is not None:
        with av.open(str(path)) as verify:
            decoded = np.concatenate(
                [f.to_ndarray().flatten() for f in verify.decode(audio=0)]
            )
        corr = np.corrcoef(decoded[: len(audio)], audio)[0, 1]
        if corr < 0.97:
            raise ValueError(f"Dialogue decoding or sync mismatch: {corr}")
        result["decoded_audio_correlation"] = float(corr)
    return result


def movies(root, full_slow=False):
    root = Path(root)
    audio = soundtrack(dialogue(root))
    info = {}
    for view in ("front", "three-quarter"):
        frames = (rgb(root / "frames" / view / f"{i:04}.png") for i in range(COUNT))
        info[view] = encode(root / (view + ".mp4"), frames, FPS, audio)
    calls = [
        ("Blink", 40, 65, (145, 214, 489, 390)),
        ("Suspicion", 75, 115, (145, 172, 489, 348)),
        ("Half-smirk", 149, 196, (140, 338, 484, 514)),
        ("Articulation", 228, 274, (140, 347, 484, 523)),
        ("Recoil", 322, 363, (140, 220, 484, 396)),
    ]

    def callouts():
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
        for label, start, stop, crop in calls:
            for i in range(start, stop):
                canvas = Image.new("RGB", (688, 207), (33, 34, 36))
                for j, view in enumerate(("front", "three-quarter")):
                    im = rgb(root / "frames" / view / f"{i:04}.png")
                    # Scale the crop to the actual master resolution, preserving one texel per pixel at 640.
                    box = tuple(round(v * im.width / 640) for v in crop)
                    piece = im.crop(box)
                    if piece.size != (344, 176):
                        piece = piece.resize((344, 176), Image.Resampling.LANCZOS)
                    canvas.paste(piece, (344 * j, 0))
                    ImageDraw.Draw(canvas).text(
                        (344 * j + 7, 179),
                        f"{label}  ·  {view}",
                        font=font,
                        fill="white",
                    )
                # H.264 4:2:0 needs even height.
                frame = canvas.crop((0, 0, 688, 206))
                if i == calls[0][1]:
                    frame.save(root / "quarter-speed-poster.jpg", quality=94)
                yield frame

    if full_slow:

        def paired_frames():
            for frame in range(COUNT):
                views = [
                    rgb(root / "frames" / v / f"{frame:04}.png")
                    for v in ("front", "three-quarter")
                ]
                canvas = Image.new(
                    "RGB", (sum(im.width for im in views), views[0].height)
                )
                canvas.paste(views[0])
                canvas.paste(views[1], (views[0].width, 0))
                if frame == 0:
                    canvas.save(root / "quarter-speed-poster.jpg", quality=94)
                yield canvas

        info["quarter-speed"] = encode(
            root / "quarter-speed.mp4",
            paired_frames(),
            Fraction(FPS, 4),
            resample_poly(audio, 4, 1),
        )
    else:
        info["quarter-speed"] = encode(
            root / "quarter-speed.mp4", callouts(), Fraction(FPS, 4)
        )
    if (root / "blink-macro").is_dir():
        frames = (rgb(root / "blink-macro" / f"{i:04}.png") for i in range(43, 64))
        info["blink-macro"] = encode(root / "blink-macro.mp4", frames, Fraction(FPS, 4))
    (root / "movies.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    import sys

    movies(sys.argv[1])
