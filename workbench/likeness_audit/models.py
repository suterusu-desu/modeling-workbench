"""Explicit weight preparation. Character assets never enter this module."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

CACHE = Path.home() / ".cache" / "workbench-likeness"
AURA = "https://huggingface.co/fal/AuraFace-v1/resolve/af6d057c9b0ec4071d4c49c80e3539258798b609/"
DINO = "https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/"
FILES = {
    "aura.onnx": (
        AURA + "glintr100.onnx",
        "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60",
    ),
    "face.task": (
        "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/cfb66f449dc5cb9f8dada3d52174d4cdae1c9ef1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "dino/model.safetensors": (
        DINO + "model.safetensors",
        "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    ),
    "dino/config.json": (
        DINO + "config.json",
        "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    ),
    "squeezenet.pth": (
        "https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth",
        "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",
    ),
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(cache=CACHE):
    from concurrent.futures import ThreadPoolExecutor

    def fetch(item):
        name, (url, expected) = item
        out = Path(cache) / name
        if expected and out.exists() and digest(out).startswith(expected):
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            with urlopen(url, timeout=80) as res, temp.open("wb") as f:
                while chunk := res.read(1 << 20):
                    f.write(chunk)
            if expected and not digest(temp).startswith(expected):
                raise ValueError(f"Weight checksum mismatch for {name}")
            os.replace(temp, out)
        finally:
            temp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, FILES.items()))


if __name__ == "__main__":
    prepare()
