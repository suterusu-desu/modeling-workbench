"""Let Python open Unicode paths and OpenCV decode the original bytes."""

from pathlib import Path


def imread(path, flags=1):
    import cv2
    import numpy as np

    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags) if data else None


def imwrite(path, image, params=()):
    import cv2

    target = Path(path)
    ok, encoded = cv2.imencode(target.suffix, image, list(params))
    if ok:
        target.write_bytes(encoded.tobytes())
    return ok
