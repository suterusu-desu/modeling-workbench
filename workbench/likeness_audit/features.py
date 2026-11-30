"""Frozen local observations. No fitting of recognition or perceptual model parameters."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .models import CACHE, FILES, digest

JAW = [
    234,
    93,
    132,
    58,
    172,
    136,
    150,
    149,
    176,
    148,
    152,
    377,
    400,
    378,
    379,
    365,
    397,
    288,
    361,
    323,
    454,
]
FIVE = [468, 473, 1, 61, 291]
ARC_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    np.float32,
)


def rgb(path):
    with Image.open(path).convert("RGBA") as im:
        bg = Image.new("RGBA", im.size, (204, 204, 204, 255))
        return np.array(Image.alpha_composite(bg, im).convert("RGB"))


def similarity(a, b):
    """Least-squares 2D similarity without reflection, for camera alignment only."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(ac.T @ bc)
    sign = np.array([1, np.linalg.det(u @ vt)])
    r = ((u * sign) @ vt) * np.sum(s * sign) / np.sum(ac * ac)
    return np.column_stack((r.T, b.mean(0) - a.mean(0) @ r))


class Landmarks:
    def __init__(self, cache=CACHE):
        import mediapipe as mp

        self.mp = mp
        opt = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(cache / "face.task")
            ),
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.45,
        )
        self.net = mp.tasks.vision.FaceLandmarker.create_from_options(opt)

    def __call__(self, image):
        obs = self.net.detect(
            self.mp.Image(
                image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)
            )
        )
        if not obs.face_landmarks:
            return None
        return np.asarray(
            [
                (q.x * image.shape[1], q.y * image.shape[0])
                for q in obs.face_landmarks[0]
            ]
        )

    def close(self):
        self.net.close()


class Measurements:
    def __init__(self, cache=CACHE):
        import torch
        import onnxruntime as ort
        import lpips
        import torchvision
        from transformers import Dinov2Model

        self.torch = torch
        self.hashes = {k: digest(cache / k) for k in FILES}
        if any(self.hashes[k] != expected for k, (_, expected) in FILES.items()):
            raise ValueError(
                "Local observation model differs from its signed source digest"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the learned metrics")
        ort.preload_dlls()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.arc = ort.InferenceSession(
            str(cache / "aura.onnx"),
            sess_options=opts,
            providers=["CUDAExecutionProvider"],
        )
        if self.arc.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ArcFace CUDA provider did not initialize")
        self.landmarks = Landmarks(cache)
        self.dino = (
            Dinov2Model.from_pretrained(cache / "dino", local_files_only=True)
            .eval()
            .cuda()
        )
        self.lp = lpips.LPIPS(net="squeeze", pnet_rand=True, verbose=False).eval()
        native = torchvision.models.squeezenet1_1(weights=None)
        native.load_state_dict(torch.load(cache / "squeezenet.pth", weights_only=True))
        for block in self.lp.net.children():
            for ix, layer in block.named_children():
                layer.load_state_dict(native.features[int(ix)].state_dict())
        self.lp = self.lp.cuda()
        self.lp.requires_grad_(False)
        self.dino.requires_grad_(False)

    def identity(self, image, marks):
        affine = similarity(marks[FIVE], ARC_TEMPLATE)
        crop = cv2.warpAffine(image, affine, (112, 112))
        batch = np.ascontiguousarray(
            (crop.astype("f4").transpose(2, 0, 1)[None] - 127.5) / 127.5
        )
        out = self.arc.run(None, {self.arc.get_inputs()[0].name: batch})[0].ravel()
        return out / np.linalg.norm(out)

    def compare(self, reference, candidate):
        """LPIPS at native patch resolution. DINO uses its trained input normalization."""
        t = self.torch
        pair = (
            t.from_numpy(np.stack((reference, candidate)))
            .permute(0, 3, 1, 2)
            .cuda()
            .float()
            / 255
        )
        with t.inference_mode():
            distance = self.lp(2 * pair[:1] - 1, 2 * pair[1:] - 1).item()
            d = t.nn.functional.interpolate(
                pair, (224, 224), mode="bicubic", align_corners=False, antialias=True
            ).clamp(0, 1)
            d = (
                d - d.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / d.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            tokens = t.nn.functional.normalize(
                self.dino(d).last_hidden_state[:, 1:], dim=-1
            )
            cosine = (tokens[0] * tokens[1]).sum(-1).mean().item()
        return {"lpips": float(distance), "dino_patch_cosine": float(cosine)}

    def close(self):
        self.landmarks.close()
