"""Photo-only intrinsic measurements and the aligned facial-hair difference fields."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from ..tripo_workflow import packs
from ..hair_author.fields import gabor_field

VIEWS = ("front", "left", "right")


def inputs(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    clean = Path(cfg["clean_pack"])
    release = packs.read(clean / "owner-release.json")["upload_sha256"]
    for view in VIEWS:
        file = clean / "candidate" / (view + ".png")
        if packs.sha(file) != release[view]:
            raise ValueError(f"Unsigned clean photograph {view}")
        yield view, file


def intrinsics(root, *, original=None, original_sha256=None, processing_resolution=768):
    from diffusers import MarigoldIntrinsicsPipeline
    import torch

    root = Path(root)
    dest = root / "intrinsics"
    dest.mkdir(exist_ok=True)
    model = "prs-eth/marigold-iid-appearance-v1-1"
    from huggingface_hub import snapshot_download

    revision = "e7280a0a0fc5a0df0b36050882b3d8b77da22fd9"
    weights = snapshot_download(model, revision=revision, local_files_only=True)
    pipe = MarigoldIntrinsicsPipeline.from_pretrained(
        weights, variant="fp16", torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    report = {}
    if original is None:
        sources = inputs(root)
    else:
        original = Path(original).resolve(strict=True)
        if original.parent.parent.name != "turnaround" or packs.sha(original) != original_sha256:
            raise ValueError("Expected the signed original turnaround portrait")
        sources = [("original", original)]
    for view, file in sources:
        img = Image.open(file).convert("RGB")
        with torch.inference_mode():
            pred = pipe(
                img,
                num_inference_steps=6,
                ensemble_size=1,
                processing_resolution=processing_resolution,
                match_input_resolution=True,
                generator=torch.Generator(device="cpu").manual_seed(245),
            ).prediction
        d = dest / view
        d.mkdir(exist_ok=True)
        for i, name in enumerate(pipe.target_properties["target_names"]):
            a = np.asarray(pred)[i]
            print(view, name, a.shape, flush=True)
            if name == "material":
                a = a[
                    ...,
                    pipe.target_properties[name]["sub_target_names"].index("roughness"),
                ]
                name = "roughness"
            Image.fromarray(np.rint(a.clip(0, 1) * 255).astype("u1")).save(
                d / (name + ".png")
            )
        report[view] = {"source_sha256": packs.sha(file), "size": img.size}
        packs.write(
            dest / "inference.json",
            dict(
                model=model,
                revision=revision,
                processing_resolution=processing_resolution,
                license="CreativeML Open RAIL++-M",
                device=torch.cuda.get_device_name(),
                views=report,
            ),
        )


def register_pair(a, b):
    """Recover the shared photo framing using an independently checked affine fit."""
    sift = cv2.SIFT_create(nfeatures=6000)
    aa, ad = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), None)
    bb, bd = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), None)
    if ad is None or bd is None or len(bd) < 2:
        raise ValueError("Too few common photo features")
    pairs = [
        m
        for m, n in cv2.BFMatcher().knnMatch(ad, bd, k=2)
        if m.distance < 0.70 * n.distance
    ]
    x = np.float32([aa[m.queryIdx].pt for m in pairs])
    y = np.float32([bb[m.trainIdx].pt for m in pairs])
    if len(x) < 20:
        raise ValueError("Too few common photo features")
    mat, inliers = cv2.estimateAffinePartial2D(
        x[::2].copy(), y[::2].copy(), method=cv2.RANSAC, ransacReprojThreshold=2
    )
    if mat is None:
        raise ValueError("Hair and clean photographs do not register")
    residual = np.linalg.norm(x[1::2] @ mat[:, :2].T + mat[:, 2] - y[1::2], axis=1)
    if np.median(residual) > 1.25:
        raise ValueError("Hair and clean photographs do not register")
    return mat, dict(
        held_out_median_px=float(np.median(residual)),
        held_out=len(residual),
        inliers=int(inliers.sum()),
    )


def fields(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    pack = Path(cfg["pack"])
    clean = Path(cfg["clean_pack"])
    dst = root / "fields"
    dst.mkdir(exist_ok=True)
    read = lambda p: np.asarray(Image.open(p).convert("RGB"))
    report = {}
    for view, file in inputs(root):
        paired = read(clean / "proof" / view / "source.png")
        hair = read(pack / "normalized" / (view + ".png"))
        m, rec = register_pair(paired, hair)
        shape = tuple(hair.shape[1::-1])

        def warp(im):
            return cv2.warpAffine(
                im, m, shape, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        bare = warp(read(file))
        lab = lambda im: cv2.cvtColor(im.astype("f4") / 255, cv2.COLOR_RGB2LAB)
        diff = lab(bare) - lab(hair)
        dark = np.maximum(0, diff[:, :, 0])
        chroma = np.linalg.norm(diff[:, :, 1:], axis=2)
        support = np.clip((dark - 2.8) / 19, 0, 1) * np.clip(
            (dark + 0.35 * chroma - 4) / 10, 0, 1
        )
        support = cv2.GaussianBlur(support, (0, 0), 1.1)
        angle, conf = gabor_field(hair, support > 0.04, 0.65 * hair.shape[1])
        np.savez_compressed(
            dst / (view + ".npz"), support=support, angle=angle, confidence=conf
        )
        Image.fromarray(np.rint(support * 255).astype("u1")).save(
            dst / (view + "-delta.png")
        )
        Image.fromarray(bare).save(dst / (view + "-clean.png"))
        rec["affine"] = m.tolist()
        report[view] = rec
    packs.write(dst / "registration.json", report)
