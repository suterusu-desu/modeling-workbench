"""Submit a verified multiview bundle once, then recover its GLB by durable queue receipt."""

import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from filelock import FileLock

from ..skills import provider
from . import packs
from .handoff import recipes

CATALOG_ID = "hunyuan-3d/v3.6/image-to-3d"


def resolve_model(catalog, settings, views):
    model = catalog["endpoint"]
    spec = model["openapi"]
    if model["endpoint_id"] != CATALOG_ID or model["metadata"]["status"] != "active":
        raise ValueError("Expected an active Hy3D 3.6 catalog entry")
    route = spec["info"]["x-fal-metadata"]["endpointId"]
    if {"url": "https://queue.fal.run"} not in spec["servers"]:
        raise ValueError("Expected the official fal queue")
    operation = spec["paths"]["/" + route]["post"]
    schemas = spec["components"]["schemas"]
    ref = operation["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    props = schemas[ref.split("/")[-1]]["properties"]
    if settings["face_count"] != props["face_count"]["maximum"]:
        raise ValueError("Requested face count differs from the live maximum")
    for key, value in settings.items():
        if key not in props:
            raise ValueError("Unsupported model option: " + key)
        if "enum" in props[key] and value not in props[key]["enum"]:
            raise ValueError("Unsupported model option: " + key)
    if not set(views) <= set(schemas["ViewImage"]["properties"]["view"]["enum"]):
        raise ValueError("Unsupported additional view")
    # The public catalog ID is the customer-facing billing and inference route.
    # The generated OpenAPI schema can describe a separately deployed backend.
    return model["endpoint_id"]


def _apply_overrides(
    base, *, generate_type=None, texture_resolution=None, texture_format=None
):
    args = dict(base)
    if generate_type is not None:
        args["generate_type"] = generate_type
    if args.get("generate_type") == "Geometry":
        if texture_resolution is not None or texture_format is not None:
            raise ValueError("Geometry mode does not accept texture overrides")
        return {
            k: args[k]
            for k in ("generate_type", "face_count", "face_strict_mode")
            if k in args
        }
    if texture_resolution is not None:
        args["texture_resolution"] = texture_resolution
    if texture_format is not None:
        args["texture_format"] = texture_format
    return args


def launch(
    root,
    slot,
    catalog_path,
    directory,
    *,
    include_obliques=False,
    generate_type=None,
    texture_resolution=None,
    texture_format=None,
):
    """An existing receipt is recoverable. A pending POST is never repeated."""
    folder = packs.pack(root, slot)
    bundle = packs.workfile(packs.area(root), "studio-upload/" + slot)
    recipe = packs.read(bundle / "recipe.json")
    qa = packs.read(folder / "qa.json")
    cards = list(packs.CARDINALS)
    if (
        recipe["slot"] != slot
        or recipe["views"] != cards
        or not qa["passed"]
        or recipe["qa_sha256"] != packs.sha(folder / "qa.json")
    ):
        raise ValueError("The bundle must match the approved QA receipt")
    native = packs.raw_inputs(root, slot)
    actual = {v + ".png": packs.sha(bundle / (v + ".png")) for v in cards}
    if actual != recipe["files"] or any(
        actual[v + ".png"] != qa["normalized_sha256"][v]
        or actual[v + ".png"] != packs.sha(folder / "normalized" / (v + ".png"))
        or packs.sha(native[v]) != recipe["native_sha256"][v]
        for v in cards
    ):
        raise ValueError(
            "Submitted views differ from approved originals or normalized pixels"
        )
    variant = recipe["providers"]["hy3d-3.6"]
    if variant != recipes(slot, cards)["hy3d-3.6"]:
        raise ValueError("Unexpected Hy3D recipe")
    args = _apply_overrides(
        variant["settings"],
        generate_type=generate_type,
        texture_resolution=texture_resolution,
        texture_format=texture_format,
    )
    paths = {view: bundle / (view + ".png") for view in cards}
    if include_obliques:
        if slot != "head-haired":
            raise ValueError("Only the haired head pack has two qualified obliques")
        registration = folder / "normalization.json"
        if packs.sha(registration) != qa["normalization_sha256"]:
            raise ValueError("The approved normalization receipt has changed")
        normalized = packs.read(registration)["views"]
        for view, name in (
            ("left_front", "front-left"),
            ("right_front", "front-right"),
        ):
            path = packs.workfile(folder, "normalized/" + name + ".png")
            digest = packs.sha(path)
            if (
                digest != qa["normalized_sha256"][name]
                or digest != normalized[name]["normalized_sha256"]
                or packs.sha(native[name]) != normalized[name]["raw_sha256"]
            ):
                raise ValueError("Oblique differs from its approved reference: " + name)
            paths[view] = path
            actual[path.name] = digest
    return _submit_views(
        slot,
        catalog_path,
        directory,
        args,
        paths,
        actual,
        {"recipe_sha256": packs.sha(bundle / "recipe.json")},
    )


def launch_released(
    root,
    release_path,
    catalog_path,
    directory,
    *,
    include_obliques,
    generate_type=None,
    texture_resolution=None,
    texture_format=None,
):
    """Use a hash-pinned release of an original-art head pack in turnaround."""
    release_path = Path(release_path).resolve(strict=True)
    root = Path(root).resolve(strict=True)
    release = packs.read(release_path)
    folder = release_path.parent
    if (
        not folder.is_relative_to(root / "turnaround")
        or release.get("source_origin") != "original-art"
        or folder.name != "head-clean"
        or release.get("reference_pack") != folder.relative_to(root).as_posix()
    ):
        raise ValueError("Expected a released original-art bare head in turnaround")
    slot = "head-clean"
    names = {name: name for name in packs.CARDINALS}
    if include_obliques:
        names.update(left_front="front-left", right_front="front-right")
    paths, actual = {}, {}
    for view, name in names.items():
        path = folder / "candidate" / (name + ".png")
        if path.resolve(strict=True) != path or packs.sha(path) != release[
            "upload_sha256"
        ].get(name):
            raise ValueError("Changed or redirected released view: " + name)
        paths[view] = path
        actual[path.name] = release["upload_sha256"][name]
    args = _apply_overrides(
        recipes(slot, list(packs.CARDINALS))["hy3d-3.6"]["settings"],
        generate_type=generate_type,
        texture_resolution=texture_resolution,
        texture_format=texture_format,
    )
    return _submit_views(
        slot,
        catalog_path,
        directory,
        args,
        paths,
        actual,
        {"source_origin": "original-art", "release_sha256": packs.sha(release_path)},
    )


def _submit_views(slot, catalog_path, directory, args, paths, actual, provenance):
    route = resolve_model(
        packs.read(catalog_path), args, [v for v in paths if v != "front"]
    )
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    witness = directory / "request.json"
    with FileLock(str(witness) + ".lock", timeout=20):
        if witness.exists():
            old = packs.read(witness)
            if (
                old["files"] != actual
                or old["settings"] != args
                or old["route"] != route
            ):
                raise ValueError("Existing request describes different inputs")
            if "request_id" not in old:
                raise RuntimeError(
                    "Reconcile the previous POST before any further submission"
                )
            return old["request_id"]
        urls = {view: provider.upload(path) for view, path in paths.items()}
        if any(packs.sha(path) != actual[path.name] for path in paths.values()):
            raise ValueError("Bundle changed during upload")
        payload = {
            **args,
            "image_url": urls["front"],
            "view_images": [
                {"view": v, "image_url": urls[v]} for v in paths if v != "front"
            ],
        }
        record = {
            "slot": slot,
            "generator": "hy3d-3.6",
            "catalog_id": CATALOG_ID,
            "route": route,
            "files": actual,
            "settings": args,
            "views": list(paths),
            "view_files": {view: path.name for view, path in paths.items()},
            "catalog_sha256": packs.sha(catalog_path),
            **provenance,
            "state": "submitting",
        }
        ticket = provider.submit_once(
            route, payload, on_reserved=lambda: packs.write(witness, record)
        )
        packs.write(witness, {**record, **ticket, "state": "submitted"})
        return ticket["request_id"]


def queue_get(url):
    location = urlsplit(url)
    if location.scheme != "https" or location.netloc != "queue.fal.run":
        raise ValueError("Invalid fal queue receipt URL")
    return httpx.get(
        url, headers={"Authorization": "Key " + os.environ["FAL_KEY"]}, timeout=45
    )


def collect(directory):
    """Poll once. Successful reads and local downloads consume no inference grant."""
    directory = Path(directory)
    req = packs.read(directory / "request.json")
    if req["slot"] not in packs.SLOTS:
        raise ValueError("Unknown slot in the queue receipt")
    raw = directory / (req["slot"] + "__hy3d-3.6.glb")
    manifest = directory / "manifest.json"
    with FileLock(str(manifest) + ".lock", timeout=10):
        if manifest.is_file():
            entry = packs.read(manifest)["candidates"][0]
            if packs.sha(raw) != entry["sha256"]:
                raise ValueError("Downloaded GLB changed")
            return "downloaded"
        status_response = queue_get(req["status_url"])
        status_response.raise_for_status()
        status = status_response.json()
        packs.write(
            directory / "status.json",
            {
                k: status[k]
                for k in ("status", "queue_position", "error_type", "metrics")
                if k in status
            },
        )
        if status["status"] != "COMPLETED":
            return status["status"]
        if status.get("error") or status.get("error_type"):
            raise RuntimeError(
                "fal reported a terminal inference error: "
                + str(status.get("error_type"))
            )
        response = queue_get(req["response_url"])
        if response.is_error:
            try:
                body = response.json()
            except ValueError:
                body = {}
            error_type = body.get("type") if isinstance(body, dict) else None
            details = body.get("detail") if isinstance(body, dict) else None
            if (
                not error_type
                and isinstance(details, list)
                and details
                and isinstance(details[0], dict)
            ):
                error_type = details[0].get("type")
            packs.write(
                directory / "provider-error.json",
                {
                    "slot": req["slot"],
                    "generator": "hy3d-3.6",
                    "request_id": req["request_id"],
                    "http_status": response.status_code,
                    "error_type": error_type,
                },
            )
            raise RuntimeError(f"fal result HTTP {response.status_code} ({error_type})")
        model = response.json()["model_glb"]
        url = model["url"]
        if urlsplit(url).scheme != "https":
            raise ValueError("Expected an HTTPS model download")
        with tempfile.NamedTemporaryFile(
            dir=directory, suffix=".part", delete=False
        ) as f:
            stage = Path(f.name)
        try:
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=90) as response,
                stage.open("wb") as out,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes(1024 * 1024):
                    out.write(chunk)
            if model.get("file_size") and stage.stat().st_size != model["file_size"]:
                raise ValueError("Incomplete model download")
            with stage.open("rb") as f:
                if f.read(4) != b"glTF":
                    raise ValueError("Output is not a binary GLB")
            os.replace(stage, raw)
        finally:
            stage.unlink(missing_ok=True)
        entry = {
            "file": raw.name,
            "slot": req["slot"],
            "generator": "hy3d-3.6",
            "model": CATALOG_ID,
            "settings": {
                **req["settings"],
                "views": req["views"],
                "input_sha256": req["files"],
            },
            "job_id": req["request_id"],
            "sha256": packs.sha(raw),
        }
        packs.write(manifest, {"format": "tripo-inbox/1", "candidates": [entry]})
        return "downloaded"
