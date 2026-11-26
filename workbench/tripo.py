"""Local Studio imports and an opt-in client for the separately billed Tripo v3 API."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from uuid import UUID

import httpx

from . import blender
from . import workspace as ws
from .turnaround import sheet


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ingest(root, source, label=None, slot=None):
    if slot not in (None, "body", "head", "garment", "assembly"):
        raise ValueError("Unknown candidate slot")
    source = Path(source).resolve(strict=True)
    ext = source.suffix.lower()
    if ext not in {".glb", ".fbx"}:
        raise ValueError("Choose a self-contained .glb or .fbx export")
    key = digest(source)
    existing = ws.read(root)["candidates"].get(key)
    if existing:
        if slot and existing.get("slot") not in (None, slot):
            raise ValueError("Candidate already occupies another slot")
        if slot and not existing.get("slot"):
            with ws.change(root) as state:
                state["candidates"][key]["slot"] = slot
            existing = ws.read(root)["candidates"][key]
        if digest(ws.local(root, existing["source"])) != key:
            raise ValueError("Stored candidate differs from its reviewed source")
        return existing
    with ws.artifact(root, "candidates") as folder:
        asset = folder / ("source" + ext)
        shutil.copyfile(source, asset)
        if digest(asset) != key:
            raise ValueError("Source changed during import")
        report = blender.run({"source": str(asset), "output": str(folder)})
        if ext == ".glb":
            from .skin_maps import inspect as inspect_maps
            report["primitive_textures"] = inspect_maps(asset)
        report["source_sha256"] = key
        record = publish_report(root, folder, report)
        record.update(
            id=key,
            label=label or source.stem,
            source=ws.relative(root, asset),
            sha256=key,
            pose=None,
            slot=slot,
        )
        with ws.change(root) as state:
            if key in state["candidates"]:
                # A concurrent import won; discard only this operation's unused directory.
                shutil.rmtree(folder)
                return state["candidates"][key]
            state["candidates"][key] = record
        return record


def publish_report(root, folder, report):
    (folder / "inspection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    result = {"report": ws.relative(root, folder / "inspection.json")}
    if report.get("frames"):
        frames = [folder / name for name in report["frames"]]
        sheet(frames, [f"{i * 45} degrees" for i in range(8)], folder / "turntable.png")
        result.update(
            {
                "sheet": ws.relative(root, folder / "turntable.png"),
                "upper": ws.relative(root, folder / "upper.png"),
                "frames": [ws.relative(root, frame) for frame in frames],
            }
        )
    return result


def trial(root, candidate, edit=None, pose=None, guide=None, view=None, contact=None):
    """Keep all trials separately. Only an unedited, posed source supplies Gate 3 evidence."""
    state = ws.read(root)
    record = state["candidates"][candidate]
    asset = ws.local(root, record["source"])
    if digest(asset) != record["sha256"]:
        raise ValueError("Candidate source bytes have changed")
    if guide and Path(guide).suffix.lower() not in {".fbx", ".glb"}:
        raise ValueError("Choose a registered GLB or FBX guide")
    with ws.artifact(root, "edits") as folder:
        job = {
            "source": str(asset),
            "output": str(folder),
            "pose": pose,
            "edit": edit,
            "view": view,
            "contact": contact,
            "turntable": bool(edit),
            "render": bool(view or edit or pose or guide),
            "guide": str(Path(guide).resolve(strict=True)) if guide else None,
        }
        report = blender.run(job)
        report.update(source_sha256=candidate, edit=edit, view=view)
        if guide:
            report["guide_sha256"] = digest(guide)
        result = publish_report(root, folder, report)
        for name in (
            "overlay.png",
            "edited.blend",
            "pose.png",
            "view.png",
            "diffuse.png",
        ):
            if (folder / name).is_file():
                result[name] = ws.relative(root, folder / name)
        if pose and not edit:
            with ws.change(root, state["revision"]) as updated:
                updated["candidates"][candidate]["pose"] = {
                    "image": result["pose.png"],
                    "parameters": pose,
                }
                if updated["selected"] == candidate:
                    updated["decisions"].pop("3", None)
        return result


class OpenAPI:
    """Send each task once. Check its returned ID after an interruption."""

    def __init__(self, key_file=None, *, transport=None):
        key = (
            Path(key_file).read_text(encoding="utf-8-sig").strip()
            if key_file
            else os.getenv("TRIPO_API_KEY")
        )
        if not key:
            raise ValueError("Set TRIPO_API_KEY or supply a local key file")
        self.client = httpx.AsyncClient(
            base_url="https://openapi.tripo3d.ai/v3/",
            headers={"Authorization": "Bearer " + key},
            timeout=45,
            transport=transport,
            trust_env=False,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()

    async def _request(self, method, endpoint, **kwargs):
        response = await self.client.request(method, endpoint, **kwargs)
        if not response.is_success:
            raise ValueError(f"Tripo returned HTTP {response.status_code}")
        body = response.json()
        if body.get("code") != 0 or not isinstance(body.get("data"), dict):
            raise ValueError(
                "Tripo rejected the request or returned an invalid envelope"
            )
        return body["data"]

    async def multiview(self, root, model, quad=False):
        state = ws.read(root)
        if state["decisions"].get("1", {}).get("action") != "approve":
            raise ValueError("Approve the turnaround before uploading it")
        if not model or not model.strip():
            raise ValueError("Supply the exact provider model ID")
        inputs = []
        for angle in ("front", "left", "back", "right"):
            views = state["turnaround"]["views"]
            path = ws.local(root, views.get("body-" + angle) or views[angle])
            if path.stat().st_size > 20_000_000:
                raise ValueError("Tripo image exceeds its 20 MB upload limit")
            with path.open("rb") as f:
                data = await self._request(
                    "POST", "files", files={"file": (angle + ".png", f, "image/png")}
                )
            inputs.append({angle: data["file_token"]})
        data = await self._request(
            "POST",
            "generation/multiview-to-model",
            json={
                "inputs": inputs,
                "model": model,
                "texture": True,
                "pbr": True,
                "quad": quad,
            },
        )
        return {"task_id": data["task_id"], "model": model}

    async def postprocess(self, operation, task_id, face_limit=5000):
        source = str(UUID(task_id))
        params = {"input": source}
        if operation == "retopo":
            endpoint = "mesh/decimate"
            if not 500 <= face_limit <= 10000:
                raise ValueError("Quad face limit must be 500 to 10000")
            params.update(model="v3.0", quad=True, face_limit=face_limit)
        elif operation == "segment":
            endpoint = "mesh/segment"
            params.update(model="v2.0-20260430")
        elif operation == "rig":
            endpoint = "animations/rig"
        elif operation == "texture":
            endpoint = "models/texture"
            params.update(pbr=True)
        else:
            raise ValueError("Unknown post-processing operation")
        result = await self._request("POST", endpoint, json=params)
        return {"task_id": result["task_id"]}

    async def status(self, task_id):
        result = await self._request("GET", "tasks/" + str(UUID(task_id)))
        return {
            key: result[key]
            for key in ("task_id", "status", "progress")
            if key in result
        }

    async def collect(self, root, task_id, label=None):
        """Download directly into a temporary file, never forwarding API credentials to storage."""
        from tempfile import TemporaryDirectory
        from urllib.parse import urlsplit

        task = await self._request("GET", "tasks/" + str(UUID(task_id)))
        if task.get("status") != "success":
            raise ValueError("Task is not complete")
        url = task.get("output", {}).get("model_url", "")
        parsed = urlsplit(url)
        ext = Path(parsed.path).suffix.lower()
        if parsed.scheme != "https" or ext not in {".glb", ".fbx"}:
            raise ValueError("Task has no downloadable GLB or FBX model")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / ("model" + ext)
            async with httpx.AsyncClient(timeout=60, trust_env=False) as cdn:
                async with cdn.stream("GET", url) as response:
                    if not response.is_success:
                        raise ValueError(
                            f"Model download returned HTTP {response.status_code}"
                        )
                    with path.open("wb") as out:
                        async for chunk in response.aiter_bytes():
                            out.write(chunk)
            return ingest(root, path, label or task_id)
