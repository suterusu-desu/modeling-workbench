import httpx
import pytest

from workbench.skills import provider
from workbench.tripo_workflow import handoff, hy3d, packs


def catalog(settings):
    backend = "fal-ai/fixture/v3.6/image-to-3d"
    props = {k: {} for k in settings}
    props["face_count"] = {"type": "integer", "maximum": 2000000}
    schema = {
        "servers": [{"url": "https://queue.fal.run"}],
        "info": {"x-fal-metadata": {"endpointId": backend}},
        "components": {
            "schemas": {
                "Input": {"properties": props},
                "ViewImage": {
                    "properties": {
                        "view": {
                            "enum": [
                                "left",
                                "right",
                                "back",
                                "left_front",
                                "right_front",
                            ]
                        }
                    }
                },
            }
        },
        "paths": {
            "/" + backend: {
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/Input"}
                            }
                        }
                    }
                }
            }
        },
    }
    return {
        "endpoint": {
            "endpoint_id": hy3d.CATALOG_ID,
            "metadata": {"status": "active"},
            "openapi": schema,
        }
    }


def test_public_route_and_provider_specific_maximum():
    options = handoff.recipes("head-haired", packs.CARDINALS)
    tripo = options["tripo-h3.5-4view"]
    assert tripo["face_target"] == 5000000 and tripo["geometry_quality"] == "Ultra"
    settings = options["hy3d-3.6"]["settings"]
    assert settings["face_count"] == 2000000 and settings["texture_resolution"] == "8k"
    schema = catalog(settings)
    assert (
        hy3d.resolve_model(schema, settings, ["left", "right", "back"])
        == hy3d.CATALOG_ID
    )
    with pytest.raises(ValueError, match="live maximum"):
        hy3d.resolve_model(schema, dict(settings, face_count=5000000), ["left"])


def test_released_bare_head_obliques_are_hash_bound_to_turnaround(
    tmp_path, monkeypatch
):
    folder = tmp_path / "turnaround" / "study" / "head-clean"
    (folder / "candidate").mkdir(parents=True)
    release = folder / "release.json"
    hashes = {}
    for name in (*packs.CARDINALS, "front-left", "front-right"):
        path = folder / "candidate" / (name + ".png")
        path.write_bytes(name.encode())
        hashes[name] = packs.sha(path)
    packs.write(
        release,
        {
            "source_origin": "original-art",
            "reference_pack": "turnaround/study/head-clean",
            "upload_sha256": hashes,
        },
    )
    monkeypatch.setattr(hy3d, "_submit_views", lambda *args: args)
    job = hy3d.launch_released(tmp_path, release, None, None, include_obliques=True)
    assert job[4]["left_front"].name == "front-left.png"
    assert job[4]["right_front"].name == "front-right.png"
    assert job[6]["source_origin"] == "original-art"
    (folder / "candidate" / "front-right.png").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="Changed or redirected"):
        hy3d.launch_released(tmp_path, release, None, None, include_obliques=True)
    packs.write(release, {"source_origin": "metahuman"})
    with pytest.raises(ValueError, match="original-art"):
        hy3d.launch_released(tmp_path, release, None, None, include_obliques=True)


def test_geometry_and_lighter_texture_overrides_respect_schema(tmp_path, monkeypatch):
    folder = tmp_path / "turnaround" / "study" / "head-clean"
    (folder / "candidate").mkdir(parents=True)
    release = folder / "release.json"
    hashes = {}
    for name in (*packs.CARDINALS, "front-left", "front-right"):
        path = folder / "candidate" / (name + ".png")
        path.write_bytes(name.encode())
        hashes[name] = packs.sha(path)
    packs.write(
        release,
        {
            "source_origin": "original-art",
            "reference_pack": "turnaround/study/head-clean",
            "upload_sha256": hashes,
        },
    )
    monkeypatch.setattr(hy3d, "_submit_views", lambda *args: args)
    geom_job = hy3d.launch_released(
        tmp_path,
        release,
        None,
        None,
        include_obliques=True,
        generate_type="Geometry",
    )
    assert geom_job[3] == {
        "generate_type": "Geometry",
        "face_count": 2000000,
        "face_strict_mode": False,
    }
    schema = catalog(handoff.recipes("head-clean", packs.CARDINALS)["hy3d-3.6"]["settings"])
    schema["endpoint"]["openapi"]["components"]["schemas"]["Input"]["properties"][
        "generate_type"
    ] = {"enum": ["Normal", "Geometry"]}
    schema["endpoint"]["openapi"]["components"]["schemas"]["Input"]["properties"][
        "texture_resolution"
    ] = {"enum": ["2k", "4k", "8k"]}
    schema["endpoint"]["openapi"]["components"]["schemas"]["Input"]["properties"][
        "texture_format"
    ] = {"enum": ["png", "jpeg", "jpg", "webp"]}
    assert (
        hy3d.resolve_model(
            schema, geom_job[3], ["left", "right", "back", "left_front", "right_front"]
        )
        == hy3d.CATALOG_ID
    )
    light_job = hy3d.launch_released(
        tmp_path,
        release,
        None,
        None,
        include_obliques=True,
        texture_resolution="4k",
        texture_format="jpeg",
    )
    assert light_job[3]["texture_resolution"] == "4k"
    assert light_job[3]["texture_format"] == "jpeg"
    assert (
        hy3d.resolve_model(
            schema, light_job[3], ["left", "right", "back", "left_front", "right_front"]
        )
        == hy3d.CATALOG_ID
    )
    with pytest.raises(ValueError, match="Geometry mode"):
        hy3d.launch_released(
            tmp_path,
            release,
            None,
            None,
            include_obliques=True,
            generate_type="Geometry",
            texture_resolution="4k",
        )


def test_ambiguous_post_consumes_grant_and_does_not_retry(tmp_path, monkeypatch):
    attempted = []
    grant = tmp_path / "grant.json"
    packs.write(grant, {"remaining": 1})
    monkeypatch.setenv(provider.GRANT, str(grant))
    monkeypatch.setenv("FAL_KEY", "test")

    def timeout(url, **kwargs):
        attempted.append(url)
        raise httpx.ReadTimeout("ambiguous")

    monkeypatch.setattr(httpx, "post", timeout)
    with pytest.raises(RuntimeError, match="Ambiguous"):
        provider.submit_once("test/image-to-3d", {})
    with pytest.raises(ValueError, match="cap reached"):
        provider.submit_once("test/image-to-3d", {})
    assert attempted == ["https://queue.fal.run/test/image-to-3d"]


def test_six_view_request_pairs_obliques_and_refuses_unreviewed_pixels(
    tmp_path, monkeypatch
):
    from workbench import workspace

    root = tmp_path / "project"
    workspace.init(root)
    slot = "head-haired"
    folder = packs.pack(root, slot)
    bundle = packs.area(root) / "studio-upload" / slot
    bundle.mkdir(parents=True)
    norm_dir = folder / "normalized"
    norm_dir.mkdir(parents=True)
    raw = {}
    digests = {}
    for name in packs.views(slot):
        path = norm_dir / (name + ".png")
        path.write_bytes(name.encode())
        raw[name] = path
        digests[name] = packs.sha(path)
        if name in packs.CARDINALS:
            (bundle / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(packs, "raw_inputs", lambda *_: raw)
    norm = {n: {"normalized_sha256": h, "raw_sha256": h} for n, h in digests.items()}
    packs.write(folder / "normalization.json", {"views": norm})
    packs.write(
        folder / "qa.json",
        {
            "passed": True,
            "normalized_sha256": digests,
            "normalization_sha256": packs.sha(folder / "normalization.json"),
        },
    )
    providers = handoff.recipes(slot, packs.CARDINALS)
    cards = list(packs.CARDINALS)
    packs.write(
        bundle / "recipe.json",
        {
            "slot": slot,
            "views": cards,
            "providers": providers,
            "qa_sha256": packs.sha(folder / "qa.json"),
            "files": {v + ".png": digests[v] for v in cards},
            "native_sha256": {v: digests[v] for v in cards},
        },
    )
    catalog_path = tmp_path / "catalog.json"
    packs.write(catalog_path, catalog(providers["hy3d-3.6"]["settings"]))
    payloads = []

    def submit(route, payload, *, on_reserved):
        assert route == hy3d.CATALOG_ID
        on_reserved()
        payloads.append(payload)
        return {"request_id": "test"}

    monkeypatch.setattr(provider, "submit_once", submit)
    monkeypatch.setattr(provider, "upload", lambda path: path.name)
    case = tmp_path / "run"
    assert hy3d.launch(root, slot, catalog_path, case, include_obliques=True) == "test"
    assert hy3d.launch(root, slot, catalog_path, case, include_obliques=True) == "test"
    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["image_url"] == "front.png"
    assert {row["view"]: row["image_url"] for row in payload["view_images"]} == {
        "left": "left.png",
        "back": "back.png",
        "right": "right.png",
        "left_front": "front-left.png",
        "right_front": "front-right.png",
    }
    (norm_dir / "front-left.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Oblique differs"):
        hy3d.launch(root, slot, catalog_path, tmp_path / "other", include_obliques=True)
    assert len(payloads) == 1


@pytest.mark.parametrize(
    "code,body,kind",
    [
        (403, {"type": "endpoint_not_priced"}, "endpoint_not_priced"),
        (
            500,
            {"detail": [{"type": "downstream_service_error"}]},
            "downstream_service_error",
        ),
    ],
)
def test_status_completed_with_failed_result_keeps_error_evidence(
    tmp_path, monkeypatch, code, body, kind
):
    packs.write(
        tmp_path / "request.json",
        {
            "slot": "head-clean",
            "request_id": "test-request",
            "status_url": "https://queue.fal.run/test/status",
            "response_url": "https://queue.fal.run/test/result",
        },
    )

    def get(url):
        request = httpx.Request("GET", url)
        if url.endswith("status"):
            return httpx.Response(200, json={"status": "COMPLETED"}, request=request)
        return httpx.Response(code, json=body, request=request)

    monkeypatch.setattr(hy3d, "queue_get", get)
    with pytest.raises(RuntimeError, match=kind):
        hy3d.collect(tmp_path)
    assert packs.read(tmp_path / "provider-error.json") == {
        "slot": "head-clean",
        "generator": "hy3d-3.6",
        "request_id": "test-request",
        "http_status": code,
        "error_type": kind,
    }
    assert not list(tmp_path.glob("*.glb"))


def test_download_is_receipted_and_reopen_uses_local_bytes(tmp_path, monkeypatch):
    from contextlib import contextmanager

    req = {
        "slot": "head-haired",
        "request_id": "synthetic",
        "status_url": "https://queue.fal.run/t/status",
        "response_url": "https://queue.fal.run/t/result",
        "settings": {"face_count": 2000000},
        "views": list(packs.CARDINALS),
        "files": {"front.png": "f" * 64},
    }
    packs.write(tmp_path / "request.json", req)
    data = b"glTF" + bytes(64)

    def get(url):
        body = (
            {"status": "COMPLETED"}
            if url.endswith("status")
            else {
                "model_glb": {
                    "url": "https://cdn.example.test/model.glb",
                    "file_size": len(data),
                }
            }
        )
        return httpx.Response(200, request=httpx.Request("GET", url), json=body)

    @contextmanager
    def stream(method, url, **kwargs):
        assert method == "GET" and not kwargs.get("headers")
        yield httpx.Response(200, request=httpx.Request(method, url), content=data)

    monkeypatch.setattr(hy3d, "queue_get", get)
    monkeypatch.setattr(httpx, "stream", stream)
    assert hy3d.collect(tmp_path) == "downloaded"
    entry = packs.read(tmp_path / "manifest.json")["candidates"][0]
    assert entry["job_id"] == "synthetic" and entry["generator"] == "hy3d-3.6"
    assert entry["sha256"] == packs.sha(tmp_path / entry["file"])
    monkeypatch.setattr(
        hy3d, "queue_get", lambda *_: pytest.fail("Repolled completed model")
    )
    assert hy3d.collect(tmp_path) == "downloaded"
