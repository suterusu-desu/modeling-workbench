"""Project rail, provenance, native helper and provider regressions."""

import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from workbench import skills, workspace
from workbench.skills import image_io, provider

NAMES = {"image-to-sculpt", "image-to-lowpoly", "blockout-to-real", "multiview-to-real"}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "Art rail 测试"
    workspace.init(root)
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    image.paste((230, 130, 20, 255), (12, 8, 47, 56))
    image.save(root / "concepts/prop.png")
    return root


def cli(*arguments):
    proc = subprocess.run(
        [sys.executable, "-m", "workbench.cli", "skill", *map(str, arguments)],
        capture_output=True,
        check=False,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_manifest_material_and_routing():
    assert set(cli("list")) == NAMES
    manual = (skills.HERE.parent / "SKILL.md").read_text(encoding="utf-8")
    for name in NAMES:
        info = cli("info", name)
        assert info["upstream"] == f"https://github.com/gokayfem/{name}"
        assert re.fullmatch(r"[0-9a-f]{40}", info["commit"])
        assert info["license"] == "MIT" and "Gökay Aydoğan" in info["author"]
        for key in ("manual", "lessons", "credits"):
            assert Path(info[key]).stat().st_size > 0
        contents = Path(info["license_file"]).read_bytes().replace(b"\r\n", b"\n")
        blob = b"blob %d\0" % len(contents) + contents
        assert (
            hashlib.sha1(blob).hexdigest() == "9c70bdc8bad3d368a3a3e199c6424df0d0f90e75"
        )
        assert f"skills/{name}/SKILL.md" in manual
    for text in (
        "realistic-human",
        "Epic / NoAI",
        "held-out",
        "pixel cap",
        "roughness",
        "before carving",
    ):
        assert text in manual


@pytest.mark.parametrize("name", sorted(NAMES))
def test_native_offline_cli_help(project, name):
    result = cli("run", name, project, "edits/case", "--help")
    if name == "image-to-lowpoly":
        assert "validate_variant" in result["commands"]
    else:
        assert "new" in result["output"] and result["fal_attempts"] == 0


def test_reference_case_and_unicode_helper(project):
    source = project / "concepts/prop.png"
    info = cli(
        "run",
        "image-to-lowpoly",
        project,
        "edits/模型",
        "new",
        "--input",
        "concepts/prop.png",
    )
    assert Path(info["reference"]).read_bytes() == source.read_bytes()
    cli("run", "image-to-lowpoly", project, "edits/模型", "validate_variant", "--help")
    pixels = np.arange(35, dtype=np.uint16).reshape(5, 7)
    dest = project / "深度.png"
    assert image_io.imwrite(dest, pixels)
    np.testing.assert_array_equal(image_io.imread(dest, -1), pixels)


def test_project_bound_mcp(project):
    from workbench.mcp_server import build

    async def check():
        server = build(project)
        assert {"skill_list", "skill_info", "skill_run"} <= {
            t.name for t in await server.list_tools()
        }
        reply = await server.call_tool(
            "skill_run",
            {
                "name": "image-to-lowpoly",
                "case": "edits/test",
                "arguments": ["new", "--input", "concepts/prop.png"],
            },
        )
        assert reply
        assert (project / "edits/test/reference/reference.png").is_file()

    asyncio.run(check())


def test_grant_scope_and_output_redaction(project, monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fake-key-for-test")
    monkeypatch.setenv("FAL_KEY_SECRET", "ambient-test-secret")
    monkeypatch.setenv(provider.GRANT, "ambient-grant")
    monkeypatch.setattr(skills.blender, "executable", lambda: "mock-blender")
    observed = []

    def fake_run(command, *, env, **kwargs):
        observed.append(dict(env))
        return SimpleNamespace(returncode=0, stdout=env.get("FAL_KEY", "offline"))

    monkeypatch.setattr(skills.subprocess, "run", fake_run)
    case = (project, "image-to-sculpt", "edits/test", ["--help"])
    assert skills.run(*case)["output"] == "offline"
    assert not {provider.GRANT, "FAL_KEY", "FAL_KEY_SECRET"} & observed[-1].keys()
    for flags in (
        {"max_calls": 1},
        {"authorize_fal": True},
        {"authorize_fal": True, "max_calls": 2},
    ):
        with pytest.raises(ValueError):
            skills.run(*case, **flags)
    key = project / "key.txt"
    key.write_text("explicit-test-key", encoding="utf-8")
    result = skills.run(
        *case,
        authorize_fal=True,
        max_calls=1,
        source_origin="original-art",
        key_file=key,
    )
    assert result["output"] == "[redacted]" and result["fal_attempts"] == 0
    assert observed[-1]["FAL_KEY"] == "explicit-test-key"
    assert not Path(observed[-1][provider.GRANT]).exists()
    for path in (
        "../outside.png",
        "concepts/MetaHuman/front.png",
        "concepts/input.dna",
    ):
        with pytest.raises(ValueError):
            skills.run(
                project, "image-to-sculpt", "edits/test", ["new", "--input", path]
            )


def test_attempts_are_reserved_even_when_submission_is_ambiguous(tmp_path, monkeypatch):
    grant = tmp_path / "grant.json"
    grant.write_text('{"remaining": 2}', encoding="utf-8")
    monkeypatch.setenv(provider.GRANT, str(grant))
    monkeypatch.setenv("FAL_KEY", "test")

    def fail(*args, **kwargs):
        raise RuntimeError("SDK exception containing a fake credential")

    monkeypatch.setattr(provider, "client", lambda: SimpleNamespace(submit=fail))

    def submit(_):
        with pytest.raises((RuntimeError, ValueError)) as error:
            provider.submit("test-endpoint", {})
        return str(error.value)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(submit, range(8)))
    assert sum("submission failed" in msg for msg in outcomes) == 2
    assert sum("cap reached" in msg for msg in outcomes) == 6
    assert json.loads(grant.read_text())["remaining"] == 0


def test_gpu_lock_excludes_another_process_and_recovers_from_exit(project):
    env = {
        **os.environ,
        "PYTHONPATH": str(skills.HERE / "image-to-lowpoly/scripts"),
        "LOWPOLY_CASE": str(project),
        "PYTHONUTF8": "1",
    }
    acquire = "from catlib.gpulock import acquire_gpu_lock; acquire_gpu_lock(poll_s=.01,timeout_s=.15)"
    with subprocess.Popen(
        [sys.executable, "-c", acquire + ";print('held',flush=True);input()"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as holder:
        try:
            assert holder.stdout.readline().strip() == b"held"
            contender = subprocess.run(
                [sys.executable, "-c", acquire],
                capture_output=True,
                check=False,
                env=env,
                timeout=10,
            )
            assert contender.returncode and b"TimeoutError" in contender.stderr
        finally:
            holder.kill()
    subprocess.run(
        [sys.executable, "-c", acquire],
        capture_output=True,
        env=env,
        check=True,
        timeout=10,
    )
