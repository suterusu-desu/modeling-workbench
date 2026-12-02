"""Run an isolated UE Identity from the authorized scan and a marker-only seed project."""

import os
import shutil
import subprocess
import time
from pathlib import Path

from ..trials import fingerprint
from ..tripo_workflow import packs


def prepare(root, seed, capture, case):
    root, seed, capture = map(Path, (root, seed, capture))
    source = Path(case["source"])
    scanned = packs.read(capture / "export.json")
    if (
        fingerprint(source) != case["source_sha256"]
        or scanned["sha256"] != case["source_sha256"]
        or Path(scanned["source"]).resolve() != source.resolve()
        or scanned["fbx_sha256"] != fingerprint(capture / "Scan.fbx")
    ):
        raise ValueError("The native scan, metric capture, and FBX must match")
    working = root / "ue-project"
    working.mkdir(parents=True, exist_ok=True)
    path = working / (case["subject"] + ".uproject")
    if not path.exists():
        (project,) = seed.glob("*.uproject")
        shutil.copy2(project, path)
        shutil.copytree(seed / "Config", working / "Config", dirs_exist_ok=True)
        marker = Path(case["marker_identity"].removeprefix("/Game/"))
        folder = seed / "Content" / marker.parent
        target = working / "Content" / marker.parent
        target.mkdir(parents=True, exist_ok=True)
        filenames = (
            marker.name,
            Path(case["marker_capture"]).name,
            "SK_" + marker.name,
            "SK_" + marker.name + "_DNA",
        )
        for file in filenames:
            shutil.copy2(folder / (file + ".uasset"), target)
        shutil.copytree(folder / "Source", target / "Source", dirs_exist_ok=True)
    local = root / "input"
    local.mkdir(exist_ok=True)
    for name in ("Scan.fbx", "tracking-front.png", "export.json"):
        dest = local / name
        if not dest.exists():
            shutil.copy2(capture / name, dest)
        if fingerprint(dest) != fingerprint(capture / name):
            raise ValueError(f"Stale local {name}")
    packs.write(root / "pass.json", case)
    return path


def editor(root, engine, stage, *, project_alias=None):
    root = Path(root)
    cfg = packs.read(root / "pass.json")
    if stage not in ("track", "solve", "inspect", "sculpt", "reopen", "rig", "export"):
        raise ValueError(f"Unsupported clean-head stage {stage}")
    if cfg.get("single_pass") and stage == "sculpt":
        raise ValueError("This case uses the native Identity conform without sculpt edits")
    if stage in ("rig", "export"):
        if cfg.get("single_pass"):
            # Native motion is itself a requested measurement. Qualify the
            # same reopened base for replay without declaring appearance approved.
            before, after = [packs.read(root / (s + "-ue.json")) for s in ("inspect","reopen")]
            tracked = packs.read(root / "track-ue.json")
            if (tracked["source_sha256"] != cfg["source_sha256"]
                    or not before.get("landmarks") or before["landmarks"] != after["landmarks"]
                    or after["asset"] != before["asset"] or (root/"sculpt-ue.json").exists()
                    or not (root/"reopen-head.fbx").is_file()):
                raise ValueError("The reopened single-pass Character differs from its native conform")
        else:
            gate = packs.read(root / "pre-rig-gate.json")
            if not gate["passed"] or gate["fbx_sha256"] != fingerprint(
                root / "reopen-head.fbx"
            ):
                raise ValueError(
                    "The reopened editable geometry has not cleared the photographic gate"
                )
    receipt = root / (stage + "-ue.json")
    if receipt.exists():
        prior = packs.read(receipt)
        if "error" not in prior:
            return prior
    (project,) = (root / "ue-project").glob("*.uproject")
    if project_alias is not None:
        alias = Path(project_alias) / project.name
        if not alias.samefile(project):
            raise ValueError("The short editor path must point at the same private project")
        project = alias
    base = cfg["ue_folder"] + "/" + cfg["conform_name"]
    target = cfg["ue_folder"] + "/MHC_" + cfg["subject"]
    env = dict(
        os.environ,
        WORKBENCH_SCAN_ROOT=str(root),
        WORKBENCH_STAGE=stage,
        WORKBENCH_SHOWCASE=str(root),
        WORKBENCH_MHC=base,
        WORKBENCH_MHC_TARGET=target,
        WORKBENCH_SCULPT_PREVIEW="1",
        WORKBENCH_REQUEST_4K="1",
    )
    script = Path(__file__).with_name(
        "scan_editor.py" if stage in ("track", "solve") else "editor.py"
    )
    log = root / (stage + "-engine.log")
    args = [
        str(Path(engine) / "Engine/Binaries/Win64/UnrealEditor.exe"),
        str(project),
        f"-ExecutePythonScript={script}",
        f"-Abslog={log}",
        "-nosplash",
    ]
    with (root / (stage + "-launch.log")).open("w", encoding="utf8") as out:
        with subprocess.Popen(
            args, env=env, stdout=out, stderr=subprocess.STDOUT
        ) as proc:
            start = changed = time.monotonic()
            size = -1
            try:
                while proc.poll() is None:
                    stamp = log.stat().st_size if log.exists() else 0
                    now = time.monotonic()
                    if stamp != size:
                        size, changed = stamp, now
                    if now - changed > 240 or now - start > 1200:
                        raise TimeoutError(f"UE {stage} stopped making progress")
                    time.sleep(2)
            finally:
                if proc.poll() is None:
                    proc.kill()
            if proc.returncode or not receipt.is_file():
                raise RuntimeError(f"UE {stage} failed; see {log}")
    result = packs.read(receipt)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result
