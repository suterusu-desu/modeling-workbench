"""Private project state. Publish immutable artifacts before referencing them."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from filelock import FileLock

FOLDERS = ("concepts", "turnaround", "candidates", "edits", "exports")


def read(root):
    state = json.loads((Path(root) / "project.json").read_text(encoding="utf-8"))
    if state.get("format") != "workbench/2":
        raise ValueError("Expected a v2 project.json")
    state.setdefault("selected_parts", {})
    state.setdefault("assembly", None)
    return state


def _save(path, data):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        tmp.write("\n")
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def init(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "project.json"
    with FileLock(str(path) + ".lock", timeout=10):
        if path.exists():
            return read(root)
        for name in FOLDERS:
            (root / name).mkdir(exist_ok=True)
        state = dict(
            format="workbench/2",
            name=root.name,
            revision=0,
            concept=None,
            turnaround=None,
            candidates={},
            decisions={},
            selected=None,
            selected_parts={},
            assembly=None,
        )
        _save(path, state)
        return state


@contextmanager
def change(root, revision=None):
    path = Path(root) / "project.json"
    with FileLock(str(path) + ".lock", timeout=10):
        state = read(root)
        if revision is not None and revision != state["revision"]:
            raise ValueError("Project changed. Reload before saving this decision.")
        yield state
        state["revision"] += 1
        _save(path, state)


def local(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or Path(relative).is_absolute():
        raise ValueError("Expected a project-relative path")
    return path


@contextmanager
def artifact(root, folder):
    """Give concurrent producers private output directories; remove failed imports."""
    import shutil

    read(root)
    path = local(root, f"{folder}/{uuid4().hex}")
    path.mkdir()
    try:
        yield path
    except BaseException:
        shutil.rmtree(path)
        raise


def relative(root, path):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
