"""Per-invocation fal authorization for the vendored authoring stages."""

import json
import os
from pathlib import Path

from filelock import FileLock

from ..workspace import _save

GRANT = "WORKBENCH_FAL_GRANT"


def authorized():
    return bool(os.environ.get(GRANT) and os.environ.get("FAL_KEY"))


def reserve():
    """Count each attempted submission, including ambiguous failures, before dispatch."""
    if not authorized():
        raise ValueError(
            "Paid fal calls require explicit authorization and a positive call cap"
        )
    path = Path(os.environ[GRANT])
    with FileLock(str(path) + ".lock", timeout=10):
        grant = json.loads(path.read_text(encoding="utf-8"))
        if grant["remaining"] <= 0:
            raise ValueError("Authorized fal call cap reached")
        _save(path, {"remaining": grant["remaining"] - 1})


def client():
    if not authorized():
        raise ValueError(
            "fal upload or submission requires an authorized Workbench skill run"
        )
    import fal_client

    return fal_client


def submit(endpoint, arguments):
    sdk = client()
    reserve()
    try:
        return sdk.submit(endpoint, arguments=arguments)
    except Exception:  # noqa: BLE001 - provider diagnostics may contain credentials
        raise RuntimeError(
            "fal submission failed. Check provider history before retrying."
        ) from None


def result(handle):
    try:
        return handle.get()
    except Exception:  # noqa: BLE001 - provider diagnostics may contain credentials
        raise RuntimeError(
            "fal result unavailable. Check the submitted request in provider history."
        ) from None


def upload(path):
    try:
        return client().upload_file(path)
    except Exception:  # noqa: BLE001 - provider diagnostics may contain credentials
        raise RuntimeError(
            "fal upload unavailable. Check authorization and the local input."
        ) from None
