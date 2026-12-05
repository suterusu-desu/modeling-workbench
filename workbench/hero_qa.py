# SPDX-License-Identifier: MIT
"""Pre-export CPU mesh intersection, winding, and topology QA gate for hero packs.

Runs the exact double-precision Moller triangle-triangle intersection and
manifold-winding auditor (`workbench.mesh_untangle`) on hero/garment meshes
before `sandbox.pack/1` publication, emitting a structured `workbench.mesh-qa/1`
JSON report (`reports/mesh-qa.json`).

Default behavior is non-breaking (`strict_qa=False`, report-only). Passing
`strict_qa=True` (or `--strict-qa` on CLI) fails export/verification whenever
any measured defect exceeds its configured threshold.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .mesh_untangle import (
    DEFAULT_AREA_EPS,
    DEFAULT_EPS,
    DEFAULT_WELD_TOL,
    DEFAULT_WITNESS_LIMIT,
    MeshData,
    audit_mesh_files,
    audit_scene_parts,
)
from .trials import fingerprint

SCHEMA = "workbench.mesh-qa/1"

HAIR_CARD_PARTS = frozenset({"Hair", "Lashes", "Brows", "FacialHair"})

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "max_self_intersections": 0,
    "max_cross_penetrations": 0,
    "max_flipped_winding_closed_shells": 0,
    "max_inverted_triangles": 0,
    "max_degenerate_triangles": 0,
    "max_non_manifold_edges": 0,
    "max_open_boundary_edges": None,
    "allow_hair_card_self_intersections": True,
}

_INT_THRESHOLD_KEYS = frozenset(
    {
        "max_self_intersections",
        "max_cross_penetrations",
        "max_flipped_winding_closed_shells",
        "max_inverted_triangles",
        "max_degenerate_triangles",
        "max_non_manifold_edges",
        "max_open_boundary_edges",
    }
)
_BOOL_THRESHOLD_KEYS = frozenset({"allow_hair_card_self_intersections"})


class MeshQAGateError(ValueError):
    """Raised when `strict_qa=True` and mesh QA defects exceed configured limits."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        self.violations: list[dict[str, Any]] = list(
            report.get("gate", {}).get("violations", [])
        )
        label = report.get("model") or "mesh"
        parts = [
            (
                f"{v['metric']}={v['measured']} (limit {v['limit']}"
                + (f"; {v['detail']}" if v.get("detail") else "")
                + ")"
            )
            for v in self.violations
        ]
        detail = ", ".join(parts) if parts else "mesh QA gate failed"
        super().__init__(f"Strict mesh QA failed for {label}: {detail}")


def classify_part_role(name: str) -> str:
    """Map a mesh part name to a canonical hero QA role."""
    base = name.split(":", 1)[-1]
    if base == "Body":
        return "body"
    if base == "Head":
        return "head"
    if base == "Mouth":
        return "mouth"
    if base in ("Eye", "eyeLeft", "eyeRight") or base.startswith("Eye."):
        return "eye"
    if base == "Cornea" or base.startswith("Cornea."):
        return "cornea"
    if base.startswith("Garment."):
        return "garment"
    if base in HAIR_CARD_PARTS or base.startswith("Hair."):
        return "hair"
    return "other"


def resolve_thresholds(
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and merge QA threshold overrides against `DEFAULT_THRESHOLDS`."""
    resolved = dict(DEFAULT_THRESHOLDS)
    if overrides is None:
        return resolved
    if not isinstance(overrides, Mapping):
        msg = "qa_thresholds must be a JSON object / mapping"
        raise ValueError(msg)  # noqa: TRY004
    unknown = sorted(set(overrides) - set(DEFAULT_THRESHOLDS))
    if unknown:
        raise ValueError(f"Unknown mesh QA threshold key(s): {unknown}")
    for key, value in overrides.items():
        if key in _BOOL_THRESHOLD_KEYS:
            if not isinstance(value, bool):
                raise ValueError(f"Mesh QA threshold {key!r} must be a boolean")
            resolved[key] = value
        elif key in _INT_THRESHOLD_KEYS:
            if value is None:
                resolved[key] = None
            elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"Mesh QA threshold {key!r} must be null or a non-negative integer"
                )
            else:
                resolved[key] = int(value)
    return resolved


def resolve_pack_models(target: str | Path) -> tuple[list[Path], str]:
    """Resolve a mesh file (`.glb`/`.obj`) or `sandbox.pack/1` directory to model paths."""
    path = Path(target).resolve(strict=True)
    if path.is_file():
        return [path], path.name
    if not path.is_dir():
        raise ValueError(f"Expected a mesh file or sandbox.pack/1 directory: {path}")
    manifest_path = path / "pack.json"
    if not manifest_path.is_file():
        raise ValueError(f"Pack directory lacks pack.json: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "sandbox.pack/1":
        raise ValueError(
            f"Unsupported pack format {manifest.get('format')!r}; expected 'sandbox.pack/1'"
        )
    models: list[Path] = []
    seen: set[Path] = set()
    for rel_char in manifest.get("characters", []):
        char_path = (path / rel_char).resolve(strict=True)
        if not char_path.is_relative_to(path):
            raise ValueError(f"Character descriptor escapes pack root: {rel_char}")
        char_doc = json.loads(char_path.read_text(encoding="utf-8"))
        model_locator = char_doc.get("model")
        if not isinstance(model_locator, str) or not model_locator:
            raise ValueError(f"Character descriptor missing model locator: {rel_char}")
        model_rel = model_locator.split("#", 1)[0]
        model_path = (char_path.parent / model_rel).resolve(strict=True)
        if not model_path.is_relative_to(path):
            raise ValueError(f"Model locator escapes pack root: {model_locator}")
        if model_path not in seen:
            seen.add(model_path)
            models.append(model_path)
    if not models:
        raise ValueError(f"Pack declares no character model files: {path}")
    label = (
        models[0].relative_to(path).as_posix()
        if len(models) == 1
        else f"{path.name} ({len(models)} models)"
    )
    return models, label


def _format_top_parts(
    parts: Mapping[str, Mapping[str, Any]],
    metric: str,
    *,
    exclude_roles: frozenset[str] = frozenset(),
    limit: int = 5,
) -> str:
    offenders = [
        (name, int(info[metric]))
        for name, info in parts.items()
        if int(info[metric]) > 0 and info["role"] not in exclude_roles
    ]
    offenders.sort(key=lambda item: (-item[1], item[0]))
    if not offenders:
        return ""
    shown = [f"{name} ({count})" for name, count in offenders[:limit]]
    if len(offenders) > limit:
        shown.append(f"+{len(offenders) - limit} more")
    return ", ".join(shown)


def _format_top_cross_pairs(
    critical_pairs: list[dict[str, Any]],
    *,
    limit: int = 5,
) -> str:
    if not critical_pairs:
        return ""
    shown = [
        f"{item['pair']} ({item['cross_penetrations']})"
        for item in critical_pairs[:limit]
    ]
    if len(critical_pairs) > limit:
        shown.append(f"+{len(critical_pairs) - limit} more")
    return ", ".join(shown)


def evaluate_qa_gate(
    audit_report: dict[str, Any],
    *,
    strict_qa: bool = False,
    thresholds: Mapping[str, Any] | None = None,
    model_label: str | None = None,
    model_sha256: str | dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate raw `audit_scene_parts` output against structured hero QA thresholds."""
    cfg = resolve_thresholds(thresholds)
    raw_parts: dict[str, dict[str, Any]] = audit_report["parts"]
    raw_cross: dict[str, dict[str, Any]] = audit_report["cross_pairs"]

    enriched_parts: dict[str, dict[str, Any]] = {}
    for name, info in raw_parts.items():
        role = classify_part_role(name)
        enriched_parts[name] = {
            "role": role,
            **info,
        }

    enriched_cross: dict[str, dict[str, Any]] = {}
    critical_cross_pairs: list[dict[str, Any]] = []
    for key, info in raw_cross.items():
        a_role = enriched_parts[info["a"]]["role"]
        b_role = enriched_parts[info["b"]]["role"]
        entry = {
            **info,
            "a_role": a_role,
            "b_role": b_role,
        }
        enriched_cross[key] = entry
        if info["cross_penetrations"] > 0:
            critical_cross_pairs.append(
                {
                    "pair": key,
                    "a": info["a"],
                    "b": info["b"],
                    "a_role": a_role,
                    "b_role": b_role,
                    "cross_penetrations": int(info["cross_penetrations"]),
                }
            )
    critical_cross_pairs.sort(
        key=lambda item: (-item["cross_penetrations"], item["pair"])
    )

    raw_summary = audit_report["summary"]
    raw_self = int(raw_summary["self_intersections"])
    hair_self = sum(
        int(info["self_intersections"])
        for info in enriched_parts.values()
        if info["role"] == "hair"
    )
    allow_hair_self = bool(cfg["allow_hair_card_self_intersections"])
    gated_self = raw_self - hair_self if allow_hair_self else raw_self

    summary: dict[str, int] = {
        "part_count": int(raw_summary["part_count"]),
        "total_triangles": int(raw_summary["total_triangles"]),
        "self_intersections": gated_self,
        "raw_self_intersections": raw_self,
        "hair_card_self_intersections": hair_self,
        "cross_penetrations": int(raw_summary["cross_penetrations"]),
        "flipped_winding_closed_shells": int(
            raw_summary["negative_volume_closed_components"]
        ),
        "closed_components": int(raw_summary["closed_components"]),
        "degenerate_triangles": int(raw_summary["degenerate_triangles"]),
        "inverted_triangles": int(raw_summary["inverted_triangles"]),
        "degenerate_or_inverted": int(raw_summary["degenerate_or_inverted"]),
        "duplicate_face_pairs": int(raw_summary["duplicate_face_pairs"]),
        "inconsistent_manifold_edges": int(raw_summary["inconsistent_manifold_edges"]),
        "non_orientable_components": int(raw_summary["non_orientable_components"]),
        "open_boundary_edges": int(raw_summary["open_boundary_edges"]),
        "manifold_edges": int(raw_summary["manifold_edges"]),
        "non_manifold_edges": int(raw_summary["non_manifold_edges"]),
    }

    exclude_self_roles = frozenset({"hair"}) if allow_hair_self else frozenset()
    checks: list[tuple[str, str, int, str]] = [
        (
            "self_intersections",
            "max_self_intersections",
            summary["self_intersections"],
            _format_top_parts(
                enriched_parts,
                "self_intersections",
                exclude_roles=exclude_self_roles,
            ),
        ),
        (
            "cross_penetrations",
            "max_cross_penetrations",
            summary["cross_penetrations"],
            _format_top_cross_pairs(critical_cross_pairs),
        ),
        (
            "flipped_winding_closed_shells",
            "max_flipped_winding_closed_shells",
            summary["flipped_winding_closed_shells"],
            _format_top_parts(enriched_parts, "negative_volume_closed_components"),
        ),
        (
            "inverted_triangles",
            "max_inverted_triangles",
            summary["inverted_triangles"],
            _format_top_parts(enriched_parts, "inverted_triangles"),
        ),
        (
            "degenerate_triangles",
            "max_degenerate_triangles",
            summary["degenerate_triangles"],
            _format_top_parts(enriched_parts, "degenerate_triangles"),
        ),
        (
            "non_manifold_edges",
            "max_non_manifold_edges",
            summary["non_manifold_edges"],
            _format_top_parts(enriched_parts, "non_manifold_edges"),
        ),
        (
            "open_boundary_edges",
            "max_open_boundary_edges",
            summary["open_boundary_edges"],
            _format_top_parts(enriched_parts, "open_boundary_edges"),
        ),
    ]

    violations: list[dict[str, Any]] = []
    for metric, limit_key, measured, detail in checks:
        limit = cfg[limit_key]
        if limit is not None and measured > limit:
            violations.append(
                {
                    "metric": metric,
                    "threshold_key": limit_key,
                    "measured": measured,
                    "limit": limit,
                    "detail": detail,
                }
            )

    passed = len(violations) == 0
    status = "passed" if passed else ("failed" if strict_qa else "warn")

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "model": model_label,
        "model_sha256": model_sha256,
        "passed": passed,
        "gate": {
            "strict": bool(strict_qa),
            "status": status,
            "passed": passed,
            "thresholds": cfg,
            "violations": violations,
        },
        "summary": summary,
        "critical_cross_pairs": critical_cross_pairs,
        "parts": enriched_parts,
        "cross_pairs": enriched_cross,
        "elapsed_seconds": float(audit_report["elapsed_seconds"]),
    }
    return report


def compact_summary(
    report: Mapping[str, Any],
    *,
    report_relpath: str = "reports/mesh-qa.json",
) -> dict[str, Any]:
    """Build a compact QA summary block suitable for `reports/export.json`."""
    gate = report["gate"]
    return {
        "schema": report["schema"],
        "report": report_relpath,
        "passed": bool(report["passed"]),
        "status": str(gate["status"]),
        "strict": bool(gate["strict"]),
        "violation_count": len(gate["violations"]),
        "violations": list(gate["violations"]),
        **report["summary"],
    }


def _write_report(path: str | Path, report: dict[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def audit_hero_parts(
    parts: list[MeshData],
    *,
    strict_qa: bool = False,
    thresholds: Mapping[str, Any] | None = None,
    report_path: str | Path | None = None,
    model_label: str = "in-memory",
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Run the pre-export mesh QA gate directly on in-memory `MeshData` parts."""
    raw = audit_scene_parts(
        parts,
        eps=eps,
        area_eps=area_eps,
        weld_tol=weld_tol,
        strict=True,
        witness_limit=witness_limit,
    )
    report = evaluate_qa_gate(
        raw,
        strict_qa=strict_qa,
        thresholds=thresholds,
        model_label=model_label,
    )
    if report_path is not None:
        _write_report(report_path, report)
    if strict_qa and raise_on_fail and not report["passed"]:
        raise MeshQAGateError(report)
    return report


def audit_hero_model(
    target: str | Path,
    *,
    strict_qa: bool = False,
    thresholds: Mapping[str, Any] | None = None,
    report_path: str | Path | None = None,
    model_label: str | None = None,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Run the exact CPU mesh QA gate on a `.glb`/`.obj` file or `sandbox.pack/1` directory."""
    model_paths, default_label = resolve_pack_models(target)
    raw = audit_mesh_files(
        model_paths,
        eps=eps,
        area_eps=area_eps,
        weld_tol=weld_tol,
        strict=True,
        witness_limit=witness_limit,
    )
    if len(model_paths) == 1:
        sha: str | dict[str, str] = fingerprint(model_paths[0])
    else:
        sha = {p.name: fingerprint(p) for p in model_paths}
    report = evaluate_qa_gate(
        raw,
        strict_qa=strict_qa,
        thresholds=thresholds,
        model_label=model_label if model_label is not None else default_label,
        model_sha256=sha,
    )
    if report_path is not None:
        _write_report(report_path, report)
    if strict_qa and raise_on_fail and not report["passed"]:
        raise MeshQAGateError(report)
    return report


def add_cli(commands: Any) -> None:
    """Register `workbench hero-qa` pre-export and pack verification command."""
    p = commands.add_parser(
        "hero-qa",
        help="Run exact CPU intersection, winding, and topology QA on a mesh or sandbox.pack/1",
    )
    p.add_argument(
        "target",
        type=Path,
        help="Path to a .glb/.obj model or a sandbox.pack/1 pack directory",
    )
    p.add_argument(
        "--strict-qa",
        action="store_true",
        help="Exit non-zero (code 2) if measured defects exceed configured thresholds",
    )
    p.add_argument(
        "--report",
        type=Path,
        help="Optional JSON sidecar path (e.g. mesh-qa.json) to write the full report",
    )
    p.add_argument(
        "--include-hair-self",
        action="store_true",
        help="Include Hair card internal self-intersections in the gated self-intersection total",
    )
    p.add_argument("--max-self", type=int, help="Max allowed self-intersections (default: 0)")
    p.add_argument("--max-cross", type=int, help="Max allowed cross-penetrations (default: 0)")
    p.add_argument(
        "--max-flipped-shells",
        type=int,
        help="Max allowed flipped-winding closed shells (default: 0)",
    )
    p.add_argument(
        "--max-inverted",
        type=int,
        help="Max allowed inverted triangles (default: 0)",
    )
    p.add_argument(
        "--max-degenerate",
        type=int,
        help="Max allowed degenerate triangles (default: 0)",
    )
    p.add_argument(
        "--max-non-manifold",
        type=int,
        help="Max allowed non-manifold edges (default: 0)",
    )
    p.add_argument(
        "--max-open-boundary",
        type=int,
        help="Optional max allowed open boundary edges (default: report-only)",
    )
    p.add_argument("--eps", type=float, default=DEFAULT_EPS)
    p.add_argument("--weld-tol", type=float, default=DEFAULT_WELD_TOL)


def run_cli(args: Any) -> dict[str, Any]:
    """Execute `workbench hero-qa`."""
    overrides: dict[str, Any] = {}
    if args.include_hair_self:
        overrides["allow_hair_card_self_intersections"] = False
    for flag, key in (
        ("max_self", "max_self_intersections"),
        ("max_cross", "max_cross_penetrations"),
        ("max_flipped_shells", "max_flipped_winding_closed_shells"),
        ("max_inverted", "max_inverted_triangles"),
        ("max_degenerate", "max_degenerate_triangles"),
        ("max_non_manifold", "max_non_manifold_edges"),
        ("max_open_boundary", "max_open_boundary_edges"),
    ):
        val = getattr(args, flag, None)
        if val is not None:
            overrides[key] = val
    return audit_hero_model(
        args.target,
        strict_qa=bool(args.strict_qa),
        thresholds=overrides or None,
        report_path=args.report,
        eps=args.eps,
        weld_tol=args.weld_tol,
        raise_on_fail=False,
    )
