"""Record style experiments and rank validated results against a baseline."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from check_modifications import check_modifications

DEFAULT_TARGET_SIMILARITY_PCT = 95.0
MAX_DXGI_LOCAL_MIB = 12800.0
MAX_DXGI_NONLOCAL_MIB = 512.0
LEGACY_FIELDS = {
    "skipped_steps": "skipped",
    "valid_steps": "valid_updates",
    "eff_dw": "effective_update_norm",
    "o_ratio": "output_projection_ratio",
    "q_ratio": "query_projection_ratio",
    "sv22": "layer22_top_singular_fraction",
    "gn_max": "max_gradient_norm",
}
SCORE_LIMITS = {"style_similarity_pct": 100, "visual_score": 10, "reference_similarity_pct": 100}
CSV_FIELDS = [
    "experiment_id", "name", "artist", "n_plates", "best_step", "feasible", "ranking_eligible", "verdict",
    "style_similarity_pct", "gap_to_target_pct", "delta_similarity_vs_baseline", "visual_score",
    "reference_similarity_pct", "effective_update_norm", "output_projection_ratio", "query_projection_ratio",
    "layer22_top_singular_fraction", "max_gradient_norm", "dxgi_local_mib", "dxgi_nonlocal_mib", "wall_min",
    "skipped", "valid_updates", "dropped_keys", "artifact_check_passed", "visual_checks_passed",
    "steps_per_sec", "sec_per_step", "peak_vram_mib",
]


@dataclass(frozen=True)
class Feasibility:
    feasible: bool
    reasons: tuple[str, ...]


def _normalize(metrics):
    data = dict(metrics)
    for old, key in LEGACY_FIELDS.items():
        if old in data:
            value = data.pop(old)
            if key in data and (type(data[key]) is not type(value) or data[key] != value):
                value = None  # Conflicting measurements cannot verify a result.
            data[key] = value
    return data


def _bounded(value, limit):
    return type(value) in (int, float) and 0 <= value <= limit


def check_feasibility(metrics: dict[str, Any]) -> Feasibility:
    """Check reported constraints separately from the evidence needed to rank."""
    return _check_constraints(_normalize(metrics))


def _check_constraints(m):
    reasons = []
    for key in ("skipped", "dropped_keys"):
        if key in m and (type(m[key]) is not int or m[key] != 0):
            reasons.append(f"{key} must be zero")
    if "valid_updates" in m and (type(m["valid_updates"]) is not int or m["valid_updates"] <= 0):
        reasons.append("valid_updates must be positive")
    if "step" in m and "valid_updates" in m and (type(m["step"]) is not int or m["step"] != m["valid_updates"]):
        reasons.append("not every step produced a valid update")
    if "best_step" in m and (type(m["best_step"]) is not int or type(m.get("valid_updates")) is not int
                             or not 0 < m["best_step"] <= m["valid_updates"]):
        reasons.append("best_step must be within the valid updates")
    for key in ("artifact_check_passed", "visual_checks_passed"):
        if key in m and m[key] is not True:
            reasons.append(f"{key} must be true")
    if "verdict" in m and str(m["verdict"]).strip().upper() != "PASS":
        reasons.append("verdict is not PASS")
    if "status" in m and m["status"] != "complete":
        reasons.append("training did not complete")
    for key, limit in SCORE_LIMITS.items():
        if key in m and not _bounded(m[key], limit):
            reasons.append(f"{key} outside [0, {limit}]")
            m[key] = None
    for key, limit_key in (("dxgi_local_mib", "max_dxgi_local_mib"), ("peak_vram_mib", "max_vram_mib")):
        if m.get(key) is None and limit_key not in m:
            continue
        limit = m.get(limit_key, MAX_DXGI_LOCAL_MIB)
        if type(limit) not in (int, float) or not 0 < limit < math.inf or not _bounded(m.get(key), limit):
            reasons.append(f"{key} missing or outside memory limit")
    if m.get("dxgi_nonlocal_mib") is not None and not _bounded(m["dxgi_nonlocal_mib"], MAX_DXGI_NONLOCAL_MIB):
        reasons.append("dxgi_nonlocal_mib outside memory limit")
    return Feasibility(not reasons, tuple(reasons))


def _load_metrics(directory):
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def score_experiment(
    exp_dir: Path,
    baseline_report: dict[str, Any] | None = None,
    reference_recipe: Path | None = None,
    target_similarity_pct: float = DEFAULT_TARGET_SIMILARITY_PCT,
    *,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a report even for experiments with incomplete validation."""
    exp_dir = Path(exp_dir)
    meta = _normalize(_load_metrics(exp_dir) if metrics is None else metrics)
    result = _check_constraints(meta)
    reasons = list(result.reasons)
    recipe_path = exp_dir / "recipe.py"
    code_ok = recipe_path.is_file() and check_modifications(recipe_path, reference_recipe)
    if not code_ok:
        reasons.append("recipe missing, invalid or modified outside build_recipe()")
    for key in ("skipped", "valid_updates", "dropped_keys", "artifact_check_passed", "visual_checks_passed",
                "style_similarity_pct"):
        if key not in meta:
            reasons.append(f"missing {key}")

    sim = meta.get("style_similarity_pct")
    report = {key: meta.get(key) for key in CSV_FIELDS}
    report.update(
        experiment_id=meta.get("experiment_id", exp_dir.name),
        name=meta.get("name", exp_dir.name),
        description=meta.get("description", ""),
        hypothesis=meta.get("hypothesis", ""),
        is_baseline=meta.get("is_baseline") is True,
        code_integrity_ok=code_ok,
        feasible=result.feasible and code_ok,
        ranking_eligible=not reasons,
        exclusion_reasons=reasons,
        verdict=meta.get("verdict", "UNVERIFIED" if reasons else "PASS"),
        target_similarity_pct=target_similarity_pct,
        gap_to_target_pct=round(max(0.0, target_similarity_pct - sim), 2) if sim is not None else None,
        outcome_note=meta.get("outcome_note", ""),
        artifact_paths=meta.get("artifact_paths", {}),
    )
    for key, delta in (("style_similarity_pct", "delta_similarity_vs_baseline"),
                       ("visual_score", "delta_visual_score_vs_baseline")):
        base = baseline_report.get(key) if baseline_report and baseline_report.get("ranking_eligible") else None
        report[delta] = round(report[key] - base, 2) if report[key] is not None and base is not None else None
    for key, value in report.items():
        if isinstance(value, float) and not math.isfinite(value):
            report[key] = None
    (exp_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def aggregate_workspace(workspace_dir: Path, reference_recipe: Path | None = None) -> dict[str, Any]:
    """Score each experiment once and retain directory order in the output."""
    workspace_dir = Path(workspace_dir)
    entries = {d: _load_metrics(d) for d in sorted((workspace_dir / "experiments").iterdir())
               if (d / "metrics.json").is_file()}
    # Reserve folder names so a repeated ID can always fall back to its own folder.
    reserved = {d.name for d in entries}
    for directory, metrics in entries.items():
        key = metrics.get("experiment_id")
        if not isinstance(key, str) or not key.strip() or key in reserved:
            metrics["experiment_id"] = directory.name
        else:
            reserved.add(key)
    baseline = next((d for d, m in entries.items() if m.get("is_baseline") is True), None)
    baseline_report = (score_experiment(baseline, None, reference_recipe, metrics=entries[baseline])
                       if baseline else None)
    reports = [
        baseline_report if d == baseline else score_experiment(d, baseline_report, reference_recipe, metrics=m)
        for d, m in entries.items()
    ]
    eligible = [r for r in reports if r["ranking_eligible"]]
    best = max(eligible, key=lambda r: (r["style_similarity_pct"], r["visual_score"] or 0), default=None)

    with (workspace_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)

    index = {
        "target_similarity_pct": DEFAULT_TARGET_SIMILARITY_PCT,
        "total_experiments": len(reports),
        "feasible_experiments": sum(r["feasible"] for r in reports),
        "eligible_experiments": len(eligible),
        "baseline_id": baseline_report["experiment_id"] if baseline_report else None,
        "best_experiment_id": best["experiment_id"] if best else None,
        "best_similarity_pct": best["style_similarity_pct"] if best else None,
        "best_visual_score": best["visual_score"] if best else None,
        "experiments": reports,
    }
    (workspace_dir / "index.json").write_text(json.dumps(index, indent=2, allow_nan=False), encoding="utf-8")
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace-dir", type=Path, required=True)
    p.add_argument("--reference-recipe", type=Path, default=None)
    args = p.parse_args()
    idx = aggregate_workspace(args.workspace_dir, args.reference_recipe)
    print(json.dumps({k: v for k, v in idx.items() if k != "experiments"}, indent=2))
