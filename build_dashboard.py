"""Render a zero-dependency offline dashboard.html from moss-style-discovery index.json."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def _fmt(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:{fmt}}{suffix}"
    return f"{val}{suffix}"


def _build_svg(experiments: list[dict[str, Any]], target_pct: float) -> str:
    pts = [(i, e) for i, e in enumerate(experiments) if e.get("style_similarity_pct") is not None]
    w, h, pad_l, pad_r, pad_t, pad_b = 920, 260, 52, 24, 24, 42
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
    y_min, y_max = 30.0, 100.0

    def sx(idx: int, total: int) -> float:
        return pad_l + (plot_w * idx / max(1, total - 1)) if total > 1 else pad_l + plot_w / 2

    def sy(val: float) -> float:
        clamped = max(y_min, min(y_max, val))
        return pad_t + plot_h * (1.0 - (clamped - y_min) / (y_max - y_min))

    lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="260" role="img" aria-label="Style similarity progression">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#0f172a" rx="6"/>',
    ]
    for tick in (40, 60, 80, 90, 95, 100):
        y = sy(float(tick))
        dash = ' stroke-dasharray="6,4"' if tick == int(target_pct) else ""
        stroke = "#22c55e" if tick == int(target_pct) else "#1e293b"
        sw = "2" if tick == int(target_pct) else "1"
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        label = f"{tick}% TARGET" if tick == int(target_pct) else f"{tick}%"
        fill = "#4ade80" if tick == int(target_pct) else "#94a3b8"
        lines.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{fill}">{label}</text>')

    if len(pts) >= 2:
        poly = " ".join(f"{sx(k, len(pts)):.1f},{sy(float(e['style_similarity_pct'])):.1f}" for k, (_, e) in enumerate(pts))
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{poly}"/>')

    for k, (_, e) in enumerate(pts):
        cx = sx(k, len(pts))
        cy = sy(float(e["style_similarity_pct"]))
        color = "#22c55e" if e.get("ranking_eligible") else "#f87171"
        if e.get("is_baseline") and e.get("ranking_eligible"):
            color = "#facc15"
        name = html.escape(str(e.get("name", e.get("experiment_id", "")))[:18])
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}" stroke="#020617" stroke-width="2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{cy - 10:.1f}" text-anchor="middle" font-size="11" fill="#e2e8f0">{e["style_similarity_pct"]:.0f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" font-size="10" fill="#94a3b8">{name}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def render_dashboard(workspace_dir: Path) -> Path:
    workspace_dir = Path(workspace_dir)
    index = json.loads((workspace_dir / "index.json").read_text(encoding="utf-8"))
    exps = index.get("experiments", [])
    target = float(index.get("target_similarity_pct", 95.0))
    best_id = index.get("best_experiment_id")
    best_sim = index.get("best_similarity_pct")
    best_score = index.get("best_visual_score")
    gap = round(max(0.0, target - float(best_sim)), 1) if best_sim is not None else None

    rows_html = []
    for e in exps:
        if not e.get("ranking_eligible"):
            badge_cls, badge_txt = "fail", "UNRANKED"
        elif e.get("experiment_id") == best_id:
            badge_cls, badge_txt = "best", "BEST"
        elif e.get("is_baseline"):
            badge_cls, badge_txt = "base", "BASELINE"
        else:
            badge_cls, badge_txt = "pass", "RANKED"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(e.get('experiment_id', '')))}</code></td>"
            f"<td><span class='badge {badge_cls}'>{badge_txt}</span></td>"
            f"<td><strong>{html.escape(str(e.get('name', '')))}</strong><div class='sub'>{html.escape(str(e.get('hypothesis', '')))}</div></td>"
            f"<td><strong>{_fmt(e.get('style_similarity_pct'), '.1f', '%')}</strong></td>"
            f"<td>{_fmt(e.get('visual_score'), '.1f')}</td>"
            f"<td>{_fmt(e.get('effective_update_norm'), '.4f')}</td>"
            f"<td>{_fmt(e.get('output_projection_ratio'), '.3f')} / {_fmt(e.get('query_projection_ratio'), '.3f')}</td>"
            f"<td>{_fmt(e.get('layer22_top_singular_fraction'), '.4f')}</td>"
            f"<td>{_fmt(e.get('peak_vram_mib'), '.0f')}</td>"
            f"<td>{_fmt(e.get('dxgi_local_mib'), '.0f')} / {_fmt(e.get('dxgi_nonlocal_mib'), '.0f')}</td>"
            f"<td>{_fmt(e.get('wall_min'), '.1f', 'm')}</td>"
            f"<td>{html.escape(str(e.get('outcome_note', '')))}</td>"
            "</tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MOSS Style Recipe Discovery Dashboard (Target: {target:.0f}%)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  .muted {{ color:#94a3b8; font-size:13px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px 16px; }}
  .card .k {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .card .v {{ font-size:26px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#0f172a; border:1px solid #1e293b; border-radius:10px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:10px 10px; border-bottom:1px solid #1e293b; text-align:left; vertical-align:top; }}
  th {{ background:#111c33; color:#cbd5e1; font-weight:600; }}
  .sub {{ color:#94a3b8; font-size:12px; margin-top:3px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .badge.best {{ background:#14532d; color:#86efac; }}
  .badge.pass {{ background:#0c4a6e; color:#7dd3fc; }}
  .badge.base {{ background:#422006; color:#fde047; }}
  .badge.fail {{ background:#450a0a; color:#fca5a5; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>MOSS Style Recipe Discovery Dashboard</h1>
  <div class="muted">Training telemetry alone does not establish visual fidelity.</div>
  <div class="kpis">
    <div class="card"><div class="k">Best Ranked Similarity</div><div class="v">{_fmt(best_sim, '.1f', '%')}</div></div>
    <div class="card"><div class="k">Gap to {target:.0f}% Target</div><div class="v">{_fmt(gap, '.1f', '%')}</div></div>
    <div class="card"><div class="k">Visual Score of Best Match</div><div class="v">{_fmt(best_score, '.1f', ' / 10')}</div></div>
    <div class="card"><div class="k">Experiments</div><div class="v">{index.get('eligible_experiments', 0)} ranked / {index.get('total_experiments', 0)} total</div></div>
  </div>
  <div class="card" style="margin-bottom:18px;">{_build_svg(exps, target)}</div>
  <table>
    <thead><tr><th>ID</th><th>Status</th><th>Experiment &amp; Hypothesis</th><th>Sim %</th><th>Visual Score</th><th>Update Norm</th><th>O / Q Ratios</th><th>Layer 22 Top SV Fraction</th><th>Peak VRAM (MiB)</th><th>DXGI L/NL (MiB)</th><th>Wall</th><th>Outcome</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</div>
</body>
</html>
"""
    out = workspace_dir / "dashboard.html"
    out.write_text(doc, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace-dir", type=Path, required=True)
    args = p.parse_args()
    path = render_dashboard(args.workspace_dir)
    print(f"WROTE {path}")
