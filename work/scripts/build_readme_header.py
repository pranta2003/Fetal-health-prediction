#!/usr/bin/env python3

# FIELD: Report tools
# MODEL: None (SVG Header Generator)
# STEP: report_tools
# USED BY: README.md, work/docs/CODE_MAP.md

"""Generate self-contained animated dark/light SVG headers for the root README.md.

Reads verified metrics from ``docs/report/REPORT_NUMBERS.json`` (and referenced
source JSONs where needed) and package versions from ``requirements.txt`` /
installed Python packages, then writes ``docs/assets/header_dark.svg`` and
``docs/assets/header_light.svg`` using pure CSS/SMIL animations (no JS, no
external fonts or network requests) so GitHub renders them inside ``<img>``.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

WORK_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = WORK_DIR.parent
REPORT_NUMBERS_JSON = WORK_DIR / "docs" / "report" / "REPORT_NUMBERS.json"
HC18_FINAL_JSON = (
    WORK_DIR / "docs" / "results" / "hc18_official" / "metrics_blend_nnunetf01234_ens5_measfix.json"
)
AC_4SEED_JSON = WORK_DIR / "docs" / "results" / "ac_campaign" / "ac_4seed_comparison.json"
REQUIREMENTS_FILES = [WORK_DIR / "requirements.txt", REPO_ROOT / "requirements.txt"]
ASSETS_DIR = WORK_DIR / "docs" / "assets"


def load_headline_metrics() -> dict[str, str]:
    """Load the three headline metrics from committed report/result JSON files."""
    rn_rows = json.loads(REPORT_NUMBERS_JSON.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in rn_rows if "id" in row}

    e4_auc = float(by_id["stream3_e4_our_xgboost_auc"]["value"])
    ac_4seed_data = json.loads(AC_4SEED_JSON.read_text(encoding="utf-8"))
    ac_mae = float(ac_4seed_data["models"]["ac_4seed_avg_s42_s45"]["ac_mae"])
    hc18_data = json.loads(HC18_FINAL_JSON.read_text(encoding="utf-8"))
    hc_mae = float(hc18_data["aggregates"]["absolute_difference"]["mean"])

    return {
        "hc_mae": f"{hc_mae:.2f} mm",
        "ac_mae": f"{ac_mae:.2f} mm",
        "e4_auc": f"{e4_auc:.3f}",
    }


def _parse_pinned_requirements() -> dict[str, str]:
    """Extract exact == pins from requirements.txt files if present."""
    pins: dict[str, str] = {}
    for req_path in REQUIREMENTS_FILES:
        if not req_path.is_file():
            continue
        for raw_line in req_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.match(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)$", line)
            if m:
                pins.setdefault(m.group(1).lower(), m.group(2))
    return pins


def _resolve_pkg_label(display: str, dist_name: str | None, pins: dict[str, str]) -> str:
    """Return 'Name version' from requirements pin or installed metadata, else 'Name'."""
    if dist_name is None:
        return display
    key = dist_name.lower()
    if key in pins:
        return f"{display} {pins[key]}"
    try:
        return f"{display} {md.version(dist_name)}"
    except md.PackageNotFoundError:
        return display


def load_tech_badges() -> tuple[list[str], list[str]]:
    """Build two balanced rows of tech-stack badge labels from environment & requirements."""
    pins = _parse_pinned_requirements()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    row1 = [
        f"Python {py_ver}",
        _resolve_pkg_label("PyTorch", "torch", pins),
        _resolve_pkg_label("nnU-Net v2", "nnunetv2", pins),
        _resolve_pkg_label("segmentation-models-pytorch", "segmentation-models-pytorch", pins),
        _resolve_pkg_label("timm", "timm", pins),
    ]
    row2 = [
        _resolve_pkg_label("XGBoost", "xgboost", pins),
        _resolve_pkg_label("LightGBM", "lightgbm", pins),
        _resolve_pkg_label("CatBoost", "catboost", pins),
        _resolve_pkg_label("SHAP", "shap", pins),
    ]

    # Only include a project version badge if a VERSION file or git tag actually exists
    for ver_file in (REPO_ROOT / "VERSION", WORK_DIR / "VERSION"):
        if ver_file.is_file():
            v = ver_file.read_text(encoding="utf-8").strip()
            if v:
                row2.append(v)
                break
    else:
        try:
            tag = subprocess.check_output(
                ["git", "describe", "--tags", "--exact-match"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if tag:
                row2.append(tag)
        except Exception:
            pass

    return row1, row2


THEMES = {
    "dark": {
        "bg_start": "#0b1220",
        "bg_end": "#111c2d",
        "border": "#24344d",
        "title": "#f8fafc",
        "subtitle": "#94a3b8",
        "pill_bg": "#142136",
        "pill_border": "#2a4163",
        "pill_text": "#cbd5e1",
        "accent": "#2dd4bf",
        "accent_soft": "#38bdf8",
        "node_bg": "#152238",
        "node_border": "#2d466b",
        "node_text": "#f1f5f9",
        "node_sub": "#94a3b8",
        "card_bg": "#131f33",
        "card_border": "#263b59",
        "metric_val": "#2dd4bf",
        "metric_label": "#e2e8f0",
        "metric_sub": "#94a3b8",
        "disclaimer": "#64748b",
        "track": "#1e324d",
    },
    "light": {
        "bg_start": "#f8fafc",
        "bg_end": "#eff6ff",
        "border": "#cbd5e1",
        "title": "#0f172a",
        "subtitle": "#475569",
        "pill_bg": "#ffffff",
        "pill_border": "#cbd5e1",
        "pill_text": "#334155",
        "accent": "#0d9488",
        "accent_soft": "#0284c7",
        "node_bg": "#ffffff",
        "node_border": "#bfdbfe",
        "node_text": "#0f172a",
        "node_sub": "#475569",
        "card_bg": "#ffffff",
        "card_border": "#cbd5e1",
        "metric_val": "#0f766e",
        "metric_label": "#0f172a",
        "metric_sub": "#475569",
        "disclaimer": "#64748b",
        "track": "#cbd5e1",
    },
}


def _render_badge_row(labels: list[str], y: int, t: dict[str, str]) -> str:
    """Render a horizontally centred row of pill badges."""
    gap = 10
    pad_x = 14
    char_w = 7.1
    pills = [(lbl, max(72, round(len(lbl) * char_w + 2 * pad_x))) for lbl in labels]
    total_w = sum(w for _, w in pills) + gap * (len(pills) - 1)
    x = (1120 - total_w) / 2
    parts = []
    for lbl, pw in pills:
        cx = x + pw / 2
        parts.append(
            f'<rect x="{x:.1f}" y="{y}" width="{pw}" height="24" rx="12" '
            f'fill="{t["pill_bg"]}" stroke="{t["pill_border"]}" stroke-width="1"/>'
            f'<text x="{cx:.1f}" y="{y + 16}" text-anchor="middle" '
            f'class="pill-text" fill="{t["pill_text"]}">{escape(lbl)}</text>'
        )
        x += pw + gap
    return "".join(parts)


def render_svg(
    theme_name: str,
    metrics: dict[str, str],
    badge_rows: tuple[list[str], list[str]],
) -> str:
    """Render a self-contained centred animated SVG banner for the given theme."""
    t = THEMES[theme_name]

    # Centred, larger pipeline (x = 36 .. 1084 -> total width 1048)
    nodes = [
        (36, 174, "Ultrasound", "2D Standard Planes"),
        (246, 176, "Biometry", "HC / AC / FL"),
        (458, 200, "Hadlock Weight", "EFW &amp; Percentile"),
        (694, 176, "Stillbirth Risk", "CDC E4 Model"),
        (906, 178, "Explanations", "SHAP / Grad-CAM"),
    ]
    node_y = 222
    node_h = 66
    mid_y = node_y + node_h // 2

    node_svg_parts = []
    connector_svg_parts = []
    for idx, (nx, nw, title, sub) in enumerate(nodes):
        delay = f"{idx * 0.9:.1f}s"
        cx = nx + nw / 2
        node_svg_parts.append(
            f'<g class="node" style="animation-delay:{delay}">'
            f'<rect x="{nx}" y="{node_y}" width="{nw}" height="{node_h}" rx="12" '
            f'fill="{t["node_bg"]}" stroke="{t["node_border"]}" stroke-width="1.5"/>'
            f'<text x="{cx:.1f}" y="{node_y + 27}" text-anchor="middle" '
            f'class="node-title" fill="{t["node_text"]}">{title}</text>'
            f'<text x="{cx:.1f}" y="{node_y + 48}" text-anchor="middle" '
            f'class="node-sub" fill="{t["node_sub"]}">{sub}</text>'
            f"</g>"
        )
        if idx < len(nodes) - 1:
            next_nx = nodes[idx + 1][0]
            x1 = nx + nw + 4
            x2 = next_nx - 9
            dot_begin = f"{idx * 0.6:.1f}s"
            connector_svg_parts.append(
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'stroke="{t["track"]}" stroke-width="2.5" stroke-linecap="round"/>'
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'class="flow-line" stroke="{t["accent"]}" stroke-width="2.5" '
                f'stroke-linecap="round"/>'
                f'<circle cx="{x1}" cy="{mid_y}" r="3.2" fill="{t["accent_soft"]}" opacity="0">'
                f'<animate attributeName="cx" from="{x1}" to="{x2}" '
                f'dur="3.0s" begin="{dot_begin}" repeatCount="indefinite"/>'
                f'<animate attributeName="opacity" values="0;0.9;0.9;0" keyTimes="0;0.15;0.85;1" '
                f'dur="3.0s" begin="{dot_begin}" repeatCount="indefinite"/>'
                f"</circle>"
                f'<polygon points="{x2},{mid_y - 4.5} {x2 + 8},{mid_y} {x2},{mid_y + 4.5}" '
                f'fill="{t["accent"]}"/>'
            )

    cards = [
        (
            36,
            332,
            escape(metrics["hc_mae"]),
            "HC18 Official Test (Rank 10)",
            "5-fold nnU-Net + EffNet-B4 blend (335 images)",
        ),
        (
            394,
            332,
            escape(metrics["ac_mae"]),
            "AC 4-Seed Average",
            "5-fold CV, 642 images (501 patients)",
        ),
        (
            752,
            332,
            f"AUC {escape(metrics['e4_auc'])}",
            "Stillbirth Risk (E4)",
            "Antepartum features only (CDC test &gt;= 2022)",
        ),
    ]
    card_y = 314
    card_h = 102
    card_svg_parts = []
    for cx0, cw, val, label, sub in cards:
        card_svg_parts.append(
            f'<g>'
            f'<rect x="{cx0}" y="{card_y}" width="{cw}" height="{card_h}" rx="12" '
            f'fill="{t["card_bg"]}" stroke="{t["card_border"]}" stroke-width="1.5"/>'
            f'<rect x="{cx0 + 18}" y="{card_y + 16}" width="4" height="70" rx="2" '
            f'fill="{t["accent_soft"]}"/>'
            f'<text x="{cx0 + 34}" y="{card_y + 43}" class="metric-val" '
            f'fill="{t["metric_val"]}">{val}</text>'
            f'<text x="{cx0 + 34}" y="{card_y + 67}" class="metric-label" '
            f'fill="{t["metric_label"]}">{label}</text>'
            f'<text x="{cx0 + 34}" y="{card_y + 87}" class="metric-sub" '
            f'fill="{t["metric_sub"]}">{sub}</text>'
            f"</g>"
        )

    badges_svg = _render_badge_row(badge_rows[0], 136, t) + _render_badge_row(badge_rows[1], 166, t)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 452" width="1120" height="452" role="img" aria-label="Growth-Bridged Integration of Ultrasound Biometry and Maternal Clinical Data for Explainable Fetal Health and Stillbirth Risk Prediction">
  <defs>
    <linearGradient id="bg-{theme_name}" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{t["bg_start"]}"/>
      <stop offset="100%" stop-color="{t["bg_end"]}"/>
    </linearGradient>
    <style>
      .title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 26px;
        font-weight: 800;
        letter-spacing: -0.3px;
      }}
      .subtitle {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 14px;
        font-weight: 400;
      }}
      .pill-text {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 11.5px;
        font-weight: 500;
      }}
      .node-title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 15.5px;
        font-weight: 700;
      }}
      .node-sub {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 12px;
        font-weight: 400;
      }}
      .metric-val {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 26px;
        font-weight: 700;
      }}
      .metric-label {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 14px;
        font-weight: 600;
      }}
      .metric-sub {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 12px;
        font-weight: 400;
      }}
      .disclaimer {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 11.5px;
        font-weight: 500;
      }}
      .flow-line {{
        stroke-dasharray: 8 10;
        animation: flow 2.8s linear infinite;
      }}
      .node {{
        animation: pulse-node 4.5s ease-in-out infinite;
      }}
      @keyframes flow {{
        from {{ stroke-dashoffset: 36; }}
        to {{ stroke-dashoffset: 0; }}
      }}
      @keyframes pulse-node {{
        0%, 100% {{ opacity: 0.93; }}
        50% {{ opacity: 1.0; }}
      }}
    </style>
  </defs>

  <rect x="1" y="1" width="1118" height="450" rx="16" fill="url(#bg-{theme_name})" stroke="{t["border"]}" stroke-width="1.5"/>

  <text x="560" y="48" text-anchor="middle" class="title" fill="{t["title"]}">Growth-Bridged Integration of Ultrasound Biometry and Maternal Clinical Data</text>
  <text x="560" y="80" text-anchor="middle" class="title" fill="{t["title"]}">for Explainable Fetal Health and Stillbirth Risk Prediction</text>
  <text x="560" y="110" text-anchor="middle" class="subtitle" fill="{t["subtitle"]}">Multimodal research pipeline linking 2D fetal ultrasound biometry, Hadlock weight centiles, and antepartum clinical risk.</text>

  {badges_svg}
  {"".join(connector_svg_parts)}
  {"".join(node_svg_parts)}
  {"".join(card_svg_parts)}

  <text x="560" y="437" text-anchor="middle" class="disclaimer" fill="{t["disclaimer"]}">Research prototype. Not a medical device.</text>
</svg>
'''


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_headline_metrics()
    badge_rows = load_tech_badges()
    for theme in ("dark", "light"):
        out_path = ASSETS_DIR / f"header_{theme}.svg"
        out_path.write_text(render_svg(theme, metrics, badge_rows), encoding="utf-8", newline="\n")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
