#!/usr/bin/env python3

# FIELD: Report tools
# MODEL: None (SVG Header Generator)
# STEP: report_tools
# USED BY: README.md, work/docs/CODE_MAP.md

"""Generate self-contained animated dark/light SVG headers for the root README.md.

Reads verified metrics from ``docs/report/REPORT_NUMBERS.json`` (and referenced
source JSONs where needed) and writes ``docs/assets/header_dark.svg`` and
``docs/assets/header_light.svg`` using pure CSS/SMIL animations (no JS, no
external fonts or network requests) so GitHub renders them inside ``<img>``.
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

WORK_DIR = Path(__file__).resolve().parent.parent
REPORT_NUMBERS_JSON = WORK_DIR / "docs" / "report" / "REPORT_NUMBERS.json"
HC18_FINAL_JSON = (
    WORK_DIR / "docs" / "results" / "hc18_official" / "metrics_blend_nnunetf01234_ens5_measfix.json"
)
AC_4SEED_JSON = WORK_DIR / "docs" / "results" / "ac_campaign" / "ac_4seed_comparison.json"
ASSETS_DIR = WORK_DIR / "docs" / "assets"


def load_headline_metrics() -> dict[str, str]:
    """Load the three headline metrics from committed report/result JSON files."""
    rn_rows = json.loads(REPORT_NUMBERS_JSON.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in rn_rows if "id" in row}

    # 1. Stillbirth risk AUC (E4 antepartum features only) from REPORT_NUMBERS.json
    e4_row = by_id["stream3_e4_our_xgboost_auc"]
    e4_auc = float(e4_row["value"])

    # 2. AC 4-seed average (642 images): cross-check REPORT_NUMBERS.json + ac_4seed_comparison.json
    ac_4seed_data = json.loads(AC_4SEED_JSON.read_text(encoding="utf-8"))
    ac_mae = float(ac_4seed_data["models"]["ac_4seed_avg_s42_s45"]["ac_mae"])

    # 3. HC18 official test blend (335 images, rank 10)
    hc18_data = json.loads(HC18_FINAL_JSON.read_text(encoding="utf-8"))
    hc_mae = float(hc18_data["aggregates"]["absolute_difference"]["mean"])

    return {
        "hc_mae": f"{hc_mae:.2f} mm",
        "ac_mae": f"{ac_mae:.2f} mm",
        "e4_auc": f"{e4_auc:.3f}",
    }


THEMES = {
    "dark": {
        "bg_start": "#0b1220",
        "bg_end": "#111c2d",
        "border": "#24344d",
        "title": "#f1f5f9",
        "subtitle": "#94a3b8",
        "accent": "#2dd4bf",
        "accent_soft": "#38bdf8",
        "node_bg": "#152238",
        "node_border": "#2a4163",
        "node_text": "#e2e8f0",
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
        "accent": "#0d9488",
        "accent_soft": "#0284c7",
        "node_bg": "#ffffff",
        "node_border": "#cbd5e1",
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


def render_svg(theme_name: str, metrics: dict[str, str]) -> str:
    """Render a self-contained animated SVG banner for the given theme."""
    t = THEMES[theme_name]

    nodes = [
        (36, 174, "Ultrasound", "2D Standard Planes"),
        (246, 194, "Biometry", "HC / AC / FL"),
        (476, 198, "Hadlock Weight", "EFW &amp; Percentile"),
        (710, 174, "Stillbirth Risk", "CDC E4 Model"),
        (920, 164, "Explanations", "SHAP / Grad-CAM"),
    ]
    node_y = 114
    node_h = 56
    mid_y = node_y + node_h // 2

    node_svg_parts = []
    connector_svg_parts = []
    for idx, (nx, nw, title, sub) in enumerate(nodes):
        delay = f"{idx * 0.8:.1f}s"
        cx = nx + nw / 2
        node_svg_parts.append(
            f'<g class="node" style="animation-delay:{delay}">'
            f'<rect x="{nx}" y="{node_y}" width="{nw}" height="{node_h}" rx="10" '
            f'fill="{t["node_bg"]}" stroke="{t["node_border"]}" stroke-width="1.5"/>'
            f'<text x="{cx:.1f}" y="{node_y + 23}" text-anchor="middle" '
            f'class="node-title" fill="{t["node_text"]}">{title}</text>'
            f'<text x="{cx:.1f}" y="{node_y + 42}" text-anchor="middle" '
            f'class="node-sub" fill="{t["node_sub"]}">{sub}</text>'
            f"</g>"
        )
        if idx < len(nodes) - 1:
            next_nx = nodes[idx + 1][0]
            x1 = nx + nw + 4
            x2 = next_nx - 8
            connector_svg_parts.append(
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'stroke="{t["track"]}" stroke-width="2" stroke-linecap="round"/>'
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'class="flow-line" stroke="{t["accent"]}" stroke-width="2.5" '
                f'stroke-linecap="round"/>'
                f'<polygon points="{x2},{mid_y - 4} {x2 + 7},{mid_y} {x2},{mid_y + 4}" '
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
    card_y = 198
    card_h = 104
    card_svg_parts = []
    for cx0, cw, val, label, sub in cards:
        mx = cx0 + cw / 2
        card_svg_parts.append(
            f'<g>'
            f'<rect x="{cx0}" y="{card_y}" width="{cw}" height="{card_h}" rx="12" '
            f'fill="{t["card_bg"]}" stroke="{t["card_border"]}" stroke-width="1.5"/>'
            f'<rect x="{cx0 + 18}" y="{card_y + 16}" width="4" height="72" rx="2" '
            f'fill="{t["accent_soft"]}"/>'
            f'<text x="{cx0 + 34}" y="{card_y + 44}" class="metric-val" '
            f'fill="{t["metric_val"]}">{val}</text>'
            f'<text x="{cx0 + 34}" y="{card_y + 68}" class="metric-label" '
            f'fill="{t["metric_label"]}">{label}</text>'
            f'<text x="{cx0 + 34}" y="{card_y + 88}" class="metric-sub" '
            f'fill="{t["metric_sub"]}">{sub}</text>'
            f"</g>"
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 348" width="1120" height="348" role="img" aria-label="Growth-Bridged Integration of Ultrasound Biometry and Maternal Clinical Data for Explainable Fetal Health and Stillbirth Risk Prediction">
  <defs>
    <linearGradient id="bg-{theme_name}" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{t["bg_start"]}"/>
      <stop offset="100%" stop-color="{t["bg_end"]}"/>
    </linearGradient>
    <style>
      .title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 23px;
        font-weight: 700;
        letter-spacing: -0.2px;
      }}
      .subtitle {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 14px;
        font-weight: 400;
      }}
      .node-title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 14px;
        font-weight: 600;
      }}
      .node-sub {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 11.5px;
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
        animation: flow 2.4s linear infinite;
      }}
      .node {{
        animation: pulse-node 4.0s ease-in-out infinite;
      }}
      @keyframes flow {{
        from {{ stroke-dashoffset: 36; }}
        to {{ stroke-dashoffset: 0; }}
      }}
      @keyframes pulse-node {{
        0%, 100% {{ opacity: 0.92; }}
        50% {{ opacity: 1.0; }}
      }}
    </style>
  </defs>

  <rect x="1" y="1" width="1118" height="346" rx="16" fill="url(#bg-{theme_name})" stroke="{t["border"]}" stroke-width="1.5"/>

  <text x="36" y="42" class="title" fill="{t["title"]}">Growth-Bridged Integration of Ultrasound Biometry and Maternal Clinical Data</text>
  <text x="36" y="66" class="title" fill="{t["title"]}">for Explainable Fetal Health and Stillbirth Risk Prediction</text>
  <text x="36" y="92" class="subtitle" fill="{t["subtitle"]}">Multimodal research pipeline linking 2D fetal ultrasound biometry, Hadlock weight centiles, and antepartum clinical risk.</text>

  {"".join(connector_svg_parts)}
  {"".join(node_svg_parts)}
  {"".join(card_svg_parts)}

  <text x="1084" y="329" text-anchor="end" class="disclaimer" fill="{t["disclaimer"]}">Research prototype. Not a medical device.</text>
</svg>
'''


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_headline_metrics()
    for theme in ("dark", "light"):
        out_path = ASSETS_DIR / f"header_{theme}.svg"
        out_path.write_text(render_svg(theme, metrics), encoding="utf-8", newline="\n")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
