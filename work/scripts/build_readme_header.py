#!/usr/bin/env python3

# FIELD: Report tools
# MODEL: None (SVG Header & Pipeline Generator)
# STEP: report_tools
# USED BY: README.md, work/docs/CODE_MAP.md

"""Generate self-contained animated dark/light SVG assets for the root README.md.

Reads verified metrics from ``docs/report/REPORT_NUMBERS.json`` (and referenced
source JSONs where needed) and writes:
- ``docs/assets/hero_dark.svg`` & ``docs/assets/hero_light.svg`` (1200x320)
- ``docs/assets/pipeline_dark.svg`` & ``docs/assets/pipeline_light.svg`` (1200x184)

Uses pure CSS/SMIL animations (no JS, no external fonts or network requests) so
GitHub renders them inside ``<img>`` / ``<picture>``.
"""

from __future__ import annotations

import json
from pathlib import Path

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


THEMES = {
    "dark": {
        "bg_start": "#0b1220",
        "bg_end": "#101b2e",
        "border": "#22334d",
        "title": "#f8fafc",
        "subtitle": "#94a3b8",
        "wave": "#2dd4bf",
        "wave_soft": "#38bdf8",
        "accent": "#2dd4bf",
        "accent_soft": "#38bdf8",
        "node_bg": "#152238",
        "node_border": "#2d466b",
        "node_text": "#f1f5f9",
        "node_sub": "#94a3b8",
        "track": "#1e324d",
    },
    "light": {
        "bg_start": "#f8fafc",
        "bg_end": "#eff6ff",
        "border": "#cbd5e1",
        "title": "#0f172a",
        "subtitle": "#475569",
        "wave": "#0d9488",
        "wave_soft": "#0284c7",
        "accent": "#0d9488",
        "accent_soft": "#0284c7",
        "node_bg": "#ffffff",
        "node_border": "#bfdbfe",
        "node_text": "#0f172a",
        "node_sub": "#475569",
        "track": "#cbd5e1",
    },
}


def render_hero_svg(theme_name: str) -> str:
    """Render slim 1200x320 hero banner with title, tagline, and subtle wave background."""
    t = THEMES[theme_name]
    wave_d = (
        "M -240 245 Q -165 245 -135 245 L -115 245 L -102 222 L -88 268 L -72 194 "
        "L -56 282 L -42 245 Q 35 245 120 245 L 140 245 L 154 224 L 168 266 L 184 198 "
        "L 200 280 L 214 245 Q 300 245 385 245 L 405 245 L 418 222 L 432 268 L 448 194 "
        "L 464 282 L 478 245 Q 565 245 650 245 L 670 245 L 684 224 L 698 266 L 714 198 "
        "L 730 280 L 744 245 Q 830 245 915 245 L 935 245 L 948 222 L 962 268 L 978 194 "
        "L 994 282 L 1008 245 Q 1095 245 1180 245 L 1200 245 L 1214 224 L 1228 266 L 1244 198 "
        "L 1260 280 L 1274 245 Q 1350 245 1440 245"
    )
    sine_d = (
        "M -200 92 C -50 42, 100 142, 250 92 C 400 42, 550 142, 700 92 "
        "C 850 42, 1000 142, 1150 92 C 1300 42, 1450 142, 1600 92"
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" width="1200" height="320" role="img" aria-label="Growth-Bridged Ultrasound and Clinical Data for Fetal Health and Stillbirth Prediction">
  <defs>
    <linearGradient id="hero-bg-{theme_name}" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{t["bg_start"]}"/>
      <stop offset="100%" stop-color="{t["bg_end"]}"/>
    </linearGradient>
    <radialGradient id="hero-glow-{theme_name}" cx="50%" cy="42%" r="55%">
      <stop offset="0%" stop-color="{t["wave_soft"]}" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="{t["wave_soft"]}" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="hero-clip-{theme_name}">
      <rect x="2" y="2" width="1196" height="316" rx="16"/>
    </clipPath>
    <style>
      .hero-title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 44px;
        font-weight: 800;
        letter-spacing: -0.6px;
      }}
      .hero-sub {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 20.5px;
        font-weight: 400;
      }}
      .wave-drift {{
        animation: wave-shift 14s linear infinite;
      }}
      .sine-drift {{
        animation: sine-shift 18s linear infinite;
      }}
      @keyframes wave-shift {{
        from {{ transform: translateX(0px); }}
        to {{ transform: translateX(-264px); }}
      }}
      @keyframes sine-shift {{
        from {{ transform: translateX(0px); }}
        to {{ transform: translateX(-450px); }}
      }}
    </style>
  </defs>

  <rect x="1" y="1" width="1198" height="318" rx="16" fill="url(#hero-bg-{theme_name})" stroke="{t["border"]}" stroke-width="1.5"/>
  <rect x="1" y="1" width="1198" height="318" rx="16" fill="url(#hero-glow-{theme_name})"/>

  <g clip-path="url(#hero-clip-{theme_name})">
    <path class="sine-drift" d="{sine_d}" fill="none" stroke="{t["wave_soft"]}" stroke-width="1.8" opacity="0.13"/>
    <path class="wave-drift" d="{wave_d}" fill="none" stroke="{t["wave"]}" stroke-width="2" opacity="0.14"/>
  </g>

  <text x="600" y="124" text-anchor="middle" class="hero-title" fill="{t["title"]}">Growth-Bridged Ultrasound &amp; Clinical Data</text>
  <text x="600" y="178" text-anchor="middle" class="hero-title" fill="{t["title"]}">for Fetal Health and Stillbirth Prediction</text>
  <text x="600" y="232" text-anchor="middle" class="hero-sub" fill="{t["subtitle"]}">Integration of 2D ultrasound biometry, Hadlock growth centiles, and antepartum risk</text>
</svg>
'''


def render_pipeline_svg(theme_name: str) -> str:
    """Render dedicated 1200x184 animated architecture pipeline figure."""
    t = THEMES[theme_name]
    nodes = [
        (24, 192, "Ultrasound", "2D Standard Planes"),
        (258, 188, "Biometry", "HC / AC / FL"),
        (488, 216, "Hadlock Weight", "EFW &amp; Percentile"),
        (746, 192, "Stillbirth Risk", "CDC E4 Model"),
        (980, 196, "Explanations", "SHAP / Grad-CAM"),
    ]
    node_y = 42
    node_h = 100
    mid_y = node_y + node_h // 2

    node_parts = []
    conn_parts = []
    for idx, (nx, nw, title, sub) in enumerate(nodes):
        delay = f"{idx * 0.9:.1f}s"
        cx = nx + nw / 2
        node_parts.append(
            f'<g class="node" style="animation-delay:{delay}">'
            f'<rect x="{nx}" y="{node_y}" width="{nw}" height="{node_h}" rx="14" '
            f'fill="{t["node_bg"]}" stroke="{t["node_border"]}" stroke-width="1.75"/>'
            f'<text x="{cx:.1f}" y="{node_y + 42}" text-anchor="middle" '
            f'class="node-title" fill="{t["node_text"]}">{title}</text>'
            f'<text x="{cx:.1f}" y="{node_y + 70}" text-anchor="middle" '
            f'class="node-sub" fill="{t["node_sub"]}">{sub}</text>'
            f"</g>"
        )
        if idx < len(nodes) - 1:
            next_nx = nodes[idx + 1][0]
            x1 = nx + nw + 4
            x2 = next_nx - 10
            dot_begin = f"{idx * 0.6:.1f}s"
            conn_parts.append(
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'stroke="{t["track"]}" stroke-width="3" stroke-linecap="round"/>'
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'class="flow-line" stroke="{t["accent"]}" stroke-width="3" '
                f'stroke-linecap="round"/>'
                f'<circle cx="{x1}" cy="{mid_y}" r="3.8" fill="{t["accent_soft"]}" opacity="0">'
                f'<animate attributeName="cx" from="{x1}" to="{x2}" '
                f'dur="3.0s" begin="{dot_begin}" repeatCount="indefinite"/>'
                f'<animate attributeName="opacity" values="0;0.95;0.95;0" keyTimes="0;0.15;0.85;1" '
                f'dur="3.0s" begin="{dot_begin}" repeatCount="indefinite"/>'
                f"</circle>"
                f'<polygon points="{x2},{mid_y - 5.5} {x2 + 9},{mid_y} {x2},{mid_y + 5.5}" '
                f'fill="{t["accent"]}"/>'
            )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 184" width="1200" height="184" role="img" aria-label="Architecture pipeline from Ultrasound to Biometry HC/AC/FL, Hadlock weight and percentile, Stillbirth risk, and SHAP/Grad-CAM explanations">
  <defs>
    <linearGradient id="pipe-bg-{theme_name}" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{t["bg_start"]}"/>
      <stop offset="100%" stop-color="{t["bg_end"]}"/>
    </linearGradient>
    <style>
      .node-title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 19px;
        font-weight: 700;
      }}
      .node-sub {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 14.5px;
        font-weight: 400;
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

  <rect x="1" y="1" width="1198" height="182" rx="16" fill="url(#pipe-bg-{theme_name})" stroke="{t["border"]}" stroke-width="1.5"/>
  {"".join(conn_parts)}
  {"".join(node_parts)}
</svg>
'''


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_headline_metrics()
    print(f"Verified headline metrics: {metrics}")
    for theme in ("dark", "light"):
        hero_p = ASSETS_DIR / f"hero_{theme}.svg"
        hero_p.write_text(render_hero_svg(theme), encoding="utf-8", newline="\n")
        print(f"Wrote {hero_p}")

        pipe_p = ASSETS_DIR / f"pipeline_{theme}.svg"
        pipe_p.write_text(render_pipeline_svg(theme), encoding="utf-8", newline="\n")
        print(f"Wrote {pipe_p}")


if __name__ == "__main__":
    main()
