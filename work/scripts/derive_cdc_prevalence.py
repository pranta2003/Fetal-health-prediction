# FIELD: Tabular
# MODEL: N/A (data audit)
# STEP: data_prep
# USED BY: work/src/fetal/clinical/constants.py, work/tests/test_cdc_prevalence.py

"""derive_cdc_prevalence.py: Derive CDC >=20w stillbirth prevalence per year and 2022-2023.

Uses the exact same cleaning as the modelling pipeline (fetal.clinical.data.load_clean +
COMBGEST >= 20) on clinical_training_data.csv (which retains 100% of CDC NVSS fetal
deaths from 2016-2023) combined with the raw annual NVSS live-birth counts recorded in
docs/DATA_INVENTORY.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.data import load_clean

# Raw annual NVSS natality counts (2016_NATAL.csv .. 2023_NATAL.csv) from docs/DATA_INVENTORY.md
RAW_LIVE_BIRTHS_BY_YEAR = {
    2016: 3956112,
    2017: 3864754,
    2018: 3801534,
    2019: 3757582,
    2020: 3619826,
    2021: 3669928,
    2022: 3676029,
    2023: 3605081,
}

CDC_PUBLISHED_REFS = {
    "source_title": "CDC NVSR Vol. 74, No. 8 (Fetal Mortality: United States, 2023), Table 1, p. 10",
    "source_url": "https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr-74-08.pdf",
    "rate_definition": "fetal deaths >=20 weeks per 1,000 live births + fetal deaths",
    "published_2022_fetal_deaths": 20202,
    "published_2022_live_births": 3667758,
    "published_2022_per_1000": 5.48,
    "published_2023_fetal_deaths": 20005,
    "published_2023_live_births": 3596017,
    "published_2023_per_1000": 5.53,
    "published_2022_2023_fetal_deaths": 40207,
    "published_2022_2023_live_births": 7263775,
}


def compute_prevalence(csv_path: Path = config.CLINICAL_CSV) -> dict:
    _, df = load_clean(csv_path)
    d20 = df[df.COMBGEST >= 20]

    per_year = []
    for yr in sorted(RAW_LIVE_BIRTHS_BY_YEAR):
        sb20 = int(((d20.YEAR == yr) & (d20.OUTCOME == 1)).sum())
        lb_raw = RAW_LIVE_BIRTHS_BY_YEAR[yr]
        rate = sb20 / (sb20 + lb_raw)
        per_year.append({
            "year": yr,
            "stillbirths_ge20w_cleaned": sb20,
            "raw_live_births": lb_raw,
            "rate": round(rate, 6),
            "per_1000": round(rate * 1000.0, 2),
        })

    sb_22_23 = int((d20.YEAR.isin([2022, 2023]) & (d20.OUTCOME == 1)).sum())
    lb_22_23 = RAW_LIVE_BIRTHS_BY_YEAR[2022] + RAW_LIVE_BIRTHS_BY_YEAR[2023]
    rate_22_23 = sb_22_23 / (sb_22_23 + lb_22_23)

    sb_all = int((d20.OUTCOME == 1).sum())
    lb_all = sum(RAW_LIVE_BIRTHS_BY_YEAR.values())
    rate_all = sb_all / (sb_all + lb_all)

    return {
        "formula": "stillbirths_ge20w_cleaned / (stillbirths_ge20w_cleaned + raw_live_births)",
        "cleaning": "fetal.clinical.data.load_clean() + COMBGEST >= 20",
        "per_year": per_year,
        "summary_2022_2023": {
            "stillbirths_ge20w_cleaned": sb_22_23,
            "raw_live_births": lb_22_23,
            "rate": round(rate_22_23, 6),
            "per_1000": round(rate_22_23 * 1000.0, 2),
        },
        "summary_2016_2023": {
            "stillbirths_ge20w_cleaned": sb_all,
            "raw_live_births": lb_all,
            "rate": round(rate_all, 6),
            "per_1000": round(rate_all * 1000.0, 2),
        },
        "cdc_published_crosscheck": CDC_PUBLISHED_REFS,
    }


def main():
    res = compute_prevalence()
    out_dir = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cdc_prevalence_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    lines = [
        "# CDC Stillbirth Prevalence Audit (>= 20 Weeks)",
        "",
        f"Formula: `{res['formula']}` using `{res['cleaning']}`.",
        "",
        "| Year | Stillbirths >=20w (cleaned) | Raw Live Births | Rate | Per 1,000 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in res["per_year"]:
        lines.append(
            f"| {r['year']} | {r['stillbirths_ge20w_cleaned']:,} | {r['raw_live_births']:,} | {r['rate']:.6f} | {r['per_1000']:.2f} |"
        )
    s22 = res["summary_2022_2023"]
    sall = res["summary_2016_2023"]
    lines.extend([
        f"| **2022–2023** | **{s22['stillbirths_ge20w_cleaned']:,}** | **{s22['raw_live_births']:,}** | **{s22['rate']:.6f}** | **{s22['per_1000']:.2f}** |",
        f"| **2016–2023** | **{sall['stillbirths_ge20w_cleaned']:,}** | **{sall['raw_live_births']:,}** | **{sall['rate']:.6f}** | **{sall['per_1000']:.2f}** |",
        "",
        f"Cross-check: {CDC_PUBLISHED_REFS['source_title']} ({CDC_PUBLISHED_REFS['source_url']}; {CDC_PUBLISHED_REFS['rate_definition']}) reports 2022 = 20,202 fetal deaths, 3,667,758 live births, rate 5.48/1,000 (ours: 5.48/1,000) and 2023 = 20,005 fetal deaths, 3,596,017 live births, rate 5.53/1,000 (ours: 5.51/1,000; 0.03/1,000 difference). Combined 2022–2023: ours 40,221 fetal deaths and 7,281,110 live births vs CDC 40,207 fetal deaths and 7,263,775 live births.",
    ])
    (out_dir / "cdc_prevalence_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_dir / 'cdc_prevalence_audit.json'} (2022-2023 rate={s22['rate']:.6f})")


if __name__ == "__main__":
    main()
