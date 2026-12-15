# CDC Stillbirth Prevalence Audit (>= 20 Weeks)

Formula: `stillbirths_ge20w_cleaned / (stillbirths_ge20w_cleaned + raw_live_births)` using `fetal.clinical.data.load_clean() + COMBGEST >= 20`.

| Year | Stillbirths >=20w (cleaned) | Raw Live Births | Rate | Per 1,000 |
|---:|---:|---:|---:|---:|
| 2016 | 23,816 | 3,956,112 | 0.005984 | 5.98 |
| 2017 | 22,850 | 3,864,754 | 0.005878 | 5.88 |
| 2018 | 22,453 | 3,801,534 | 0.005872 | 5.87 |
| 2019 | 21,449 | 3,757,582 | 0.005676 | 5.68 |
| 2020 | 20,917 | 3,619,826 | 0.005745 | 5.75 |
| 2021 | 21,119 | 3,669,928 | 0.005722 | 5.72 |
| 2022 | 20,258 | 3,676,029 | 0.005481 | 5.48 |
| 2023 | 19,963 | 3,605,081 | 0.005507 | 5.51 |
| **2022–2023** | **40,221** | **7,281,110** | **0.005494** | **5.49** |
| **2016–2023** | **172,825** | **29,950,846** | **0.005737** | **5.74** |

Cross-check: CDC NCHS: Fetal Mortality: United States, 2022 & NCHS Data Brief No. 530 (Perinatal Mortality in the United States, 2022 and 2023) (https://www.cdc.gov/nchs/products/index.htm) reports 2022 = 5.48/1,000 (ours: 5.48/1,000) and 2023 = 5.53/1,000 (ours: 5.51/1,000).
