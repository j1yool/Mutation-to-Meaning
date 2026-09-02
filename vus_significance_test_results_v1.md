# VUS Significance Test Results — v1

Formal Mann-Whitney U tests on the raw per-variant `distance_score` array, replacing the summary-statistics-only comparison in `clinvar_vus_preliminary_findings_v1.md`.

## Group sizes and medians

| group | n | mean | median |
|---|---|---|---|
| VUS (complete) | 324 | 5.81004 | 5.54379 |
| benign | 1282 | 5.76069 | 5.64288 |
| deleterious | 1220 | 6.61656 | 6.00108 |

## Test results

| comparison | alternative | U | p | rank-biserial r |
|---|---|---|---|---|
| VUS vs benign | two-sided | 210591.5 | 0.6966 | -0.0140 |
| VUS vs benign | greater | 210591.5 | 0.3483 | -0.0140 |
| VUS vs deleterious | two-sided | 129772.0 | 1.768e-21 | 0.3434 |
| VUS vs deleterious | less | 129772.0 | 8.838e-22 | 0.3434 |

## Interpretation (numbers only — final verdict is Block 4)

VUS vs. benign: two-sided p = 0.6966, rank-biserial r = -0.0140. This does not reach significance at alpha=0.05, with a small effect size. VUS vs. deleterious: two-sided p = 1.768e-21, rank-biserial r = 0.3434. This is statistically significant at alpha=0.05, with a moderate-to-large effect size. These numbers alone do not settle CONFIRMED vs. NOT CONFIRMED — that requires folding in the Block 2 coverage-skew check before writing `clinvar_vus_final_findings_v1.md`.
