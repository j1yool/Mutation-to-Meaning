# VUS Coverage Skew Check — v1

Tests whether the 324 complete-scoring VUS differ systematically from the 277 flag_undefined VUS (outside 1TUP's 94-289 residue coverage) on position and consequence category. If they differ, Block 1's significance result may reflect coverage bias rather than a genuine distance-to-meaning pattern.

Merged rows: 601 (complete=324, flag_undefined=277)

## Position distribution

| group | n | mean position | median position |
|---|---|---|---|
| complete | 324 | 184.9 | 182.0 |
| flag_undefined | 277 | 214.1 | 297.0 |

Kolmogorov-Smirnov (primary — sensitive to any distributional difference, including the bimodal split expected here): D=0.5596, p=1.265e-43.

Mann-Whitney (secondary — location/rank test; has low power against a symmetric two-tailed exclusion, so a non-significant MWU here does NOT rule out a real position skew): U=39528.0, p=0.01176, rank-biserial r=0.1191.

Sanity check: 0 of 277 flag_undefined VUS fall INSIDE the 94-289 coverage window despite being flagged undefined. This is 0, consistent with flag_undefined being driven purely by the structural coverage boundary.

## Consequence category distribution

| consequence   |   complete |   flag_undefined |
|:--------------|-----------:|-----------------:|
| missense      |        318 |              273 |
| nonsense      |          0 |                1 |
| synonymous    |          6 |                3 |


Chi-square test: chi2=1.762, dof=2, p=0.4144. Minimum expected cell count = 0.46 (below 5 — chi-square approximation may be unreliable for the sparsest categories; treat p-value as approximate).

## Interpretation (numbers only — final verdict is Block 4)

This does not by itself confirm or rule out coverage-driven bias in the Block 1 distance-score result — position differing is expected by construction (that's what defines flag_undefined); the real question for Block 4 is whether any feature OTHER than position/coverage itself correlates with coverage status, which would indicate a confound rather than a tautology.
