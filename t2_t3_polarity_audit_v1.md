# T2/T3 Polarity Audit — TP53 (Day 42, Block 4)
Re-confirmation on the current (post canonical-fix) pipeline state, not the original Day 40 state. Numbers may have shifted from the Day 40 finding.
## Synthetic Test (ran first, gated real-data execution)
- **T2 (q_2)**: mean_deleterious=0.8500, mean_benign=0.1000, direction_correct=True — PASSED
- **T3 (q_3)**: mean_deleterious=0.7000, mean_benign=0.1833, direction_correct=True — PASSED

## Real Data — TP53, canonical source, deleterious vs. benign
### T2 (q_2)
- n_deleterious = 1127, n_benign = 4043
- mean_deleterious = 0.0432
- mean_benign = 0.1016
- mean_gap (deleterious − benign) = -0.0584
- Mann-Whitney U p-value = 0.0003532
- Welch's t-test p-value = 1.165e-34
- **VERDICT: WRONG DIRECTION**
### T3 (q_3)
- n_deleterious = 166, n_benign = 2827
- mean_deleterious = 0.4094
- mean_benign = 0.5444
- mean_gap (deleterious − benign) = -0.1350
- Mann-Whitney U p-value = 4.054e-09
- Welch's t-test p-value = 6.185e-09
- **VERDICT: WRONG DIRECTION**

## Traced Examples
### q_2 — outlier examples
Spearman rho(raw_score, q_2) = 0.21343924066419687, p = 2.4493204343972484e-54 (n with raw_score present = 5170 of 5170 labeled rows)

**Deleterious variants with lowest q_2:**

| variant_id | consequence | position | raw_score | q_2 | function_class |
|---|---|---|---|---|---|
| urn:mavedb:00000068-b-1#5323 | synonymous | 141.0 | -1.8068381310588144 | 0.0200 | deleterious |
| urn:mavedb:00000068-b-1#5409 | synonymous | 135.0 | -1.3989691022809931 | 0.0200 | deleterious |
| urn:mavedb:00000068-b-1#5589 | synonymous | 124.0 | -1.4949740304733985 | 0.0200 | deleterious |

**Benign variants with highest q_2:**

| variant_id | consequence | position | raw_score | q_2 | function_class |
|---|---|---|---|---|---|
| urn:mavedb:00000068-b-1#5919 | nonsense | 101.0 | 1.360193420189887 | 0.9500 | benign |
| urn:mavedb:00000068-b-1#3878 | nonsense | 207.0 | 1.5448555775857404 | 0.9500 | benign |
| urn:mavedb:00000068-b-1#6777 | nonsense | 67.0 | 1.443524188366535 | 0.9500 | benign |
### q_3 — outlier examples
Spearman rho(raw_score, q_3) = 0.30454428783765514, p = 2.8948018709359186e-65 (n with raw_score present = 2993 of 2993 labeled rows)

**Deleterious variants with lowest q_3:**

| variant_id | consequence | position | raw_score | q_3 | function_class |
|---|---|---|---|---|---|
| urn:mavedb:00000068-b-1#6116 | missense | 94.0 | -1.6213764766448109 | 0.0051 | deleterious |
| urn:mavedb:00000068-b-1#6109 | missense | 95.0 | -1.151099948999176 | 0.0102 | deleterious |
| urn:mavedb:00000068-b-1#1937 | missense | 288.0 | -1.1595207724338623 | 0.0204 | deleterious |

**Benign variants with highest q_3:**

| variant_id | consequence | position | raw_score | q_3 | function_class |
|---|---|---|---|---|---|
| urn:mavedb:00000068-b-1#2409 | missense | 273.0 | 0.7323770497836449 | 0.9974 | benign |
| urn:mavedb:00000068-b-1#5586 | missense | 124.0 | 0.4535879539675545 | 0.9974 | benign |
| urn:mavedb:00000068-b-1#2420 | missense | 273.0 | 0.7956351435244496 | 0.9974 | benign |

## Named Verdict
**Both T2 (q_2) and T3 (q_3) show wrong-direction signal** on the current pipeline state, replicating the Day 40 finding post canonical-fix. This confirms the sign-convention problem is not resolved by the canonical-source fix alone.

**Locating the inversion for q_2:** raw_score is populated for 5170 of 5170 labeled canonical rows used in the q_2 test. raw_score and q_2 are POSITIVELY correlated (Spearman rho=0.2134), meaning the q_i mapping is monotonic with raw_score in the expected direction -- the mapping function itself does not appear to be the site of inversion. The traced examples above show deleterious variants clustering at NEGATIVE raw_score and benign variants clustering at POSITIVE raw_score. This points to the inversion sitting in raw_score itself: the underlying MaveDB score convention for this arm appears to run functional/WT-like -> high score, damaging -> low score, which is the opposite of what q_i needs to represent. This is the same direction of problem Block 3's Giacomelli arm-letter/score-direction audit is checking -- read that verdict alongside this one before concluding where the fix belongs.

**Locating the inversion for q_3:** raw_score is populated for 2993 of 2993 labeled canonical rows used in the q_3 test. raw_score and q_3 are POSITIVELY correlated (Spearman rho=0.3045), meaning the q_i mapping is monotonic with raw_score in the expected direction -- the mapping function itself does not appear to be the site of inversion. The traced examples above show deleterious variants clustering at NEGATIVE raw_score and benign variants clustering at POSITIVE raw_score. This points to the inversion sitting in raw_score itself: the underlying MaveDB score convention for this arm appears to run functional/WT-like -> high score, damaging -> low score, which is the opposite of what q_i needs to represent. This is the same direction of problem Block 3's Giacomelli arm-letter/score-direction audit is checking -- read that verdict alongside this one before concluding where the fix belongs.
