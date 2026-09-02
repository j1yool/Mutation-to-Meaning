# Missingness Mechanism Report — Day 50

Missingness is class-dependent AND shows within-class signal on observed covariates (q_1/q_2): variants missing q_3/q_4 differ systematically in q_1/q_2 from variants with q_3/q_4 observed, even within the same function_class. This is evidence AGAINST simple MAR-on-class-alone and raises concern that dropout tracks severity in a way that could bias the CONFIRMED verdict's direction, not just its magnitude. Flagged as priority for sensitivity analysis before the Day 48 verdict is treated as final.

## Method

Diagnostic battery applied to `variant_layer_features_v2.csv`, restricted to
rows with function_class in ['benign', 'deleterious'] (the pre-registered comparison):
1. Joint-missingness indicator M (q_3 and q_4 missing together); XOR cases
   would halt the script -- None detected (joint-missingness assumption holds).
2. Chi-square test of independence: M ~ function_class
3. Within-class Mann-Whitney U on q_1 and q_2 (missing-group vs. observed-group),
   as a proxy for whether dropout tracks severity among fully-observed covariates

This battery can detect class-dependence and within-class-observed-covariate
dependence. It CANNOT distinguish MAR-on-class from MNAR driven purely by the
unobserved q_3/q_4 value itself -- that distinction is not testable from this
data and no claim is made otherwise (confirmed in self-test).

## Full function_class breakdown (informational)

function_class
NaN             16564
benign           5377
intermediate     4380
deleterious      2394
VUS               601

16564 rows have no function_class assignment (excluded from tests
below). 'intermediate' and 'VUS' rows are also excluded -- this diagnostic
concerns the specific benign-vs-deleterious asymmetry named in the Day 49
open-items tracker, not the full dataset.

## Per-class missingness rates (benign vs. deleterious only)

function_class  n_missing  n_total  missingness_rate
        benign       3297     5377          0.613167
   deleterious        525     2394          0.219298

Note: rates measured here (see table above) are the exact figures for this
run; the "70% vs 16%" figure in the Day 50 forward note was an approximate
prior reference and is superseded by these measured values.

## Chi-square test (M ~ function_class)

chi2 = 1026.5990, dof = 1, p = 0.000000

## Within-class Mann-Whitney U (q_1, q_2: missing-group vs. observed-group)

- benign / q_1: feature is constant (nunique=1) -- uninformative, not tested
- benign / q_2 (nunique=4): U = 3624845.50, p = 0.000000, median(missing group) = 0.0300, median(observed group) = 0.0300 [low-cardinality feature (nunique=4) -- p-value reflects differing proportions across discrete levels, not a continuous severity gradient; see discrete-level crosstab for interpretation]
- deleterious / q_1: feature is constant (nunique=1) -- uninformative, not tested
- deleterious / q_2 (nunique=4): U = 312372.00, p = 0.000000, median(missing group) = 0.0300, median(observed group) = 0.0300 [low-cardinality feature (nunique=4) -- p-value reflects differing proportions across discrete levels, not a continuous severity gradient; see discrete-level crosstab for interpretation]

**Caveat on q_1/q_2 as severity proxies:** q_1 is a constant across all rows
(nunique=1) and carries no information -- its non-result is not evidence of
"no severity signal," it is simply an uninformative feature and should not be
weighted in the verdict above. q_2 has only 4 discrete levels (0.02, 0.03,
0.30, 0.95), not a continuous distribution -- the significant p-value
reflects a difference in which discrete level rows fall on between the
missing-group and observed-group, not a smooth severity gradient. See the
discrete-level breakdown below before treating this as confirmed
severity-linked dropout.

## Discrete-level breakdown (q_2)

**q_2 level distribution, benign class (column-normalized: fraction of each group at each level)**

      observed_group_frac  missing_group_frac
q_2                                          
0.02             0.192788            0.048602
0.03             0.805769            0.929760
0.30             0.000000            0.012650
0.95             0.001442            0.008988


**q_2 level distribution, deleterious class (column-normalized: fraction of each group at each level)**

      observed_group_frac  missing_group_frac
q_2                                          
0.02             0.007491            0.007576
0.03             0.850187            0.583333
0.30             0.010166            0.018939
0.95             0.132156            0.390152


## Relation to pre-registration

See `missingness_mechanism_prereg_v1.md` (Block 1) for the prediction made
before this diagnostic was run. [Cross-check against that document manually
before finalizing Block 3 onward -- this script does not read the prereg file.]

---
Generated: 2026-08-17T15:32:34.605757
Self-test status: PASSED (see console log / commit history for this run)
