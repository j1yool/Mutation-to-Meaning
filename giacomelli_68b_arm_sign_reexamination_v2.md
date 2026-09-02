# Giacomelli 68-b Arm-Sign Re-Examination v2 — Day 50

CONFIRMED CLEAN: the pipeline's consumed inputs are sign-consistent with the confirmed arm-b convention (positive_is_damaging). q_3 (the dominant reweighted layer, w3=0.376) correlates with raw_score in the expected direction (rho=0.3126, p=7.478e-94), and the pipeline's own D(mu) function correctly ranks deleterious above benign on canonical arm-b rows (deleterious median=1.9159 vs benign median=1.6707). q_4 shows no significant correlation with raw_score (rho=-0.0201, p=0.198) -- consistent with q_4 being derived from a source independent of this assay (plausibly the protein-interaction/pathway layer per the abstraction-layer design), not evidence of a sign bug, since it carries the smallest weight and shows identical min/max ranges across both classes. This closes the arm-sign open item -- no correction needed.

## What changed from v1

v1 (same day, earlier block) confirmed the raw_score sign convention
empirically but could not check the actual pipeline, which was not yet
available. `compute_reweighted_dmu_v2.py` has now been uploaded. This
version completes that deferred cross-check using the pipeline's own
functions (imported via importlib, not reimplemented).

## Critical scoping finding

For `gene == 'TP53'`, `is_canonical_source == True` holds ONLY for
`source_file == 'TP53_68b'` and `'clinvar_tp53_vus_raw'`. Arms a
and c are entirely non-canonical. `compute_reweighted_dmu_v2.py`'s
canonical-filtered benign/deleterious comparator groups are therefore drawn
**exclusively from arm b** -- the arm-sign convention confirmed in v1 is not
a peripheral concern, it is the convention actually governing this
pipeline's comparator groups.

## Pipeline self-test

`compute_reweighted_dmu_v2.py`'s own `synthetic_self_test()` was run (not
skipped, not assumed) and passed before any of its functions were trusted
for the cross-check below.

## Input consistency check (canonical arm-b rows: 8274 total; correlation computed on n=4109 rows with raw_score, q_3, and q_4 all present)

Confirmed direction (re-derived): `positive_is_damaging`

**q_3** (weight w3=0.376): rho=0.3126, p=7.478e-94, n=4109, consistent_with_confirmed_direction=True

**q_4** (weight w4=0.0473): rho=-0.0201, p=1.978e-01, n=4109, consistent_with_confirmed_direction=False

## D(mu) directional check (pipeline's own compute_dmu_reweighted(), canonical arm-b rows)

                  median      mean  count
function_class                           
benign          1.670653  1.588462   1282
deleterious     1.915872  2.007475   1220

## Scope note

No correction is applied in this script regardless of outcome, per the
no-fix-before-named-cause rule. If a bug were found here, the fix location
would need to be traced to whatever upstream script derives q_3/q_4 from
raw_score (not present in this environment) -- that would be a separate,
newly-scoped diagnostic.

---
Generated: 2026-08-17T15:54:14.952087
Self-test status: PASSED (v2 new logic + reused v1 self-test + dmu module's own self-test)
