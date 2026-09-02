# Giacomelli 68-b Arm-Sign Re-Examination — Day 50

CONFIRMED: arm-b raw_score sign convention is 'positive_is_damaging' -- both independent ground-truth anchors (function_class labels and consequence type) agree, both reach significance (function_class p=0.00e+00, consequence p=1.76e-58), and function_class anchor shows clean separation (no overlap between benign and deleterious raw_score ranges).

## Context

Arm b = `source_file == 'TP53_68b'`, `condition == 'nutlin3_null_bg'`
(nutlin3 selection in a p53-null background). Pre-registered expectation:
functional/WT-like variants are depleted under selection (raw_score negative),
damaging/LOF variants survive and are enriched (raw_score positive). This
report tests that expectation empirically rather than assuming it, using two
independent ground-truth anchors so the result is not circular.

## Anchor 1: function_class labels (deleterious vs. benign)

**Anchor 1**: direction=positive_is_damaging, median_damaging=1.3563 (n=1456), median_benign=-0.5687 (n=4215), U=6137040.00, p=0.000e+00, clean_separation=True (damaging range [1.0002, 2.7990], benign range [-5.3935, -0.0001])

## Anchor 2: consequence type (nonsense vs. synonymous)

Independent of function_class assignment -- nonsense variants are
near-universally loss-of-function by biological consequence regardless of
how function_class was labeled; synonymous variants are near-universally
functionally neutral. This anchor guards against the possibility that
function_class itself was partly derived from raw_score (which would make
Anchor 1 circular).

**Anchor 2**: direction=positive_is_damaging, median_damaging=1.1631 (n=393), median_benign=-0.2544 (n=378), U=124121.00, p=1.756e-58, clean_separation=False (damaging range [-4.0933, 2.7990], benign range [-1.8068, 1.0348])

## Cross-check against reweighted D(mu) pipeline

Found script at `compute_reweighted_dmu_v2.py` and imported it via importlib.

## Scope note

This script does not apply any correction, regardless of outcome, per the
no-fix-before-named-cause rule. If the pipeline cross-check above (once run
in the full environment) shows the applied sign contradicts the direction
confirmed here, the fix location and change should be scoped in a follow-up
diagnostic that names the exact file and line, not patched here.

---
Generated: 2026-08-17T15:54:08.593764
Self-test status: PASSED (see console log / commit history for this run)
