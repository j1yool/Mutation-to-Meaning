VERDICT: WORKAROUND_DIVERGES_DO_NOT_TRUST

# Tetramer Workaround Validity Check

_Generated 2026-08-13T12:08:57 by tetramer_workaround_validity_check_v1.py (comparison mode: summary_level)_

## Verdict
**WORKAROUND_DIVERGES_DO_NOT_TRUST**

## What this does and doesn't certify
This does NOT diagnose recompute_dmu_tetramer_subset.py's file-resolution bug -- that stays open per standing rule (no fix before named cause, and the cause here is not yet named at file/line level). This certifies only whether manual_tetramer_recheck.py's reimplemented s_i()/aggregate_distance() logic produces numerically identical output to whatever the real pipeline computes, on the rows where a comparison is possible. A match means the manual workaround is safe to keep relying on for now. It does not mean the underlying bug is fixed or understood.

## Comparison result
```
{'mode': 'summary_level', 'comparisons': {'n_deleterious': {'auto': '181', 'manual': '97', 'match': False}, 'n_benign': {'auto': '253', 'manual': '628', 'match': False}, 'mean_deleterious': {'auto': '8.7061', 'manual': '9.5961', 'match': False}, 'mean_benign': {'auto': '8.9331', 'manual': '8.3514', 'match': False}}, 'all_match': False, 'auto_fields_parsed': {'n_deleterious': '181', 'n_benign': '253', 'mean_deleterious': '8.7061', 'mean_benign': '8.9331', 'mannwhitney_p': '0.226', 'welch_p': '0.06515'}, 'manual_fields_parsed': {'n_deleterious': '97', 'n_benign': '628', 'mean_deleterious': '9.5961', 'mean_benign': '8.3514', 'mannwhitney_p': '4.381e-19', 'welch_p': '2.621e-15'}}
```

**Downstream use of manual_tetramer_recheck.py's numbers should PAUSE.** A divergence between the two implementations means at least one of them is wrong, and which one cannot be assumed from this check alone -- both need review before either is trusted further.