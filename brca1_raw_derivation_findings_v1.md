VERDICT: CONFIRMED_DERIVED_FROM_RAW_FILE

# BRCA1 Raw-to-Processed Derivation Check — Day 46, Block 1 addendum

_Generated 2026-08-13T11:51:37 by brca1_raw_derivation_check_v1.py_

## Verdict
**CONFIRMED_DERIVED_FROM_RAW_FILE**

## Result
```
{'check': 'raw_derivation', 'pass': True, 'n_raw': 3893, 'n_processed': 3893, 'n_merged': 3893, 'n_exact_value_matches': 3893, 'frac_exact_value_matches': 1.0, 'max_abs_diff': 0.0, 'mean_abs_diff': 0.0, 'full_row_coverage': True, 'full_value_match': True}
```

## Interpretation
All rows in the raw MaveDB scores file matched a corresponding variant_id in variant_layer_features_v1.csv, and every matched row's `score` value equals `raw_score` to full floating-point precision (max abs diff reported above). This level of match cannot occur by coincidence or from an independently-run process on different source data — it is direct evidence that the processed BRCA1 rows were mechanically derived from this exact raw file, not fabricated, not copied from a different assay, and not the product of a stale/mismatched run.