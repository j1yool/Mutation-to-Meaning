# T2 Proxy (AlphaMissense) — Held-Out Giacomelli Arm-B Validation

## Verdict
CONFIRMED against the locked threshold (centroid separation >= 0.419, p <= 1e-06).

## Result
- Deleterious mean t2_proxy: 0.8867 (n=1219)
- Benign mean t2_proxy: 0.3855 (n=3853)
- Centroid separation: 0.5012 (locked threshold: 0.419)
- Mann-Whitney U p-value (deleterious > benign): 0.000e+00 (locked threshold: 1e-06)

## Scope
This validation uses canonical Giacomelli arm-b (TP53_68b, nutlin3_null_bg)
rows only, restricted to binary benign/deleterious function_class labels.
Intermediate-class rows are excluded from this comparison by design, not
as missing data. This does not establish the t2 proxy's performance on
VUS rows, on other MaveDB conditions (arm-a, arm-c), or on BRCA1.

## Threshold provenance
The threshold compared against here was locked in t2_proxy_decision_v1.md
before this validation was run. It was not adjusted after seeing this
result.
