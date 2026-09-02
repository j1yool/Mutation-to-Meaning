# Tetramer Subset Sign-Convention Check

**Domain:** TP53 tetramerization domain (319-360), 1OLG-derived q_3/q_4
**n deleterious:** 181
**n benign:** 253
**Mean D(mu), deleterious:** 8.7061
**Mean D(mu), benign:** 8.9331
**Mann-Whitney U p-value:** 0.226
**Welch's t-test p-value:** 0.06515

**VERDICT: FAIL REPLICATED.** Deleterious mean (8.7061) is NOT greater than benign mean (8.9331). Mann-Whitney U p=0.226, Welch's t-test p=0.06515. Coverage extension did not resolve the sign-convention problem for this subset -- the bottleneck is upstream (T2/T3 polarity or the Giacomelli arm-letter mapping), not structural coverage.

**Test-type note:** the exact test used for the full-TP53-set p=0.511 figure
in sign_convention_audit_v1.md is not confirmed against this script -- both
tests are reported above; use whichever matches for direct comparability.
