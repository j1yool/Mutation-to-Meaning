# ClinVar TP53 VUS Merge Report -- v1

## Row-level funnel

- raw_rows: 988
- after_gene_filter: 988
- after_significance_filter: 988
- excluded_non_snv: 270
- snv_rows: 718
- snv_rows_input: 718
- hgvs_p_parsed: 601
- hgvs_p_unparseable: 117
- no_structural_coverage: 277
- merged: 601
46.1% of merged VUS rows have no structural coverage (outside 1TUP's 94-289 DBD range) -- these will flag_undefined under aggregate_distance() per reweighting_protocol_v1.md, not be silently scored.

## D(mu) by function_class (post-merge, variant_distance_scores_v2.csv)

| policy_action   |   row_count |   mean_dmu |   median_dmu |
|:----------------|------------:|-----------:|-------------:|
| complete        |         324 |    5.81004 |      5.54379 |
| flag_undefined  |         277 |  nan       |    nan       |