"""
m2m_vus_dmu_v1.py  --  PRE-REGISTRATION HEADER ONLY (written Day 84, before any VUS score is computed)

COMMIT THIS FILE (git diff --cached --stat must show it non-empty) BEFORE the analysis code is added.
PLAN-IMPACT (Rule 7): plan deliverable "apply the metric to the full ClinVar dataset" is narrowed to BRCA1 and TP53 only,
because D(mu) exists only for these genes (m2m_dmu_coverage_facts_v1.json). Approved by Edward, Day 84.
This analysis is headed to the manuscript, so it is pre-registered (R6).

QUESTION
  Where do ClinVar VUS in BRCA1 and TP53 fall on D(mu) relative to the concordant pathogenic and benign reference
  variants of the same gene, inside the covered window? Descriptive. This is not a classification of any VUS, and no
  individual VUS is called pathogenic or benign. Genes are never pooled. No reclassification-history analysis here (later file).

D(mu) DEFINITION (unchanged from the fourth-row analysis)
  DMU_LOGO: logistic regression on [s(q3), s(q4)], s(q) = ln(1 + 49q), fitted to the concordant benchmark labels of the OTHER gene's
  covered variants (BRCA1 scored with a TP53 fit, TP53 with a BRCA1 fit). Coverage: BRCA1 residues 4-97 and 1649-1855;
  TP53 residues 94-289. q3 and q4 are read from data/variant_layer_features_v2.csv (columns q_3, q_4, joined by variant_id).
  dmu_reweighted_scores_pooled_v1.csv is NOT used: it has no variant identifier, and its q2-weighted score is a different
  quantity. The scoring function is imported from m2m_dmu_fourth_row_v1.py, not rewritten.

SETS
  VUS, TP53:   variant_layer_features_v2.csv, gene == TP53, is_canonical_source == True, function_class == 'VUS'
               (601 rows in the Day 84 file).
  VUS, BRCA1:  variant_layer_features_v2.csv has NO 'VUS' class for BRCA1 (classes: benign 1162, deleterious 938,
               intermediate 1793). BRCA1 VUS = rows of brca1_variant_key_sift_cadd_am_v1.tsv whose clinvar_tier equals
               'Uncertain significance'. The exact string is confirmed by value_counts in STEP 0 BEFORE it is used; if the
               key table and features_v2 share no join key (variant_id, or position plus substitution), STOP and report.
  Scope:       single-residue missense, inside the D(mu) coverage window, q_3 and q_4 non-null.
  Reference:   the concordant labelled covered variants of the fourth-row primary analysis (BRCA1 198 positive, 88 negative;
               TP53 195 positive, 16 negative), scored with the same DMU_LOGO.

STEP 0 (COUNTS ONLY, no score opened): per gene print VUS total, single-residue missense, inside the window, q_3 and q_4 non-null.
  The 601 TP53 VUS versus the 324 VUS rows in dmu_reweighted_scores_pooled_v1.csv is an unresolved gap; STEP 0 must account for it.
  REPRODUCTION CHECK: recompute DMU_LOGO on the reference sets and confirm AUC 0.7051 (BRCA1) and 0.7309 (TP53) within 1e-4
  (source: m2m_dmu_fourth_row_v1_results.json). Hard stop if not reproduced; VUS are scored only after this passes.

STATISTIC (per gene)
  A_path = P(D_VUS > D_pathogenic) + 0.5 P(tie)    A_ben = P(D_VUS > D_benign) + 0.5 P(tie)    (Mann-Whitney AUC form)
  95% percentile CI from a CLUSTER bootstrap: residue positions resampled with replacement within each of the three groups
  (VUS, pathogenic, benign) separately, carrying every variant at a sampled position (D(mu) is per residue, so variants at
  one position share a score). B = 2000, seed 84. Sensitivity: the same with variant rows as the unit.

RESULT RULE (fixed here, per gene, applied once)
  NEAR_PATHOGENIC : CI(A_path) contains 0.5 AND CI(A_ben) lower bound > 0.5
  NEAR_BENIGN     : CI(A_ben) contains 0.5 AND CI(A_path) upper bound < 0.5
  INTERMEDIATE    : CI(A_ben) lower bound > 0.5 AND CI(A_path) upper bound < 0.5
  UNPLACED        : both CIs contain 0.5
  OTHER           : any other pattern; reported as it falls, with both CIs
  No multiple-testing correction; two genes, descriptive. D(mu) discriminated only modestly on the labelled variants
  (AUC 0.7051 BRCA1, 0.7309 TP53; m2m_dmu_fourth_row_v1_results.json), so a placement is a statement about distance profile,
  not about pathogenicity. TP53 has 16 reference benign variants, so a TP53 UNPLACED result is reported as underpowered
  and is not read as evidence about the VUS.

NOT DONE HERE: any comparison with SIFT, CADD or AlphaMissense on VUS; reclassification history; any per-variant call.

OUTPUTS (when implemented): m2m_vus_dmu_v1_results.json (provenance, script SHA-256, counts, A_path, A_ben, CIs, verdict per gene),
  m2m_vus_dmu_v1_table.tsv.
"""
import sys

if __name__ == "__main__":
    sys.exit("PREREG HEADER ONLY: the analysis code is not written. Commit this header first.")