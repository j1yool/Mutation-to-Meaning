"""
m2m_reclass_dmu_v1.py -- PRE-REGISTRATION HEADER (Day 91). Analysis code is NOT written yet.
Committed before any archived ClinVar variant_summary file is opened for classification values (R6).

PLAN QUESTION (Days 91-120): do VUS that are later reclassified show different D(mu) profiles than VUS that stay VUS?

SCOPE: BRCA1 and TP53 only (Rule 7 narrowing approved Day 84, m2m_vus_dmu_v1.py header). Genes never pooled.
D(mu) = DMU_LOGO exactly as in m2m_vus_dmu_v1.py: logistic regression on [s(q3), s(q4)], s(q)=ln(1+49q), fitted to the
concordant benchmark labels of the OTHER gene (BRCA1 scored with a TP53 fit, TP53 with a BRCA1 fit); q3, q4 per residue from
data/variant_layer_features_v3_q2corrected.csv via per_position_q. Coverage: BRCA1 4-97 and 1649-1855; TP53 94-289.
Orientation (from m2m_vus_dmu_v1.py): higher D = more pathogenic-like (label 1 = pathogenic reference).

DECISIONS: D-R1 to D-R5 approved by Edward, Day 91.

ORDER OF EVENTS:
  1. data/clinvar_archive/listing_v1.tsv written by m2m_clinvar_archive_select_v1.py --list (names and dates only):
     141 monthly variant_summary files, 2015-02 to 2026-10.
  2. This header committed with CUTOFF_C and CUTOFF_PAPERS filled in at the end of this file.
  3. m2m_clinvar_archive_select_v1.py --fetch --cutoff <CUTOFF_C read from this committed file> downloads two files and
     reads ONLY their header row. No classification value is read on Day 91.
  4. Day 92, before any analysis code: a probe reads only AlleleID, Type, Name, GeneSymbol, Assembly and HGVS(p.) for
     BRCA1/TP53 rows, to write the protein-position parser. ClinicalSignificance and ReviewStatus stay unread.

DISCLOSURE (deviations before this commit, all before any classification value was read):
  f5c37c8 committed this file EMPTY (0 insertions). 377689c committed the fetch tool with unfilled placeholders in its
  message. A first --fetch run used --cutoff 2026-10-24 in error and downloaded variant_summary_2015-02.txt.gz
  (sha256 76c2bc1490ec35e683b146c5de1d54edc9a7284541aca1613f606e35802d9945) and variant_summary_2026-09.txt.gz
  (sha256 186ad2838a138f0bc7a79b1b7b6dde5533b105175d293e1131652889529804c9); only header rows were read. The 2026-09 file
  is not part of the D-R1 pair and is not opened. The 2015-02 file is kept because D-R1 selects it as T0.

D-R1 RELEASE-SELECTION RULE (circularity window).
  The labels that fit DMU_LOGO come from two functional datasets recorded in the layer table:
    BRCA1_97 = urn:mavedb:00000097-0-2, condition SGE_function_and_RNA, 3,893 rows
      (brca1_provenance_findings_v1.md); identified as Findlay et al., Nature 2018;562:217-222, online 2018-09-12.
    TP53_68b = urn:mavedb:00000068-b-1, arm b, nutlin3_null_bg (arm_structure_verdict_day64.md); Giacomelli et al.,
      Nat Genet 2018;50:1381-1387, online 2018-09-17.
  Publication dates are from the PubMed and PMC records and are to be confirmed against the PDFs.
  Those datasets cannot have driven a reclassification before they were published.
  C = the earlier of the two online-publication dates = 2018-09-12 (CUTOFF_C below).
  T1 = latest monthly variant_summary release whose release month is strictly earlier than the month containing C.
  T0 = earliest release in the archive listing whose header row has the required columns (AlleleID, ClinicalSignificance,
       GeneSymbol, Assembly, ReviewStatus, Name, Type) and that is at least 12 months before T1; first three candidates
       tried in date order. If none qualifies, or no release precedes C, the comparison is NOT run and that is reported.
  A post-C window is circular by construction and is not part of this pre-registration. If ever run: separate Rule 7
  approval, labelled circular, descriptive only.

D-R2 WHAT "RECLASSIFIED" MEANS.
  Aggregate-level change in the variant_summary ClinicalSignificance string for one AlleleID between T0 and T1. It does not
  identify the submitter or the evidence type. Other functional evidence that predates C is not excluded (limit).

D-R3 ARMS (gene symbol BRCA1 or TP53; key = AlleleID, because the 2015-02 header row has no VariationID).
  One row per AlleleID per release. If an AlleleID's rows disagree on ClinicalSignificance across assemblies within a
  release, that AlleleID is excluded and counted.
  Eligible: ClinicalSignificance at T0 is exactly "Uncertain significance"; single-residue missense, with the protein
  position parsed from the p. notation (the HGVS(p.) column where the release has it, otherwise Name) (excluded:
  synonymous, p.X=, nonsense, frameshift, deletion, duplication, insertion, start-loss, unparseable); position inside
  the D(mu) window; q3 and q4 non-null at that position.
  D(mu) for each eligible variant is computed from its residue with the same fitted model as m2m_vus_dmu_v1.py,
  whatever its current ClinVar class. The current key tables are NOT used to place archive variants.
  RECLASS_PATH: T1 Pathogenic, Likely pathogenic, or Pathogenic/Likely pathogenic.
  RECLASS_BEN:  T1 Benign, Likely benign, or Benign/Likely benign.
  STABLE:       T1 exactly "Uncertain significance".
  Excluded, counts reported by reason: absent at T1; any other T1 string (for example conflicting); cross-assembly
  disagreement; unparseable Name; outside window; q null.

D-R4 STATISTIC AND INFERENCE (per gene).
  Two contrasts per gene. A = P(D_arm > D_STABLE) + 0.5 P(tie), Mann-Whitney form, 0.5 = no difference.
  Hypothesis: RECLASS_PATH has A above 0.5; RECLASS_BEN has A below 0.5.
  Cluster bootstrap, residue positions resampled with replacement within each arm separately, every variant at a sampled
  position carried; B = 2000, seed 91. Four contrasts, so the verdict uses the Bonferroni-adjusted 98.75 percent interval.
  PASS: adjusted interval excludes 0.5 in the hypothesised direction. REVERSED: excludes 0.5 in the opposite direction.
  FAIL: otherwise. Variant-row bootstrap reported as sensitivity only.

D-R5 MINIMUM-N RULE.
  A contrast gets a verdict only if the reclassified arm has at least 20 variants at at least 10 distinct positions AND
  STABLE has at least 20 variants for that gene. Otherwise DESCRIPTIVE ONLY: counts and per-arm median D(mu), no verdict.

KNOWN LIMITS: aggregate-level definition; pre-C functional evidence not excluded; variants absent at T1 dropped
  (survivorship); two genes; D(mu) is per residue, so variants at one position share a value; release-month granularity
  for the cutoff; DMU_LOGO discriminated only modestly on labelled variants (AUC 0.7051 BRCA1, 0.7309 TP53,
  m2m_dmu_fourth_row_v1_results.json, as cited in m2m_vus_dmu_v1.py).

SELF-TEST: a planted-fixture self-test is required before any real archive file is parsed.
"""

CUTOFF_C = "2018-09-12"
CUTOFF_PAPERS = "Findlay 2018 Nature 562:217 (online 2018-09-12) | Giacomelli 2018 Nat Genet 50:1381 (online 2018-09-17)"

if __name__ == "__main__":
    raise SystemExit(
        "m2m_reclass_dmu_v1.py: pre-registration header only (Day 91). "
        "Analysis code is added in a later commit. This file opens no ClinVar archive file."
    )