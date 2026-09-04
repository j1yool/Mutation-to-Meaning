# assign_function_class() — BRCA1 Scoping Audit v1

Status: AUDIT ONLY. No code written, no function implemented. Findings below are read directly from `brca1_t1t4_design_v1.md` and from the real MaveDB score file on disk; nothing is inferred beyond what's stated in those two sources.

---

## 1. What the design doc actually specifies

**Finding: `brca1_t1t4_design_v1.md` does not contain a function named `assign_function_class()`, and does not specify numeric classification thresholds anywhere in the document.**

I searched the full text of the design doc for `assign_function_class`, `classif`, and `threshold`. The only place classification is discussed at all is in the **Validation plan**, under item 1 (T4 / Primary benchmark):

> "Validate the assembled D(μ) pipeline's output against Findlay's function-score-derived **functional/intermediate/non-functional classification** and against the paper's own ClinVar concordance figures (**sensitivity 96.7% / specificity 98.2% at the paper's chosen cutoff, ROC AUC 0.983**) as the primary pass/fail bar"

This is a reference to *Findlay's own* published classification scheme and reported performance figures — used here as an external pass/fail bar for the assembled pipeline's output, not a specification of a BRCA1-side `assign_function_class()` function, its input score(s), or its cutoff values. The doc explicitly defers threshold decisions:

> "It does not specify weights, thresholds, or code structure — those are Phase (a) engineering decisions that come after this review, not before."

**Classes named (verbatim, three-way):** functional / intermediate / non-functional.
**Input score(s) named for classification:** none specified numerically. The doc's T4 section names Findlay's continuous function score as the primary T4 input generally, but does not tie a threshold or class-assignment rule to it. Findlay's RNA score is separately flagged as unresolved: whether it belongs in T1 or T4 is an open item, not decided.

**Conclusion for step 1:** `assign_function_class()` as a named, thresholded function is not something this design doc defines. It is a TP53-side artifact (`run_pipeline.py`, per the diagnosed-but-not-fixed arm-b direction bug) that has no BRCA1 counterpart yet. Any BRCA1 version would be new Phase (a) engineering, gated on a threshold decision this doc explicitly has not made.

---

## 2. Real data file on disk

Confirmed via `ls` on `/mnt/user-data/uploads/`, not assumed from naming convention:

- **`urn_mavedb_00000097-0-2_scores.csv`** — this is the Findlay 2018 BRCA1 SGE dataset (MaveDB `urn:mavedb:00000097`), matching the accession cited in the design doc and in project memory.
- Row count: **3,893** — matches the design doc's stated Findlay N ("n = 3,893 SNVs, RING+BRCT") exactly. This is a positive confirmation the file is the right one, not just the right name.

Three other files are on disk (`urn_mavedb_00000068-{a,b,c}-1_scores.csv`) — these are the Giacomelli TP53 arm-a/b/c files, not relevant to this BRCA1 audit but used below for a join-key compatibility check.

---

## 3. Real column names

**`urn_mavedb_00000097-0-2_scores.csv` columns (confirmed via header row):**

```
accession, hgvs_nt, score, score_rep1, score_rep2, score_rna, score_rna_rep1, score_rna_rep2
```

- **Functional score column:** `score` (3,893/3,893 non-null — no missingness).
- **RNA/splice-proxy score column:** `score_rna` (2,743/3,893 non-null — **1,150 rows, ~29.5%, are null**).
- **Variant identifier column:** `hgvs_nt` — e.g. `NM_007294.3:c.5565A>T`. This is **nucleotide-level** HGVS, no duplicates (0 duplicate `hgvs_nt` values across 3,893 rows).
- **Replicate columns:** `score_rep1`, `score_rep2` (functional score replicates, no missingness); `score_rna_rep1`, `score_rna_rep2` (RNA score replicates, same 1,150 nulls as `score_rna`).
- **No confidence/SE/CI column** of any kind is present in this file.
- **No `hgvs_pro` (protein-level) column** — this file does not carry protein-level variant identifiers at all.

**Blocker check against the TP53-side join key:** the three Giacomelli TP53 files on disk (`urn_mavedb_00000068-{a,b,c}-1_scores.csv`) key on **`hgvs_pro`** (e.g. `p.Asp391Glu`), not `hgvs_nt`. If the M2M pipeline's `variant_id` join key downstream of T1–T4 was built off `hgvs_pro` for TP53 (as the TP53 file structure implies), **the BRCA1 Findlay file cannot join on that key as-is** — it has no protein-level identifier column, only nucleotide-level. Producing a `hgvs_pro`-compatible key from `hgvs_nt` requires a coding-consequence translation step (transcript NM_007294.3 → protein change) that is not present anywhere in this file and is not scoped in the design doc. This is a real scoping gap, not a naming inconsistency — flagging per the `sys.exit()` instruction rather than papering over it.

---

## 4. Design doc thresholds vs. real score distribution

**The design doc specifies no numeric thresholds to compare against.** As established in §1, the only numbers in the doc's classification-adjacent text are Findlay's *reported performance metrics* (sensitivity 96.7%, specificity 98.2%, AUC 0.983) — these describe how well Findlay's own classifier performed, not the score cutoff value(s) that define it. The actual numeric cutoff(s) Findlay used to split `score` into functional/intermediate/non-functional are not quoted or cited anywhere in `brca1_t1t4_design_v1.md`.

**Real distribution of `score` (functional score, n=3,893, no missingness):**

| stat | value |
|---|---|
| min | -5.651 |
| 25% | -0.913 |
| 50% (median) | -0.218 |
| 75% | 0.051 |
| max | 1.307 |
| mean | -0.570 |
| std | 0.910 |

**Real distribution of `score_rna` (n=2,743, 1,150 null):**

| stat | value |
|---|---|
| min | -5.847 |
| 25% | -0.394 |
| 50% (median) | -0.088 |
| 75% | 0.113 |
| max | 1.507 |
| mean | -0.271 |
| std | 0.741 |

**Assessment:** since the design doc contains no threshold to evaluate, there is nothing here to characterize as "literature-derived" vs. "arbitrary" — that comparison cannot be made because one side of it doesn't exist yet. The distribution above is provided so that when a threshold decision note is written (per the doc's own Phase (a) gate), it can be checked against the real shape of the data rather than assumed. Note the distribution is left-skewed with a long negative tail (min -5.65 vs. max 1.31, mean well below median), consistent with a loss-of-function-dominated variant set — worth keeping in mind if a symmetric or literature cutoff is proposed later without checking it against this asymmetry.

---

## Verdict: BUILDABLE-WITH-MODIFICATION

Not NOT BUILDABLE — the correct file exists, is confirmed by row count, and has a usable functional score column with zero missingness. Not BUILDABLE-as-is — three concrete blockers stand between this state and a runnable `assign_function_class()`:

1. **No threshold spec exists.** The design doc defers this to Phase (a) by its own rule; a short decision note naming the cutoff(s) — ideally sourced from the Findlay paper text directly, not reverse-engineered from the sensitivity/specificity figures — is required before any classification code is written. This is the same diagnostic-before-correction gate already open on the TP53 side; it should not be resolved by informally eyeballing the quartiles above.
2. **Join-key mismatch (`hgvs_nt` vs. `hgvs_pro`).** If downstream `variant_id` joins in the M2M pipeline expect protein-level identifiers (as the TP53 file structure suggests), BRCA1 needs either a coding-consequence translation step or a redefinition of the join key to nucleotide-level for this project — not currently scoped anywhere in `brca1_t1t4_design_v1.md`.
3. **`score_rna` missingness (1,150/3,893, ~29.5%).** If Findlay's RNA score ends up used in class assignment (currently an open item per the doc — T1 vs. T4 placement undecided), the classification function needs an explicit missing-data policy. This doesn't block a `score`-only classifier but does block any version that folds in `score_rna`.

None of these are architecture-level problems — the data is real, present, and consistent with what the design doc describes at a structural level (right N, right paper, right general shape of columns). But per the no-fabrication and diagnostic-before-correction standards, none of the three above should be silently assumed away when Phase (a) implementation starts.

---

## Addendum: interaction with two TP53-side carried-forward open items

**1. VUS count mismatch (601 vs. 324) — does the BRCA1 function's input set depend on this?**

No — and I can't fully verify the mismatch itself while I'm at it: the only figure I have on record anywhere in the current working set (design doc + memory) is **601** ClinVar TP53 VUS rows pending AlphaMissense join. I have no document or citation for **324** — it isn't in `brca1_t1t4_design_v1.md`, and it isn't in any TP53-side file I have access to here. I'm not resolving that mismatch or picking a side of it, since doing so without a source would be exactly the kind of unfooted number the no-fabrication standard exists to prevent.

That said, the mismatch — whichever number is correct — doesn't gate this function either way, because **the input variant sets are disjoint by gene and by source.** The candidate BRCA1 `assign_function_class()` would run on `urn_mavedb_00000097-0-2_scores.csv` (Findlay SGE, 3,893 rows, keyed on `hgvs_nt`, NM_007294.3 = BRCA1). The 601-vs-324 VUS count is a **TP53** ClinVar-derived figure, tied to TP53's UniProt/transcript space, not BRCA1's. There's no shared row, join key, or file between them. So: **the BRCA1 function does not draw from either count, and does not need to wait for that mismatch to be resolved** — not because the mismatch doesn't matter, but because it belongs to a different gene's variant set entirely.

**2. 7 t2_proxy-missing synonymous VUS — are any of these in the BRCA1 functional-class input set?**

No. These 7 are the correct kind of check to ask about (silently importing a TP53 gap into a new gene's pipeline would be exactly the failure mode worth catching), but confirmed irrelevant here for a structural reason, not a coincidental one: the 7 synonymous VUS are TP53 ClinVar rows (implicitly `hgvs_pro`-keyed, per the TP53 file convention confirmed in §3 above), and the BRCA1 Findlay input set has no ClinVar VUS component and no `hgvs_pro` column at all — it's a MAVE/SGE score set keyed on `hgvs_nt` against a different transcript (NM_007294.3, BRCA1) than TP53's. Two identifier spaces that don't overlap can't share 7 specific rows. This is TP53-pipeline-specific and does not carry into the BRCA1 audit above.
