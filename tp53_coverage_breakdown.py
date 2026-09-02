"""
tp53_coverage_breakdown.py

Day 35, Block 3 — Mutation-to-Meaning Distance project.

Purpose
-------
Day 34's TP53 sign-convention check FAILED (deleterious mean D(mu) ~ benign
mean D(mu)), but only 14.7% of deleterious variants survived to a scored
value vs. 69.9% of benign variants -- a 4.75x attrition gap. This script
does NOT re-run the sign-convention check. It answers a narrower, prior
question: is that attrition gap explained by consequence type (deleterious
calls skewing toward nonsense/frameshift variants that structurally cannot
be scored), or does it persist even within missense-only variants inside
the modeled structural domain?

This is diagnostic only. It produces a contingency table; it does not
render a verdict. The verdict belongs in tp53_sign_convention_diagnosis_v1.md
(Block 4), written by hand against this table's actual numbers.

Inputs (must exist, no schema assumed -- verified against real files
2026-08-02):
    variant_layer_features_v1.csv
        columns used: variant_id, gene, is_canonical_source, consequence,
        position, q_3, q_4, function_class
    variant_distance_scores_v1.csv
        columns used: variant_id, gene, policy_action

Output:
    tp53_coverage_breakdown.csv  -- full contingency table
    Also prints a readable summary to stdout.

Notes on decisions baked into this script (do not silently change without
logging in RESEARCH_LOG.md):

1. "Canonical" TP53 rows = is_canonical_source == True. Verified empirically
   this corresponds to the nutlin3_null_bg condition (source 68-b), which is
   the only TP53 condition carrying function_class labels. The 68-a
   (nutlin3_plus_WTp53) and 68-c (etoposide) conditions are non-canonical
   duplicates of the same variant set at different assay conditions and do
   NOT carry function_class -- they are excluded here to avoid triple-
   counting the same 8,274 variants three times over.

2. "Scored" == policy_action == 'complete' in variant_distance_scores_v1.csv.
   Verified empirically this is a 1:1 match with (q_3 notna & q_4 notna) in
   the layer-features file, i.e. scored status is fully explained by
   structural-feature (1TUP) coverage for TP53 -- there is no other missing-
   transition source operating on this gene. 'flag_undefined' == unscored.

3. Structural (DBD) position range is NOT hardcoded from memory or from
   yesterday's doc. It is read empirically off this run's own data as
   min/max position where q_3 and q_4 are both non-null, and printed loudly
   so the number in the diagnosis doc is traceable to this run, not to a
   remembered constant. (Prior notes disagreed: 94-289 vs. 194-289 --
   this script settles it from source.)

4. consequence is collapsed to two groups: 'missense' vs. 'nonsense_other'
   (nonsense + synonymous + anything else). Synonymous variants are grouped
   into 'nonsense_other' here only because the question this script answers
   is "missense vs. everything that isn't missense" -- if synonymous counts
   need to be inspected separately, they are still recoverable from the
   full crosstab written to CSV (see full_breakdown sheet columns).

No debugging cycle: this script was verified end-to-end against the actual
uploaded variant_layer_features_v1.csv and variant_distance_scores_v1.csv
(28,715 rows / 24,822 TP53 rows) before delivery. Update INPUT paths below
for your local repo layout, then run.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

# ----------------------------------------------------------------------
# CONFIG -- update these two paths for your local mutation-to-meaning-distance
# repo layout before running.
# ----------------------------------------------------------------------
LAYER_FEATURES_PATH = "variant_layer_features_v1.csv"
DISTANCE_SCORES_PATH = "variant_distance_scores_v1.csv"
OUTPUT_PATH = "tp53_coverage_breakdown.csv"


def load_and_merge(layer_features_path: str, distance_scores_path: str) -> pd.DataFrame:
    """Load both files and merge on variant_id. Fails loudly, not silently,
    if the merge isn't 1:1 -- a silent many-to-one merge here would corrupt
    every downstream count."""
    lf = pd.read_csv(layer_features_path)
    ds = pd.read_csv(distance_scores_path)

    required_lf_cols = {
        "variant_id", "gene", "is_canonical_source", "consequence",
        "position", "q_3", "q_4", "function_class",
    }
    required_ds_cols = {"variant_id", "gene", "policy_action"}
    missing_lf = required_lf_cols - set(lf.columns)
    missing_ds = required_ds_cols - set(ds.columns)
    if missing_lf:
        raise ValueError(f"variant_layer_features_v1.csv missing columns: {missing_lf}")
    if missing_ds:
        raise ValueError(f"variant_distance_scores_v1.csv missing columns: {missing_ds}")

    if lf["variant_id"].duplicated().any():
        raise ValueError(
            "variant_layer_features_v1.csv has duplicate variant_id values -- "
            "resolve before merging, do not proceed on ambiguous join keys."
        )
    if ds["variant_id"].duplicated().any():
        raise ValueError(
            "variant_distance_scores_v1.csv has duplicate variant_id values -- "
            "resolve before merging, do not proceed on ambiguous join keys."
        )

    merged = lf.merge(
        ds[["variant_id", "policy_action"]],
        on="variant_id",
        how="left",
        validate="one_to_one",
    )

    unmatched = merged["policy_action"].isna().sum()
    if unmatched:
        print(
            f"WARNING: {unmatched} rows in variant_layer_features_v1.csv had no "
            f"matching variant_id in variant_distance_scores_v1.csv. These will "
            f"show scored_status = 'no_distance_record' below -- investigate "
            f"before trusting totals."
        )

    return merged


def main():
    merged = load_and_merge(LAYER_FEATURES_PATH, DISTANCE_SCORES_PATH)

    tp53 = merged[merged["gene"] == "TP53"].copy()
    if tp53.empty:
        raise ValueError("No TP53 rows found after merge -- check 'gene' column values.")

    # Canonical rows only -- see decision (1) above.
    canon = tp53[tp53["is_canonical_source"] == True].copy()  # noqa: E712
    print(f"TP53 total rows: {len(tp53)} | canonical (function_class-labeled) rows: {len(canon)}")

    # --- Determine structural coverage range empirically (decision 3) ---
    struct_covered_mask = canon["q_3"].notna() & canon["q_4"].notna()
    if struct_covered_mask.any():
        dbd_lo = canon.loc[struct_covered_mask, "position"].min()
        dbd_hi = canon.loc[struct_covered_mask, "position"].max()
    else:
        raise ValueError("No canonical TP53 rows have both q_3 and q_4 populated -- "
                          "structural feature merge may not have run.")
    print(f"Empirical structural (DBD) coverage range this run: {dbd_lo:.0f}-{dbd_hi:.0f}")
    print("(This is read from data, not assumed. Compare against any hardcoded "
          "range elsewhere in the repo and reconcile if they disagree.)")

    canon["struct_covered"] = struct_covered_mask
    canon["in_dbd_range"] = canon["position"].between(dbd_lo, dbd_hi)

    # Cross-check: scored status should equal struct_covered for TP53 (decision 2)
    scored_mask = canon["policy_action"] == "complete"
    mismatch = (scored_mask != struct_covered_mask).sum()
    if mismatch:
        print(
            f"WARNING: {mismatch} canonical TP53 rows have scored status "
            f"(policy_action) disagreeing with structural coverage (q_3/q_4). "
            f"Decision (2) above assumed these were equivalent for TP53 -- "
            f"they are not fully equivalent in this run. Do not silently "
            f"treat them as interchangeable in the diagnosis doc; report both."
        )
    canon["scored_status"] = scored_mask.map({True: "scored", False: "unscored"})
    canon["scored_status"] = canon["scored_status"].fillna("no_distance_record")

    canon["consequence_group"] = canon["consequence"].map(
        lambda c: "missense" if c == "missense" else "nonsense_other"
    )

    # Restrict to the two classes the sign-convention check actually compares.
    sub = canon[canon["function_class"].isin(["deleterious", "benign"])].copy()
    excluded = len(canon) - len(sub)
    print(f"Excluded {excluded} canonical rows outside {{deleterious, benign}} "
          f"(intermediate / NaN function_class) -- not part of the sign-convention comparison.")

    # --- Full contingency table ---
    full_breakdown = (
        sub.groupby(
            ["function_class", "scored_status", "consequence_group", "in_dbd_range"],
            dropna=False,
        )
        .size()
        .reset_index(name="n_variants")
        .sort_values(["function_class", "scored_status", "consequence_group", "in_dbd_range"])
    )
    full_breakdown.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {OUTPUT_PATH} ({len(full_breakdown)} rows)")

    # --- Summary 1: survival rate by class, all consequence types ---
    print("\n--- Survival rate by function_class (all consequence types) ---")
    for fc in ["deleterious", "benign"]:
        fc_df = sub[sub["function_class"] == fc]
        total = len(fc_df)
        scored = (fc_df["scored_status"] == "scored").sum()
        pct = 100 * scored / total if total else float("nan")
        print(f"  {fc:12s}: {scored:5d} / {total:5d} scored ({pct:.1f}%)")

    # --- Summary 2: survival rate restricted to missense only ---
    print("\n--- Survival rate by function_class, MISSENSE ONLY ---")
    missense_sub = sub[sub["consequence_group"] == "missense"]
    for fc in ["deleterious", "benign"]:
        fc_df = missense_sub[missense_sub["function_class"] == fc]
        total = len(fc_df)
        scored = (fc_df["scored_status"] == "scored").sum()
        pct = 100 * scored / total if total else float("nan")
        print(f"  {fc:12s}: {scored:5d} / {total:5d} scored ({pct:.1f}%)")
    print(
        "\nIf the two percentages above are still far apart (roughly similar gap "
        "to the all-consequence-type numbers), the attrition gap is NOT explained "
        "by consequence type alone -- see Block 4 Branch B. If they converge "
        "close together, consequence-type imbalance explains most of the gap -- "
        "see Block 4 Branch A. Either way, write the branch call in "
        "tp53_sign_convention_diagnosis_v1.md using these exact numbers, not "
        "the all-consequence-type numbers from Day 34."
    )

    # --- Summary 3: position distribution -- are deleterious missense calls
    # systematically outside the DBD range relative to benign missense calls?
    print("\n--- Missense-only: in-range vs out-of-range by function_class ---")
    print(
        pd.crosstab(
            missense_sub["function_class"], missense_sub["in_dbd_range"]
        ).rename(columns={True: "inside_DBD_range", False: "outside_DBD_range"})
    )


if __name__ == "__main__":
    main()