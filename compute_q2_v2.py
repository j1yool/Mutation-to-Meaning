"""
compute_q2_v2.py

Day 55 Block 2/3. Corrects the degeneracy diagnosed on Day 54: q_2 was a
3-category lookup keyed entirely on `consequence` (missense->0.03 for all
25,138 rows, synonymous->0.02, nonsense->0.95/0.30), which strips q_2 of
essentially all within-class variance for the missense bulk and makes it
structurally unmeasurable for the 601 ClinVar VUS rows (raw_score = NaN
for 100% of that source_file).

FRAMEWORK NOTE: this script is built against the summarized specification
of q2_quantile_framework_v1.md carried in the project record (stratify
within source_file, no consequence branching, explicit missing-value
rule, pre-stated real-data validation criterion) -- the framework
document's full text was not available to this run. The empirical-quantile
implementation and the missing-value rule below are therefore an explicit,
stated design choice, not a verbatim transcription of the framework doc.
Confirm this matches the written framework before treating the corrected
q_2 as final; if it diverges, that's a naming/versioning fix (v2 -> v2a),
not a silent overwrite.

WHAT THIS SCRIPT DOES:
  1. Computes q_2_v2 as the empirical quantile (percentile rank) of
     raw_score, computed independently WITHIN each source_file stratum.
     No branching on `consequence` anywhere.
  2. Missing-value rule: rows with NaN raw_score get q_2_v2 = NaN.
     Never imputed, never silently dropped from the output table.
  3. Runs synthetic_self_test() with non-degenerate known-ground-truth
     fixtures. sys.exit() before any real-data execution if it fails.
  4. Real-data validation gate (pre-stated, not negotiable): within
     TP53_68b (arm-b), deleterious q_2_v2 must be stochastically greater
     than benign q_2_v2 (Mann-Whitney, alternative='greater', p < 0.05).
     If this fails, per the framework, treat it as a bug in THIS script
     and stop -- it is not grounds to revise the criterion.
  5. If the gate passes: re-run reweighted D(mu) for the TP53-only
     canonical population (matching the Day 48 CONFIRMED-verdict
     comparator) using q_2_v2 in place of q_2, reusing the locked
     transform/weights from compute_reweighted_dmu_v2.py via
     importlib (never sys.path manipulation), and diff against D(mu)
     computed the same way but with the original q_2. Reported by
     variant-classification-change count via nearest-centroid
     assignment against the benign/deleterious training centroids,
     not aggregate p-value alone.

Everything here is additive/new -- q_2 (original) is never modified in
place. Output is a new versioned file.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import importlib.util
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# ── Paths ──────────────────────────────────────────────────────────────
INPUT_PATH = "data/variant_layer_features_v2.csv"
OUTPUT_PATH = "data/variant_layer_features_v3_q2corrected.csv"
DMU_SCRIPT_PATH = "code/compute_reweighted_dmu_v2.py"  # cross-script import target

# ── Confirmed real column names (confirmed against the actual uploaded
#    files on Day 55 before writing this -- not assumed) ────────────────
GENE_COL = "gene"
SOURCE_COL = "source_file"
RAW_COL = "raw_score"
Q2_COL = "q_2"
CLASS_COL = "function_class"
CANONICAL_COL = "is_canonical_source"
Q2_V2_COL = "q_2_v2"

REQUIRED_COLS = [GENE_COL, SOURCE_COL, RAW_COL, Q2_COL, CLASS_COL, CANONICAL_COL]


# ── Cross-script import of the locked D(mu) transform (never sys.path) ──
def load_dmu_module(path):
    if not os.path.exists(path):
        sys.exit(f"FATAL: cannot find {path} for cross-script import. Not proceeding.")
    spec = importlib.util.spec_from_file_location("dmu_v2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── Core transform: stratified empirical quantile, no consequence branch ─
def compute_q2_empirical(df, source_col=SOURCE_COL, raw_col=RAW_COL):
    """
    Empirical quantile of raw_score, computed independently within each
    source_file group. Ties get the average-rank convention (pandas
    default for rank(pct=True)). Rows with NaN raw_score get NaN q_2_v2
    -- explicit, not imputed, not dropped from the returned Series.
    """
    return df.groupby(source_col)[raw_col].rank(pct=True, method="average")


# ── Schema confirmation — no guessing column names ───────────────────────
def load_and_validate(path, required_cols):
    if not os.path.exists(path):
        sys.exit(f"FATAL: input file not found at {path}. Not proceeding.")
    df = pd.read_csv(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        sys.exit(
            f"FATAL: expected column(s) {missing} not found in {path}.\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"Not proceeding with a guessed schema."
        )
    return df


# ── Synthetic self-test ───────────────────────────────────────────────────
def synthetic_self_test():
    # Two strata, each with a spread including duplicates and boundary
    # (min/max) values, so per-stratum independence and tie-handling are
    # both actually exercised. One row with missing raw_score is included
    # to test the missing-value rule.
    synthetic_df = pd.DataFrame({
        SOURCE_COL: ["A", "A", "A", "A", "A", "B", "B", "B", "B"],
        RAW_COL:    [-2.0, -1.0, 0.0, 1.0, np.nan, 10.0, 10.0, 20.0, 30.0],
    })

    result = compute_q2_empirical(synthetic_df)

    # --- Check 1: per-stratum independence. Stratum A has 4 non-null
    #     values -> ranks 1..4 over n=4 -> pct = 0.25, 0.5, 0.75, 1.0.
    a_vals = result[synthetic_df[SOURCE_COL] == "A"].dropna().tolist()
    expected_a = [0.25, 0.5, 0.75, 1.0]
    assert np.allclose(sorted(a_vals), expected_a, atol=1e-9), (
        f"FATAL: stratum A quantiles wrong, expected {expected_a}, got {sorted(a_vals)}"
    )

    # --- Check 2: stratum B has a tied minimum (10.0, 10.0) -> both get
    #     the average rank (1+2)/2=1.5 over n=4 -> pct = 1.5/4 = 0.375.
    #     20.0 -> rank 3/4 = 0.75. 30.0 -> rank 4/4 = 1.0.
    b_df = synthetic_df[synthetic_df[SOURCE_COL] == "B"]
    b_result = result[synthetic_df[SOURCE_COL] == "B"]
    tied_vals = b_result[b_df[RAW_COL] == 10.0].tolist()
    assert np.allclose(tied_vals, [0.375, 0.375], atol=1e-9), (
        f"FATAL: tie-handling wrong in stratum B, expected [0.375, 0.375], got {tied_vals}"
    )
    max_b_val = b_result[b_df[RAW_COL] == 30.0].iloc[0]
    assert abs(max_b_val - 1.0) < 1e-9, (
        f"FATAL: stratum B max quantile wrong, expected 1.0, got {max_b_val}"
    )

    # --- Check 3: cross-stratum independence. A value that is the max of
    #     its stratum (A's 1.0 -> q=1.0) must NOT be conflated with B's
    #     tied minimum (10.0 -> q=0.375) even though both are "extreme"
    #     in different senses -- the point is each stratum's quantile
    #     scale is self-contained, not shared.
    a_max_q = result[(synthetic_df[SOURCE_COL] == "A") & (synthetic_df[RAW_COL] == 1.0)].iloc[0]
    b_min_q = result[(synthetic_df[SOURCE_COL] == "B") & (synthetic_df[RAW_COL] == 10.0)].iloc[0]
    assert a_max_q != b_min_q, (
        "FATAL: cross-stratum quantiles are not independent -- "
        f"A's max ({a_max_q}) collapsed onto B's tied min ({b_min_q})."
    )

    # --- Check 4: missing-value rule. The NaN raw_score row in stratum A
    #     must produce NaN q_2_v2 -- not dropped from the Series (index
    #     preserved), not imputed to any numeric placeholder.
    missing_row_result = result[synthetic_df[RAW_COL].isna()]
    assert len(missing_row_result) == 1, (
        "FATAL: missing raw_score row was dropped from output instead of "
        "preserved with an explicit NaN q_2_v2."
    )
    assert pd.isna(missing_row_result.iloc[0]), (
        f"FATAL: missing raw_score row should map to NaN q_2_v2, "
        f"got {missing_row_result.iloc[0]}"
    )

    # --- Check 5: regression guard. No value in this fixture should ever
    #     equal the degenerate constant (0.03) that Day 54 diagnosed --
    #     this fixture doesn't naturally produce it, so this also confirms
    #     the function isn't secretly falling back to a lookup table.
    assert not np.any(np.isclose(result.dropna(), 0.03)), (
        "FATAL: a computed q_2_v2 value equals the degenerate consequence-"
        "lookup constant 0.03 -- possible regression to the old behavior."
    )

    print("Synthetic self-test PASSED. Per-stratum independence, tie "
          "handling, cross-stratum independence, and the missing-value "
          "rule (NaN raw_score -> NaN q_2_v2, row preserved) all verified "
          "against known ground truth.")


# ── Real-data run ──────────────────────────────────────────────────────
def run_real_data():
    df = load_and_validate(INPUT_PATH, REQUIRED_COLS)

    df[Q2_V2_COL] = compute_q2_empirical(df)

    # Report missingness per source_file so the VUS gap is visible in the
    # log, not just asserted later -- this is the same fact Block 6 has
    # to make a decision about, surfaced here first.
    print("Rows with NaN raw_score (-> NaN q_2_v2) per source_file:")
    print(df.groupby(SOURCE_COL)[RAW_COL].apply(lambda s: s.isna().sum()).to_string())
    print()
    print("q_2_v2 distinct-value count per source_file (guard against a "
          "repeat of the Day 54 degeneracy -- should be large, not 3-4):")
    print(df.groupby(SOURCE_COL)[Q2_V2_COL].nunique(dropna=True).to_string())
    print()

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote corrected feature table to {OUTPUT_PATH}\n")

    canonical = df[df[CANONICAL_COL].astype(str) == "True"].copy()

    # ── Validation gate: arm-b (TP53_68b) deleterious vs benign q_2_v2 ──
    arm_b = canonical[canonical[SOURCE_COL] == "TP53_68b"]
    arm_b_benign = arm_b[arm_b[CLASS_COL] == "benign"][Q2_V2_COL].dropna()
    arm_b_del = arm_b[arm_b[CLASS_COL] == "deleterious"][Q2_V2_COL].dropna()

    if len(arm_b_benign) == 0 or len(arm_b_del) == 0:
        sys.exit(
            f"FATAL: arm-b validation gate cannot run -- empty group after "
            f"dropna. benign n={len(arm_b_benign)}, deleterious n={len(arm_b_del)}. "
            f"Not proceeding."
        )

    u_stat, p_val = mannwhitneyu(arm_b_del, arm_b_benign, alternative="greater")

    print("VALIDATION GATE (pre-stated, arm-b TP53_68b): "
          "deleterious q_2_v2 stochastically greater than benign q_2_v2")
    print(f"n_deleterious={len(arm_b_del)}, n_benign={len(arm_b_benign)}")
    print(f"mean q_2_v2: deleterious={arm_b_del.mean():.4f}, benign={arm_b_benign.mean():.4f}")
    print(f"Mann-Whitney U={u_stat:.1f}, p={p_val:.4g}")

    if p_val >= 0.05:
        sys.exit(
            f"GATE FAILED: p={p_val:.4g} >= 0.05. Per the framework, this is "
            f"a bug in compute_q2_v2.py, not grounds to revise the criterion. "
            f"Stop here, name the cause at file/line level before any further "
            f"change. Not proceeding to the D(mu) recompute."
        )
    print("GATE PASSED.\n")

    # ── Recompute D(mu): old q_2 vs new q_2_v2, TP53-only comparator ────
    dmu_mod = load_dmu_module(DMU_SCRIPT_PATH)

    vus_rows = canonical[
        (canonical[GENE_COL] == "TP53") & (canonical[CLASS_COL] == "VUS")
    ].copy()
    benign_rows, del_rows = dmu_mod.select_comparator_groups(canonical, "TP53")

    def dmu_with(q2_col, frame):
        f = frame.dropna(subset=[q2_col, "q_3", "q_4"]).copy()
        f["dmu"] = dmu_mod.compute_dmu_reweighted(f[q2_col], f["q_3"], f["q_4"])
        return f

    benign_old, del_old, vus_old = dmu_with(Q2_COL, benign_rows), dmu_with(Q2_COL, del_rows), dmu_with(Q2_COL, vus_rows)
    benign_new, del_new, vus_new = dmu_with(Q2_V2_COL, benign_rows), dmu_with(Q2_V2_COL, del_rows), dmu_with(Q2_V2_COL, vus_rows)

    print(f"D(mu) recompute -- TP53-only comparator (matches Day 48 CONFIRMED-verdict setting)")
    print(f"Training population (n): benign old={len(benign_old)}/new={len(benign_new)}, "
          f"deleterious old={len(del_old)}/new={len(del_new)}")
    print(f"VUS population (n): old={len(vus_old)}/new={len(vus_new)} "
          f"(out of {len(vus_rows)} canonical TP53 VUS rows total)\n")

    # Nearest-centroid classification: for each VUS row, assign to
    # whichever of {benign, deleterious} training-centroid mean D(mu) is
    # closer, done separately for old and new. A VUS row with no D(mu)
    # under a given version (dropped by dropna above) is reported as
    # UNDEFINED for that version rather than silently excluded from the
    # comparison.
    def classify(vus_frame, benign_frame, del_frame, all_vus_ids):
        centroid_benign = benign_frame["dmu"].mean()
        centroid_del = del_frame["dmu"].mean()
        labels = {}
        for vid, d in zip(vus_frame["variant_id"], vus_frame["dmu"]):
            labels[vid] = "deleterious_like" if abs(d - centroid_del) < abs(d - centroid_benign) else "benign_like"
        for vid in all_vus_ids:
            labels.setdefault(vid, "UNDEFINED")
        return labels, centroid_benign, centroid_del

    all_vus_ids = vus_rows["variant_id"].tolist()
    labels_old, cb_old, cd_old = classify(vus_old, benign_old, del_old, all_vus_ids)
    labels_new, cb_new, cd_new = classify(vus_new, benign_new, del_new, all_vus_ids)

    print(f"Training centroids -- old: benign={cb_old:.4f}, deleterious={cd_old:.4f} "
          f"(separation={cd_old - cb_old:.4f})")
    print(f"Training centroids -- new: benign={cb_new:.4f}, deleterious={cd_new:.4f} "
          f"(separation={cd_new - cb_new:.4f})\n")

    n_changed = sum(1 for vid in all_vus_ids if labels_old[vid] != labels_new[vid])
    n_became_undefined = sum(
        1 for vid in all_vus_ids if labels_old[vid] != "UNDEFINED" and labels_new[vid] == "UNDEFINED"
    )
    n_stable = len(all_vus_ids) - n_changed

    print(f"VARIANT-CLASSIFICATION-CHANGE COUNT (of {len(all_vus_ids)} canonical TP53 VUS):")
    print(f"  changed:                {n_changed}")
    print(f"  stable:                 {n_stable}")
    print(f"  of which became UNDEFINED (had a label under old q_2, lost it under q_2_v2): {n_became_undefined}")
    print()
    if n_became_undefined == len(all_vus_ids):
        print("NOTE: 100% of VUS classifications became UNDEFINED under q_2_v2. "
              "This is not a flip to the opposite class -- it is q_2_v2 = NaN "
              "for all clinvar_tp53_vus_raw rows, because raw_score is NaN for "
              "100% of that source_file. The old degenerate q_2 (0.03/0.02/0.30, "
              "keyed on consequence) produced a numeric value for every VUS row "
              "regardless of whether the underlying assay data existed. The "
              "correction does not fix the VUS side of the CONFIRMED verdict -- "
              "it removes a value that was never real to begin with. This is "
              "exactly the structural gap Block 6 has to decide on: whether to "
              "reweight T2 out for VUS specifically, or flag CONFIRMED as "
              "unverifiable on its dominant term until a real T2 proxy for VUS "
              "exists.")

    print("\nWrite the training-population Mann-Whitney result and the "
          "classification-change table above into q2_correction_verdict_v1.md "
          "by hand, unhedged first line, verbatim from this output.")


if __name__ == "__main__":
    synthetic_self_test()
    print("\nSelf-test passed. Proceeding to real-data run.\n")
    run_real_data()