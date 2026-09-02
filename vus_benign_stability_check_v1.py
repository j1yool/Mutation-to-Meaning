"""
vus_benign_stability_check_v1.py

Day 51, Block 4 (Mutation-to-Meaning) — mutation-to-meaning-distance repo.

Purpose
-------
Sensitivity check on the Day 48 CONFIRMED verdict (TP53-only, canonical,
complete-case: VUS n=324 vs benign n=1282, Mann-Whitney p=0.000225).

IMPORTANT CORRECTION vs. how this was originally framed in the Day 51
schedule: this is NOT a "full-sample vs. complete-case" comparison. The
Day 48 verdict IS ALREADY complete-case -- compute_reweighted_dmu_v2.py's
run_real_data() already does dropna(subset=[q_2,q_3,q_4]) before scoring,
and the locked missing-data policy (flag-as-undefined for 2+ missing
transitions, zero-fill explicitly rejected) means there is no legitimate
"full sample" D(mu) to compare against -- q_3/q_4 are always jointly
missing (confirmed Day 50), so any 2+-missing row is permanently undefined
by policy, full stop.

What this script actually does instead: a WORST-CASE BOUND sensitivity
analysis. Of the 4,215 TP53-canonical benign rows, 2,933 (69.6%) are
excluded from the Day 48 comparison because q_3/q_4 are missing. This
script asks: if those excluded rows were assigned the MAXIMUM possible
q_3=q_4=1 (the most adversarial assumption against the CONFIRMED
verdict -- pushing excluded benign rows toward maximum distance, i.e.
maximally VUS/deleterious-like) and folded into the benign comparison
group, does VUS-vs-benign separation survive?

This is NOT zero-fill (which is banned) and it is NOT proposed as a real
score for these rows or a change to the locked missing-data policy -- it
is a one-directional bounding test, in the spirit of Sterne et al. 2009's
tipping-point sensitivity analysis (Block 3 reading). VUS's own missing
rows (277 of 601) are left untouched at their current official exclusion
-- this script only stress-tests the benign comparator side, because that
is the side the Day 51 forward note actually raised the concern about.

Convention compliance
----------------------
- Threading env vars set before any numeric import.
- synthetic_self_test() runs first; sys.exit(1) on any assertion failure.
- Reuses s_transform / compute_dmu_reweighted / select_comparator_groups /
  load_and_validate from compute_reweighted_dmu_v2.py via
  importlib.util.spec_from_file_location -- the D(mu) math and group
  construction logic are NOT reimplemented here.
- Schema validated against the real, confirmed columns in
  variant_layer_features_v2.csv; sys.exit(1) with actual columns on drift.

REQUIRED EDIT BEFORE RUNNING:
  REPO_ROOT -- the MUTATION TO MEANING directory containing
  compute_reweighted_dmu_v2.py and data/variant_layer_features_v2.csv
  (compute_reweighted_dmu_v2.py's own INPUT_PATH is the relative path
  "data/variant_layer_features_v2.csv", so this script chdir's into
  REPO_ROOT before importing/calling it, exactly as Block 2's script did
  for the Logic Circuits code directory).
"""

import os

# --- Threading env vars: MUST be set before any numeric import ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import importlib.util
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu  # noqa: E402


# ============================================================
# CONFIG — EDIT ME
# ============================================================

# EDIT ME: the MUTATION TO MEANING directory (contains compute_reweighted_dmu_v2.py
# and data/variant_layer_features_v2.csv)
REPO_ROOT = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"

PIPELINE_MODULE_PATH = os.path.join(REPO_ROOT, "compute_reweighted_dmu_v2.py")
OUTPUT_CSV = os.path.join(REPO_ROOT, "vus_benign_stability_check_v1.csv")

# Sanity-check target: this is what Day 48's actual result was. This
# script warns (not fatal) if its own baseline reproduction doesn't match,
# since a mismatch is informative, not necessarily an error in THIS script.
DAY48_REFERENCE_P = 0.000225
DAY48_REFERENCE_P_TOLERANCE = 0.05  # relative tolerance for the sanity-check warning

# The worst-case bound tested: assign missing q_3/q_4 to this value (max
# of the [0,1] domain). NOT zero-fill; see module docstring for rationale.
WORST_CASE_Q_VALUE = 1.0

ALPHA = 0.05


# ============================================================
# Synthetic self-test — MUST pass before any real-data run
# ============================================================

def synthetic_self_test(pipeline_module) -> None:
    s_transform = pipeline_module.s_transform
    compute_dmu_reweighted = pipeline_module.compute_dmu_reweighted

    # --- Check 1: worst-case fill increases D(mu) relative to any lower
    #     q_3/q_4 value at the same q_2, confirming the bound actually
    #     pushes in the adversarial (higher-distance) direction. ---
    q2_fixed = 0.03  # the dominant real q_2 level for benign rows
    baseline_low = compute_dmu_reweighted(q2_fixed, 0.02, 0.02)
    worst_case = compute_dmu_reweighted(q2_fixed, WORST_CASE_Q_VALUE, WORST_CASE_Q_VALUE)
    assert worst_case > baseline_low, (
        f"FATAL: worst-case D(mu) ({worst_case:.4f}) is not greater than a "
        f"low-q3/q4 baseline ({baseline_low:.4f}) at the same q_2 -- the "
        f"bound is not actually adversarial in the intended direction."
    )

    # --- Check 2: worst-case fill must NOT be zero-fill. q_3=q_4=0 would
    #     be the explicitly-banned policy; confirm this script never uses it. ---
    assert WORST_CASE_Q_VALUE != 0.0, (
        "FATAL: WORST_CASE_Q_VALUE is 0.0 -- this is zero-fill, which is "
        "explicitly rejected by the locked missing-data policy. Halting."
    )

    # --- Check 3: synthetic group assembly -- confirm that combining
    #     "observed" rows (real q_3/q_4) with "worst-case-filled" rows
    #     (missing q_3/q_4 replaced with WORST_CASE_Q_VALUE) produces a
    #     group of the correct total size, and that only the originally-
    #     missing rows were altered. ---
    synthetic_benign = pd.DataFrame({
        "q_2": [0.03, 0.03, 0.95, 0.03],
        "q_3": [0.02, np.nan, 0.10, np.nan],
        "q_4": [0.02, np.nan, 0.10, np.nan],
    })
    is_missing = synthetic_benign["q_3"].isna()
    assert is_missing.sum() == 2, "Synthetic setup error: expected 2 missing rows"

    filled = synthetic_benign.copy()
    filled.loc[is_missing, "q_3"] = WORST_CASE_Q_VALUE
    filled.loc[is_missing, "q_4"] = WORST_CASE_Q_VALUE

    assert filled["q_3"].isna().sum() == 0, (
        "FATAL: worst-case fill left NaN values in q_3 -- fill logic is broken."
    )
    # Observed rows must be untouched
    assert filled.loc[~is_missing, "q_3"].tolist() == synthetic_benign.loc[~is_missing, "q_3"].tolist(), (
        "FATAL: worst-case fill altered rows that were NOT missing -- "
        "this must only touch originally-missing rows."
    )
    assert (filled.loc[is_missing, "q_3"] == WORST_CASE_Q_VALUE).all(), (
        "FATAL: worst-case fill did not apply WORST_CASE_Q_VALUE to missing rows."
    )

    dmu_filled = compute_dmu_reweighted(filled["q_2"], filled["q_3"], filled["q_4"])
    assert len(dmu_filled) == 4, "FATAL: D(mu) not computed for all rows after fill."
    assert not np.isnan(dmu_filled).any(), "FATAL: D(mu) still NaN after worst-case fill."

    # --- Check 4: Mann-Whitney mechanics on synthetic data -- a group
    #     shifted higher should show a directionally correct, computable
    #     p-value against a fixed reference group. ---
    rng = np.random.default_rng(20260820)
    ref_group = compute_dmu_reweighted(
        np.full(50, 0.03), np.full(50, 0.02), np.full(50, 0.02)
    )
    shifted_group = compute_dmu_reweighted(
        np.full(50, 0.03), np.full(50, 0.9), np.full(50, 0.9)
    )
    u_stat, p_val = mannwhitneyu(ref_group, shifted_group, alternative="two-sided")
    assert p_val < ALPHA, (
        f"FATAL: synthetic Mann-Whitney on a clearly-shifted group did not "
        f"reach significance (p={p_val:.4g}) -- test mechanics broken."
    )

    print("[synthetic_self_test] PASSED — worst-case bound direction, "
          "non-zero-fill guard, fill-logic isolation, and Mann-Whitney "
          "mechanics all confirmed on synthetic data.")


# ============================================================
# Real-data run
# ============================================================

def load_pipeline_module():
    if not os.path.exists(PIPELINE_MODULE_PATH):
        sys.exit(f"[FATAL] PIPELINE_MODULE_PATH does not exist: {PIPELINE_MODULE_PATH}")

    spec = importlib.util.spec_from_file_location("pipeline_module", PIPELINE_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required_attrs = [
        "s_transform", "compute_dmu_reweighted", "select_comparator_groups",
        "load_and_validate", "REQUIRED_COLS", "GENE_COL", "CANONICAL_COL",
        "Q2_COL", "Q3_COL", "Q4_COL", "CLASS_COL", "INPUT_PATH",
    ]
    missing_attrs = [a for a in required_attrs if not hasattr(module, a)]
    if missing_attrs:
        sys.exit(
            f"[FATAL] compute_reweighted_dmu_v2.py is missing expected "
            f"attributes: {missing_attrs}\n"
            f"Actually available: {[n for n in dir(module) if not n.startswith('_')]}\n"
            "The pipeline script has changed since Day 51's confirmation -- "
            "re-diagnose before updating this script's assumptions."
        )
    return module


def main():
    print("=" * 70)
    print(f"vus_benign_stability_check_v1.py — run at {datetime.now().isoformat()}")
    print("=" * 70)

    if not os.path.isdir(REPO_ROOT):
        sys.exit(f"[FATAL] REPO_ROOT does not exist: {REPO_ROOT}. Edit REPO_ROOT in CONFIG.")

    original_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        pipeline_module = load_pipeline_module()
        synthetic_self_test(pipeline_module)

        df = pipeline_module.load_and_validate(
            pipeline_module.INPUT_PATH, pipeline_module.REQUIRED_COLS
        )
    finally:
        os.chdir(original_cwd)

    GENE_COL = pipeline_module.GENE_COL
    CANONICAL_COL = pipeline_module.CANONICAL_COL
    Q2_COL = pipeline_module.Q2_COL
    Q3_COL = pipeline_module.Q3_COL
    Q4_COL = pipeline_module.Q4_COL
    CLASS_COL = pipeline_module.CLASS_COL
    compute_dmu_reweighted = pipeline_module.compute_dmu_reweighted

    canonical = df[df[CANONICAL_COL].astype(str) == "True"].copy()

    vus_rows = canonical[
        (canonical[GENE_COL] == "TP53") & (canonical[CLASS_COL] == "VUS")
    ].copy()

    # Reuse the pipeline's own comparator-selection logic, TP53-only, to
    # exactly match the Day 48 setup (not the Day 49 pooled rerun).
    benign_rows, _del_rows = pipeline_module.select_comparator_groups(canonical, "TP53")

    if len(vus_rows) == 0 or len(benign_rows) == 0:
        sys.exit(
            f"[FATAL] Empty group(s) after filtering. VUS={len(vus_rows)}, "
            f"benign={len(benign_rows)}. Not proceeding."
        )

    # --- Step 1: reproduce the Day 48 baseline exactly (complete-case,
    # both groups), as a sanity check before running the sensitivity test. ---
    vus_complete = vus_rows.dropna(subset=[Q2_COL, Q3_COL, Q4_COL]).copy()
    benign_complete = benign_rows.dropna(subset=[Q2_COL, Q3_COL, Q4_COL]).copy()

    vus_complete["dmu"] = compute_dmu_reweighted(
        vus_complete[Q2_COL], vus_complete[Q3_COL], vus_complete[Q4_COL]
    )
    benign_complete["dmu"] = compute_dmu_reweighted(
        benign_complete[Q2_COL], benign_complete[Q3_COL], benign_complete[Q4_COL]
    )

    u_baseline, p_baseline = mannwhitneyu(
        vus_complete["dmu"], benign_complete["dmu"], alternative="two-sided"
    )
    vus_median = float(np.median(vus_complete["dmu"]))
    benign_complete_median = float(np.median(benign_complete["dmu"]))

    rel_diff = abs(p_baseline - DAY48_REFERENCE_P) / DAY48_REFERENCE_P
    if rel_diff > DAY48_REFERENCE_P_TOLERANCE:
        print(
            f"[WARNING] Reproduced baseline p={p_baseline:.6g} differs from "
            f"the Day 48 reference p={DAY48_REFERENCE_P} by more than "
            f"{DAY48_REFERENCE_P_TOLERANCE:.0%}. This may mean the underlying "
            f"data or filtering has changed since Day 48 -- worth naming as "
            f"its own item before trusting the sensitivity result below."
        )
    else:
        print(f"Baseline reproduction OK: p={p_baseline:.6g} "
              f"(Day 48 reference: {DAY48_REFERENCE_P})")

    # --- Step 2: worst-case-bound sensitivity test. Missing benign rows
    # (q_3/q_4 both NaN) get WORST_CASE_Q_VALUE; observed benign rows and
    # all VUS rows are untouched from the baseline above. ---
    benign_missing = benign_rows[benign_rows[Q3_COL].isna()].copy()
    xor_check = benign_rows[Q3_COL].isna() ^ benign_rows[Q4_COL].isna()
    if xor_check.sum() > 0:
        sys.exit(
            f"[FATAL] {int(xor_check.sum())} benign row(s) have exactly one "
            f"of q_3/q_4 missing, contradicting the joint-missingness finding "
            f"confirmed on Day 50. Named-cause investigation required before "
            f"proceeding with a worst-case fill that assumes joint missingness."
        )

    benign_missing[Q3_COL] = WORST_CASE_Q_VALUE
    benign_missing[Q4_COL] = WORST_CASE_Q_VALUE
    benign_missing["dmu"] = compute_dmu_reweighted(
        benign_missing[Q2_COL], benign_missing[Q3_COL], benign_missing[Q4_COL]
    )

    benign_worst_case = pd.concat(
        [benign_complete[["dmu"]], benign_missing[["dmu"]]], ignore_index=True
    )

    expected_worst_case_n = len(benign_complete) + len(benign_missing)
    if len(benign_worst_case) != expected_worst_case_n or len(benign_worst_case) != len(benign_rows):
        sys.exit(
            f"[FATAL] Worst-case benign group size ({len(benign_worst_case)}) does not "
            f"equal complete ({len(benign_complete)}) + missing ({len(benign_missing)}) "
            f"or total TP53 canonical benign ({len(benign_rows)}). Row accounting is "
            f"broken -- do not trust the sensitivity result until this is fixed."
        )

    u_worst_case, p_worst_case = mannwhitneyu(
        vus_complete["dmu"], benign_worst_case["dmu"], alternative="two-sided"
    )
    benign_worst_case_median = float(np.median(benign_worst_case["dmu"]))

    # Effect-size sanity check: a smaller p-value under worst-case is only
    # good news if the median GAP (not just significance) held or widened.
    # A p-value can shrink from sample size alone (n: 1282 -> 4215) even if
    # the groups have moved closer together -- this distinguishes the two.
    baseline_gap = vus_median - benign_complete_median
    worst_case_gap = vus_median - benign_worst_case_median
    gap_direction_preserved = (
        (baseline_gap > 0 and worst_case_gap > 0) or (baseline_gap < 0 and worst_case_gap < 0)
    )
    gap_narrowed = abs(worst_case_gap) < abs(baseline_gap)

    baseline_significant = p_baseline < ALPHA
    worst_case_significant = p_worst_case < ALPHA

    if baseline_significant and worst_case_significant:
        if not gap_direction_preserved:
            verdict = (
                "SIGN-FLIP UNDER WORST CASE — Both baseline and worst-case Mann-Whitney "
                "tests are significant (two-sided), but the median relationship reverses: "
                "at baseline VUS median exceeds benign median (gap={:.4f}); under the "
                "worst-case bound, benign median exceeds VUS median (gap={:.4f}). "
                "Two-sided significance survives, but the DIRECTIONAL claim underlying "
                "'CONFIRMED' -- that VUS shows elevated distance relative to benign -- "
                "does NOT survive the bound. This is a substantive finding, not a "
                "footnote: report both p-values AND the sign flip explicitly, and treat "
                "the CONFIRMED status as requiring re-examination, not as robust."
            ).format(baseline_gap, worst_case_gap)
        elif gap_narrowed:
            verdict = (
                "ROBUST BUT NARROWING — Day 48 CONFIRMED verdict remains "
                "significant under the worst-case bound (p still < 0.05), and "
                "the median gap direction is preserved, but it narrowed under "
                "the bound (baseline gap={:.4f} -> worst-case gap={:.4f}). The "
                "smaller worst-case p-value is at least partly a sample-size "
                "effect (n: {} -> {}), not purely strengthened separation. "
                "Report both the significance survival AND the narrowing gap."
            ).format(baseline_gap, worst_case_gap, len(benign_complete), len(benign_worst_case))
        else:
            verdict = (
                "ROBUST — Day 48 CONFIRMED verdict survives the worst-case bound "
                "with direction and magnitude both preserved or widened "
                "(baseline gap={:.4f}, worst-case gap={:.4f})."
            ).format(baseline_gap, worst_case_gap)
    elif baseline_significant and not worst_case_significant:
        verdict = (
            "FRAGILE — Day 48 CONFIRMED verdict does NOT survive the worst-case "
            "bound. Separation is significant only because the excluded 69.6% "
            "of benign rows are dropped; under the most adversarial plausible "
            "assumption about their values, significance is lost. This requires "
            "revising the CONFIRMED status, not a footnote."
        )
    else:
        verdict = (
            "BASELINE REPRODUCTION FAILED TO REPLICATE SIGNIFICANCE — "
            "investigate before drawing any conclusion about robustness."
        )

    results = {
        "vus_n_complete_case": len(vus_complete),
        "vus_median_dmu": vus_median,
        "benign_n_complete_case": len(benign_complete),
        "benign_complete_median_dmu": benign_complete_median,
        "benign_n_missing_worst_case_filled": len(benign_missing),
        "benign_n_worst_case_total": len(benign_worst_case),
        "benign_worst_case_median_dmu": benign_worst_case_median,
        "baseline_gap_vus_minus_benign": baseline_gap,
        "worst_case_gap_vus_minus_benign": worst_case_gap,
        "gap_direction_preserved": gap_direction_preserved,
        "gap_narrowed_under_worst_case": gap_narrowed,
        "baseline_p_value": p_baseline,
        "baseline_significant": baseline_significant,
        "day48_reference_p": DAY48_REFERENCE_P,
        "worst_case_p_value": p_worst_case,
        "worst_case_significant": worst_case_significant,
        "worst_case_q_value_used": WORST_CASE_Q_VALUE,
        "verdict": verdict,
    }

    print("\n" + "=" * 70)
    print("VUS-vs-BENIGN STABILITY CHECK RESULTS")
    print("=" * 70)
    for k, v in results.items():
        print(f"  {k}: {v}")
    print("=" * 70)

    pd.DataFrame([results]).to_csv(OUTPUT_CSV, index=False)
    print(f"\nResults written to: {OUTPUT_CSV}")
    print(
        "\nTranscribe the verdict above, unhedged, as line one of "
        "vus_benign_stability_v1.md, citing baseline_p_value and "
        "worst_case_p_value explicitly."
    )


if __name__ == "__main__":
    main()