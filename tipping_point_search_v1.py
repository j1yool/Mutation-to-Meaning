"""
tipping_point_search_v1.py

Day 52, Block 1 (Mutation-to-Meaning) — mutation-to-meaning-distance repo.

Purpose
-------
Day 51's vus_benign_stability_check_v1.py tested exactly ONE point: the
worst-case bound (q_3=q_4=1.0) for the 2,933 TP53-canonical benign rows
with jointly-missing q_3/q_4, and found a SIGN-FLIP (baseline gap=+0.0551,
worst-case gap=-0.4517). That tells us the sign flips SOMEWHERE between
"no adjustment" and the literal maximum -- it does not tell us WHERE.

This script performs the actual Sterne et al. 2009-style tipping-point
search: sweep the fill value across the plausible-to-extreme range and
find the specific value at which the median gap (VUS - benign) crosses
zero. A crossover near the observed empirical range is a much bigger
threat to the Day 48 CONFIRMED verdict than a crossover that requires an
assumption near the literal maximum.

CORRECTION vs. Day 51's forward note: the note approximated the observed
q_3/q_4 range as "0.02-0.95". Checked directly against the real data
(TP53-canonical benign complete-case rows) here: the actual observed
combined min/max is [0.0, 0.9974489795918368], not [0.02, 0.95]. This
script sweeps from the true observed minimum, not the approximated one.

Scope, unchanged from Day 51 (same construction, extended across a range)
--------------------------------------------------------------------------
- Comparator: TP53-only (matches Day 48's actual CONFIRMED setup, NOT the
  Day 49 pooled rerun -- select_comparator_groups(canonical, "TP53")).
- Only the benign side is fill-swept. VUS rows are left at their official
  complete-case exclusion (n=324), exactly as Day 51 scoped it: "VUS's own
  missing rows (277 of 601) are left untouched... this script only
  stress-tests the benign comparator side."
- Only rows with JOINTLY missing q_3/q_4 are touched (confirmed Day 50,
  re-verified here via the same xor guard Day 51 used).
- q_2 is never touched -- only q_3/q_4 are swept, per the forward note.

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
- One diagnostic maximum: if the self-test fails, the FIRST and ONLY
  check before reporting the raw error is whether dmu_func is receiving
  scalar/array q_2 alongside the swept q_3/q_4 (not just the two changed
  values) -- reweighted D(mu) requires q_2 for every call.

REQUIRED EDIT BEFORE RUNNING:
  REPO_ROOT -- the MUTATION TO MEANING directory containing
  compute_reweighted_dmu_v2.py and data/variant_layer_features_v2.csv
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

REPO_ROOT = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"

PIPELINE_MODULE_PATH = os.path.join(REPO_ROOT, "compute_reweighted_dmu_v2.py")
SWEEP_OUTPUT_CSV = os.path.join(REPO_ROOT, "tipping_point_sweep_v1.csv")
SCHEMA_OUTPUT_TXT = os.path.join(REPO_ROOT, "schema_confirmation_day52.txt")

# Fill-value step. Range itself is NOT hardcoded here -- it is derived from
# the real observed q_3/q_4 range at runtime (see main()), per the
# no-guessing convention. This constant only sets the resolution of the
# sweep between that observed floor and 1.0.
FILL_STEP = 0.05

ALPHA = 0.05


# ============================================================
# Core sweep + crossover-detection logic (importable, testable)
# ============================================================

def sweep_fill_values(vus_dmu, benign_complete_dmu, benign_missing_df,
                       q2_col, q3_col, q4_col, fill_range, dmu_func):
    """
    For each candidate fill value, replace q_3/q_4 on the
    jointly-missing benign rows with that value, recompute D(mu) for
    those rows only, combine with the untouched benign-complete rows,
    and record the median gap against the (fixed) VUS median.

    vus_dmu: 1D array of already-computed VUS D(mu) values (complete-case,
        untouched across the whole sweep -- only benign is stress-tested).
    benign_complete_dmu: 1D array of already-computed D(mu) for the benign
        rows that were NEVER missing (untouched across the whole sweep).
    benign_missing_df: DataFrame of ONLY the jointly-missing benign rows,
        containing at least q2_col (q3_col/q4_col will be overwritten
        per fill value inside this function -- pass the frame with its
        real q_2 values intact).
    dmu_func: compute_dmu_reweighted, imported from the pipeline module.

    Returns a DataFrame with columns:
        fill_value, median_vus_dmu, median_benign_dmu, gap, gap_sign,
        p_value, benign_n_total
    """
    vus_median = float(np.median(vus_dmu))
    rows = []
    for fill_value in fill_range:
        filled = benign_missing_df.copy()
        filled[q3_col] = fill_value
        filled[q4_col] = fill_value
        filled_dmu = dmu_func(filled[q2_col], filled[q3_col], filled[q4_col])

        benign_all_dmu = np.concatenate([np.asarray(benign_complete_dmu), np.asarray(filled_dmu)])
        benign_median = float(np.median(benign_all_dmu))
        gap = vus_median - benign_median

        _, p_value = mannwhitneyu(vus_dmu, benign_all_dmu, alternative="two-sided")

        rows.append({
            "fill_value": float(fill_value),
            "median_vus_dmu": vus_median,
            "median_benign_dmu": benign_median,
            "gap": gap,
            "gap_sign": int(np.sign(gap)),
            "p_value": float(p_value),
            "benign_n_total": len(benign_all_dmu),
        })
    return pd.DataFrame(rows)


def find_crossover(sweep_df):
    """
    Scan the swept gap column in fill_value order for a sign change and
    linearly interpolate the zero-crossing between the two bracketing
    fill values. Returns (crossover_fill_value, in_range: bool) or
    (None, False) if no sign change occurs anywhere in the swept range.
    """
    df = sweep_df.sort_values("fill_value").reset_index(drop=True)
    for i in range(len(df) - 1):
        g0, g1 = df.loc[i, "gap"], df.loc[i + 1, "gap"]
        if g0 == 0.0:
            return float(df.loc[i, "fill_value"]), True
        if (g0 > 0 and g1 <= 0) or (g0 < 0 and g1 >= 0):
            f0, f1 = df.loc[i, "fill_value"], df.loc[i + 1, "fill_value"]
            # Linear interpolation for the zero crossing between the two points.
            crossover = f0 + (0.0 - g0) * (f1 - f0) / (g1 - g0)
            return float(crossover), True
    return None, False


# ============================================================
# Synthetic self-test — MUST pass before any real-data run
# ============================================================

def synthetic_self_test(pipeline_module) -> None:
    compute_dmu_reweighted = pipeline_module.compute_dmu_reweighted

    # --- Engineer a known crossover. All synthetic rows share q_2=0.5.
    # VUS rows are built with q_3=q_4=0.62 (fixed), so their median D(mu)
    # equals compute_dmu_reweighted(0.5, 0.62, 0.62) exactly. Benign rows
    # are ALL treated as "missing" (fill-swept), sharing q_2=0.5, so their
    # median D(mu) at any fill value F equals compute_dmu_reweighted(0.5, F, F)
    # exactly (monotonic increasing in F, per v1's own monotonicity check).
    # The true crossover is therefore F=0.62 exactly, by construction. ---
    Q2_FIXED = 0.5
    TRUE_CROSSOVER = 0.62

    vus_synth = pd.DataFrame({
        "q_2": [Q2_FIXED] * 20,
        "q_3": [TRUE_CROSSOVER] * 20,
        "q_4": [TRUE_CROSSOVER] * 20,
    })
    vus_dmu_synth = compute_dmu_reweighted(vus_synth["q_2"], vus_synth["q_3"], vus_synth["q_4"])

    benign_missing_synth = pd.DataFrame({
        "q_2": [Q2_FIXED] * 20,
        "q_3": [np.nan] * 20,   # will be overwritten per fill value inside sweep_fill_values
        "q_4": [np.nan] * 20,
    })
    benign_complete_dmu_synth = np.array([])  # no untouched benign rows in this synthetic case

    fill_range_synth = np.round(np.arange(0.30, 0.91, FILL_STEP), 10)
    assert any(abs(f - 0.60) < 1e-9 for f in fill_range_synth), \
        "Synthetic setup error: fill grid must straddle the true crossover at 0.62."

    sweep_result = sweep_fill_values(
        vus_dmu_synth, benign_complete_dmu_synth, benign_missing_synth,
        "q_2", "q_3", "q_4", fill_range_synth, compute_dmu_reweighted,
    )

    # --- Check 1: gap must be strictly decreasing as fill increases
    # (monotonic construction) -- confirms the sweep mechanics themselves,
    # independent of the crossover-finding logic. ---
    gaps = sweep_result.sort_values("fill_value")["gap"].to_numpy()
    assert np.all(np.diff(gaps) < 0), \
        f"FATAL: gap is not monotonically decreasing across the sweep -- sweep mechanics broken. Gaps: {gaps}"

    # --- Check 2: gap must be positive below the true crossover and
    # negative above it, at the grid points nearest the crossover. ---
    below = sweep_result[np.isclose(sweep_result["fill_value"], 0.60)]["gap"].iloc[0]
    above = sweep_result[np.isclose(sweep_result["fill_value"], 0.65)]["gap"].iloc[0]
    assert below > 0, f"FATAL: gap at fill=0.60 should be positive (below true crossover 0.62), got {below:.4f}"
    assert above < 0, f"FATAL: gap at fill=0.65 should be negative (above true crossover 0.62), got {above:.4f}"

    # --- Check 3: crossover detection recovers the true value within a
    # tolerance band, per Block 1's spec (assert between 0.55 and 0.65). ---
    crossover, in_range = find_crossover(sweep_result)
    assert in_range and crossover is not None, "FATAL: crossover-detection failed to find a sign change it should have found."
    assert 0.55 < crossover < 0.65, \
        f"FATAL: detected crossover {crossover:.4f} is outside the expected band (0.55, 0.65) around the true value 0.62."

    # --- Check 4: no-crossover case must return (None, False), not a
    # spurious value -- confirms the function doesn't hallucinate a
    # crossover when the gap never changes sign. ---
    no_crossover_df = pd.DataFrame({
        "fill_value": [0.1, 0.2, 0.3],
        "gap": [0.5, 0.4, 0.3],  # always positive, never crosses zero
    })
    result, in_range_flag = find_crossover(no_crossover_df)
    assert result is None and in_range_flag is False, \
        f"FATAL: find_crossover hallucinated a crossover ({result}) on data with no sign change."

    print("[synthetic_self_test] PASSED — sweep monotonicity, sign placement "
          f"around the engineered crossover (true={TRUE_CROSSOVER}), "
          f"interpolated recovery ({crossover:.4f}), and no-crossover guard "
          "all confirmed on synthetic data.")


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
        "compute_dmu_reweighted", "select_comparator_groups",
        "load_and_validate", "REQUIRED_COLS", "GENE_COL", "CANONICAL_COL",
        "Q2_COL", "Q3_COL", "Q4_COL", "CLASS_COL", "INPUT_PATH",
    ]
    missing_attrs = [a for a in required_attrs if not hasattr(module, a)]
    if missing_attrs:
        sys.exit(
            f"[FATAL] compute_reweighted_dmu_v2.py is missing expected "
            f"attributes: {missing_attrs}\n"
            f"Actually available: {[n for n in dir(module) if not n.startswith('_')]}\n"
            "The pipeline script has changed since Day 52's confirmation -- "
            "re-diagnose before updating this script's assumptions."
        )
    return module


def main():
    print("=" * 70)
    print(f"tipping_point_search_v1.py — run at {datetime.now().isoformat()}")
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

    with open(SCHEMA_OUTPUT_TXT, "w") as f:
        f.write(f"Schema confirmation, Day 52, run at {datetime.now().isoformat()}\n")
        f.write(f"Source file: {pipeline_module.INPUT_PATH} (via REPO_ROOT={REPO_ROOT})\n\n")
        f.write(f"Columns: {list(df.columns)}\n")
        f.write(f"Shape: {df.shape}\n")
    print(f"Schema confirmation written to: {SCHEMA_OUTPUT_TXT}")

    GENE_COL = pipeline_module.GENE_COL
    CANONICAL_COL = pipeline_module.CANONICAL_COL
    Q2_COL = pipeline_module.Q2_COL
    Q3_COL = pipeline_module.Q3_COL
    Q4_COL = pipeline_module.Q4_COL
    CLASS_COL = pipeline_module.CLASS_COL
    compute_dmu_reweighted = pipeline_module.compute_dmu_reweighted

    canonical = df[df[CANONICAL_COL].astype(str) == "True"].copy()

    # --- VUS: complete-case only, untouched across the whole sweep
    # (matches Day 51's scope exactly: only the benign side is stress-tested). ---
    vus_rows = canonical[
        (canonical[GENE_COL] == "TP53") & (canonical[CLASS_COL] == "VUS")
    ].copy()
    vus_complete = vus_rows.dropna(subset=[Q2_COL, Q3_COL, Q4_COL]).copy()

    # --- Benign: TP53-only comparator, matching Day 48's actual CONFIRMED
    # setup (not the Day 49 pooled rerun). ---
    benign_rows, _del_rows = pipeline_module.select_comparator_groups(canonical, "TP53")

    if len(vus_complete) == 0 or len(benign_rows) == 0:
        sys.exit(
            f"[FATAL] Empty group(s) after filtering. VUS complete-case={len(vus_complete)}, "
            f"benign={len(benign_rows)}. Not proceeding."
        )

    # --- Joint-missingness guard, identical to Day 51's check. ---
    xor_check = benign_rows[Q3_COL].isna() ^ benign_rows[Q4_COL].isna()
    if xor_check.sum() > 0:
        sys.exit(
            f"[FATAL] {int(xor_check.sum())} benign row(s) have exactly one "
            f"of q_3/q_4 missing, contradicting the joint-missingness finding "
            f"confirmed on Day 50. Named-cause investigation required before "
            f"proceeding with a fill-sweep that assumes joint missingness."
        )

    benign_complete = benign_rows.dropna(subset=[Q2_COL, Q3_COL, Q4_COL]).copy()
    benign_missing = benign_rows[benign_rows[Q3_COL].isna()].copy()

    if len(benign_complete) + len(benign_missing) != len(benign_rows):
        sys.exit(
            f"[FATAL] Row accounting broken: complete ({len(benign_complete)}) + "
            f"missing ({len(benign_missing)}) != total benign ({len(benign_rows)}). "
            f"Not proceeding."
        )

    vus_complete["dmu"] = compute_dmu_reweighted(
        vus_complete[Q2_COL], vus_complete[Q3_COL], vus_complete[Q4_COL]
    )
    benign_complete["dmu"] = compute_dmu_reweighted(
        benign_complete[Q2_COL], benign_complete[Q3_COL], benign_complete[Q4_COL]
    )

    print(f"VUS complete-case n={len(vus_complete)} (Day 48/51 reference: 324)")
    print(f"Benign complete-case n={len(benign_complete)}, "
          f"jointly-missing n={len(benign_missing)}, total n={len(benign_rows)}")

    # --- Derive the real observed q_3/q_4 range from the data itself --
    # do NOT hardcode the forward note's approximated "0.02" floor. ---
    observed_min = float(min(benign_complete[Q3_COL].min(), benign_complete[Q4_COL].min()))
    observed_max = float(max(benign_complete[Q3_COL].max(), benign_complete[Q4_COL].max()))
    print(f"Observed q_3/q_4 range (TP53-canonical benign, complete-case): "
          f"[{observed_min:.4f}, {observed_max:.4f}]")

    fill_floor = np.floor(observed_min / FILL_STEP) * FILL_STEP  # round down to grid
    fill_range = np.round(np.arange(fill_floor, 1.0 + FILL_STEP / 2, FILL_STEP), 10)

    sweep_result = sweep_fill_values(
        vus_complete["dmu"].to_numpy(),
        benign_complete["dmu"].to_numpy(),
        benign_missing[[Q2_COL, Q3_COL, Q4_COL]],
        Q2_COL, Q3_COL, Q4_COL,
        fill_range, compute_dmu_reweighted,
    )

    sweep_result.to_csv(SWEEP_OUTPUT_CSV, index=False)
    print(f"\nWrote sweep results ({len(sweep_result)} fill values) to: {SWEEP_OUTPUT_CSV}")

    crossover, in_range = find_crossover(sweep_result)

    print("\n" + "=" * 70)
    print("TIPPING-POINT SWEEP RESULTS")
    print("=" * 70)
    print(sweep_result.to_string(index=False))
    print("=" * 70)
    if in_range:
        pct_of_range = (crossover - observed_min) / (1.0 - observed_min) * 100
        print(f"\nCROSSOVER DETECTED at fill_value = {crossover:.4f} "
              f"(interpolated between swept grid points)")
        print(f"Observed empirical range: [{observed_min:.4f}, {observed_max:.4f}]")
        print(f"Crossover position: {pct_of_range:.1f}% of the way from the "
              f"observed floor ({observed_min:.4f}) to the worst case (1.0)")
        within_observed = crossover <= observed_max
        print(f"Crossover {'FALLS WITHIN' if within_observed else 'FALLS OUTSIDE'} "
              f"the observed empirical range [{observed_min:.4f}, {observed_max:.4f}]")
    else:
        print(f"\nNO CROSSOVER across the full swept range "
              f"[{fill_range.min():.4f}, {fill_range.max():.4f}] -- "
              f"gap sign is stable across the entire plausible-to-worst-case range.")

    print(
        "\nTranscribe the verdict, unhedged, as line one of "
        "tipping_point_verdict_v1.md, citing the exact crossover fill_value "
        "(or 'none') and its position relative to the observed empirical range."
    )


if __name__ == "__main__":
    main()