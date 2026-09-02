"""
diagnose_vus_count_mismatch_v1.py

READ-ONLY diagnostic. Changes nothing. Writes nothing except stdout.

Purpose:
    Name the exact cause of the 601-vs-324 TP53 canonical VUS count mismatch
    (open item carried from Day 48) at the specific filtering step, using the
    real INPUT_PATH / column constants reused from compute_reweighted_dmu_v2.py
    via importlib -- not re-declared, so there is no risk of this diagnostic
    drifting out of sync with the real schema.

    This traces ONLY the filter chain inside compute_reweighted_dmu_v2.py
    itself (raw file -> canonical filter -> TP53 filter -> VUS filter ->
    missingness filter). It does NOT reach further upstream into whatever
    pipeline originally produced variant_layer_features_v2.csv -- if the
    count discrepancy turns out NOT to be fully explained by this chain,
    that is itself the finding, not a reason to guess further upstream.

    SECOND CHECK (not originally scoped, added because the real run's own
    printed output made it necessary): the locked missing-data policy is
    "flag-as-undefined for 2+ missing transitions, renormalize permitted for
    exactly 1, zero-fill rejected." compute_reweighted_dmu_v2.py's dropna()
    drops a row if ANY of q_2/q_3/q_4 is missing -- it does not distinguish
    exactly-1-missing (should be renormalized, i.e. kept) from 2+-missing
    (should be flagged-undefined, i.e. excluded). This diagnostic classifies
    the dropped rows by exact missingness count so that distinction can be
    checked against real data, not assumed.

Per project rules: this is the ONE diagnostic. It identifies the cause. It
does not fix anything. The fix (if the renormalize-for-exactly-1 policy
mismatch is confirmed) is scheduled for a future day, not done here.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import importlib.util
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
SOURCE_SCRIPT_PATH = "compute_reweighted_dmu_v2.py"  # reused for column constants + INPUT_PATH + load_and_validate
SOURCE_MODULE_ALIAS = "dmu_v2_for_diagnostic"

# The two counts from the open item, stated up front so the script's own
# output can be compared against them explicitly rather than eyeballed.
CLAIMED_COUNT_HIGH = 601  # cited in Day 48 forward note / vus_verdict_reweighted_v1.md
CLAIMED_COUNT_LOW = 324   # printed by compute_reweighted_dmu_v2.py's real run just now


def fatal(msg: str) -> None:
    print("\n" + "=" * 70)
    print("FATAL:", msg)
    print("=" * 70)
    sys.exit(1)


def load_source_module(script_path: str, module_alias: str):
    if not os.path.isfile(script_path):
        fatal(f"'{script_path}' not found (cwd: {os.getcwd()}). Run this diagnostic from the "
              f"same directory as compute_reweighted_dmu_v2.py.")
    spec = importlib.util.spec_from_file_location(module_alias, script_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except SystemExit:
        fatal(f"'{script_path}' called sys.exit() during import -- check its own error output above.")
    except Exception as e:
        fatal(f"'{script_path}' failed to import cleanly.\nUnderlying error: {type(e).__name__}: {e}")

    required = ["GENE_COL", "CANONICAL_COL", "CLASS_COL", "Q2_COL", "Q3_COL", "Q4_COL",
                "INPUT_PATH", "REQUIRED_COLS", "load_and_validate"]
    missing = [n for n in required if not hasattr(module, n)]
    if missing:
        fatal(f"'{script_path}' is missing expected attribute(s): {missing}. "
              f"Cannot reuse its schema constants -- update this diagnostic if the source "
              f"script has been refactored since Block 3.")
    return module


def main():
    src = load_source_module(SOURCE_SCRIPT_PATH, SOURCE_MODULE_ALIAS)

    print("=" * 70)
    print("VUS COUNT MISMATCH DIAGNOSTIC -- read-only, changes nothing")
    print("=" * 70)
    print(f"Reusing schema from: {SOURCE_SCRIPT_PATH}")
    print(f"Input file: {src.INPUT_PATH}\n")

    df = src.load_and_validate(src.INPUT_PATH, src.REQUIRED_COLS)
    n_raw = len(df)
    print(f"STEP 0 -- raw rows in {src.INPUT_PATH}: {n_raw}")

    canonical = df[df[src.CANONICAL_COL].astype(str) == "True"]
    n_canonical = len(canonical)
    print(f"STEP 1 -- after canonical filter (is_canonical_source=='True'): {n_canonical}")

    tp53 = canonical[canonical[src.GENE_COL] == "TP53"]
    n_tp53 = len(tp53)
    print(f"STEP 2 -- after gene=='TP53' filter: {n_tp53}")

    vus = tp53[tp53[src.CLASS_COL] == "VUS"]
    n_vus_before_missingness = len(vus)
    print(f"STEP 3 -- after function_class=='VUS' filter: {n_vus_before_missingness}")

    # Classify by exact missingness count among q_2/q_3/q_4, per the locked
    # missing-data policy's distinction (exactly-1 = renormalize/keep,
    # 2+ = flag-as-undefined/exclude). Do NOT collapse this into a single
    # dropna call here -- the whole point is to see the breakdown.
    missing_mask = vus[[src.Q2_COL, src.Q3_COL, src.Q4_COL]].isna()
    n_missing_per_row = missing_mask.sum(axis=1)

    n_zero_missing = int((n_missing_per_row == 0).sum())
    n_exactly_one_missing = int((n_missing_per_row == 1).sum())
    n_two_or_more_missing = int((n_missing_per_row >= 2).sum())

    print(f"\nSTEP 4 -- missingness breakdown among q_2/q_3/q_4, within the "
          f"{n_vus_before_missingness} TP53 canonical VUS rows:")
    print(f"    0 missing (fully scoreable as-is):        {n_zero_missing}")
    print(f"    exactly 1 missing (should be RENORMALIZED under locked policy): {n_exactly_one_missing}")
    print(f"    2+ missing (should be FLAGGED-UNDEFINED/excluded under locked policy): {n_two_or_more_missing}")
    assert n_zero_missing + n_exactly_one_missing + n_two_or_more_missing == n_vus_before_missingness, \
        "FATAL: missingness breakdown does not sum to total VUS count -- classification logic bug, investigate before trusting anything below."

    print(f"\nSTEP 5 -- what compute_reweighted_dmu_v2.py's dropna(subset=[q_2,q_3,q_4]) "
          f"ACTUALLY keeps: only 0-missing rows -> {n_zero_missing}")
    print(f"    (dropna drops a row if ANY of q_2/q_3/q_4 is missing -- exactly-1-missing "
          f"rows are dropped, not renormalized, regardless of the locked policy.)")

    print("\n" + "=" * 70)
    print("COMPARISON AGAINST CITED COUNTS")
    print("=" * 70)
    print(f"Cited high count (601): raw pre-missingness-filter TP53 canonical VUS = {n_vus_before_missingness}")
    if n_vus_before_missingness == CLAIMED_COUNT_HIGH:
        print(f"    MATCH: 601 == the raw count before any missingness filtering is applied.")
    else:
        print(f"    NO MATCH: raw count here is {n_vus_before_missingness}, not {CLAIMED_COUNT_HIGH}. "
              f"601 does NOT come from this file's raw TP53-canonical-VUS filter alone -- "
              f"do not assume the match without checking where 601 actually originated "
              f"(a different day's script or a different intermediate file).")

    print(f"\nCited low count (324): rows surviving the current blanket dropna = {n_zero_missing}")
    if n_zero_missing == CLAIMED_COUNT_LOW:
        print(f"    MATCH: 324 == rows with zero missing values among q_2/q_3/q_4.")
    else:
        print(f"    NO MATCH: 0-missing count here is {n_zero_missing}, not {CLAIMED_COUNT_LOW}. "
              f"Do not assume this explains the 324 figure without checking further.")

    print("\n" + "=" * 70)
    print("POLICY-COMPLIANCE CHECK (secondary finding, not originally scoped)")
    print("=" * 70)
    if n_exactly_one_missing > 0:
        correct_count_under_policy = n_zero_missing + n_exactly_one_missing
        print(f"{n_exactly_one_missing} VUS row(s) have exactly 1 missing transition and are "
              f"currently being EXCLUDED by the blanket dropna, but the locked missing-data "
              f"policy requires these to be RENORMALIZED (kept), not excluded.")
        print(f"If renormalization were implemented correctly, the VUS count would be "
              f"{n_zero_missing} + {n_exactly_one_missing} = {correct_count_under_policy}, "
              f"not {n_zero_missing}.")
        print(f"NEITHER 601 nor 324 is 'correct' under the locked policy as currently coded: "
              f"324 under-counts (wrongly excludes exactly-1-missing rows); 601 over-counts "
              f"(includes 2+-missing rows that should be flagged-undefined).")
    else:
        print(f"Zero VUS rows have exactly 1 missing transition -- the renormalize-vs-exclude "
              f"distinction does not actually affect this dataset. The blanket dropna's "
              f"behavior happens to coincide with the locked policy here, even though it is "
              f"not implemented as a distinct renormalize path.")

    print("\n" + "=" * 70)
    print("DO NOT FIX HERE. Write the named cause into open_items_tracker_v1.md by hand "
          "and schedule the renormalization fix (if needed) for a future day.")
    print("=" * 70)


if __name__ == "__main__":
    main()