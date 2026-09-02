"""
compute_t2_proxy_v1.py

Day 57 | Mutation-to-Meaning Distance

Purpose
-------
Implements the T2 (protein-function-layer) proxy selected in
t2_proxy_decision_v1.md: AlphaMissense am_pathogenicity, joined onto
the 601-row canonical TP53 VUS set (and, incidentally, any other rows
in variant_layer_features_v2.csv that carry a resolvable protein
change) by protein variant identity.

This script does NOT re-derive T2 from other terms in D(mu) -- that is
exactly the failure mode the decision doc identified in the rejected
Option A (silent redistribution of T2 weight onto T3/T4 for all 601
rows, deterministically, outside the validated scope of the
renormalize-for-1-missing rule). AlphaMissense values are pulled
verbatim from an external file; nothing here computes them from
D(mu)'s other terms.

STATUS AS OF DAY 57: SCOPED, SELF-TEST DESIGNED, NOT YET RUN AGAINST
REAL DATA. Per the Day 56->57 forward note, one diagnostic-equivalent
script per day -- Day 57 already used its budget on
compare_decile_structure_v1.py (Logic Circuits). This script is
scaffolding plus a passing synthetic self-test only. The real-data run
against actual variant_layer_features_v2.csv and the actual
AlphaMissense TP53 predictions file happens Day 58, and per the
decision doc, THAT run is what produces the coverage % -- it is
correctly absent here, not fabricated.

SCHEMA CAVEAT (read before Day 58): the two REQUIRED_COLS blocks below
are NOT yet confirmed against real files the way gate_assignments_named.tsv
was confirmed on Day 57 Block 1. AlphaMissense's public release format
(uniprot_id, protein_variant, am_pathogenicity, am_class) is documented
and stable, so that side is lower-risk. variant_layer_features_v2.csv's
actual column name for "protein change in AlphaMissense's format" is
NOT confirmed -- it may be hgvsp, protein_change, aa_change, or something
else entirely, and it may not already be in AlphaMissense's exact
"R175H"-style notation. Day 58 opens by running the schema check below
against the real file BEFORE trusting any downstream output; if it
fires, that is the named cause to fix, not a signal to loosen the
check.

Inputs (real, Day 58)
----------------------
  data/variant_layer_features_v2.csv
      must contain a variant identifier and a protein-change field
      resolvable to AlphaMissense's "<ref><pos><alt>" notation
      (e.g. "R175H") plus a uniprot_id or gene symbol to select the
      correct protein's prediction file.
  data/alphamissense_tp53_predictions.tsv
      AlphaMissense's public per-variant release, TP53 (UniProt P04637)
      subset. Documented columns: uniprot_id, protein_variant,
      am_pathogenicity, am_class.
  data/clinvar_tp53_vus_raw.tsv  (or wherever the 601-row VUS list lives
      -- confirm exact path/filename against Day 55/56 scripts before
      Day 58's run; not re-derived here)

Outputs (Day 58, not produced today)
-------------------------------------
  data/t2_proxy_scores_v1.tsv
      columns: variant_id, protein_variant, t2_proxy, am_class,
      matched (bool)
  Printed coverage report: N matched / 601 VUS rows, with the
  unmatched variant_ids listed (not just a percentage) so missing
  coverage can be inspected row-by-row rather than only as a summary
  number.

Usage
-----
    python compute_t2_proxy_v1.py --self-test   # synthetic fixture only (today)
    python compute_t2_proxy_v1.py                 # self-test, then real-data run (Day 58)
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# ---- all numeric / data imports go below this line, never above ----
import sys
import argparse
import numpy as np
import pandas as pd

VARIANT_FEATURES_PATH = "data/variant_layer_features_v2.csv"
ALPHAMISSENSE_PATH = "data/alphamissense_tp53_predictions.tsv"
VUS_LIST_PATH = "data/clinvar_tp53_vus_raw.tsv"  # CONFIRM exact filename before Day 58 run

TP53_UNIPROT_ID = "P04637"

# NOT YET CONFIRMED against real variant_layer_features_v2.csv -- this is
# the column name this script ASSUMES holds a protein change already in
# AlphaMissense's "<ref><pos><alt>" notation (e.g. "R175H"). If the real
# column is named differently, or holds a different notation (e.g. HGVSp
# three-letter "p.Arg175His"), the schema check below fires and names
# the actual columns present -- do not silently guess a mapping.
REQUIRED_VARIANT_COLS = {"variant_id", "protein_variant", "uniprot_id"}

# AlphaMissense's documented public release schema -- lower-risk, but
# still checked explicitly rather than assumed, per project convention.
REQUIRED_AM_COLS = {"uniprot_id", "protein_variant", "am_pathogenicity", "am_class"}

REQUIRED_VUS_COLS = {"variant_id"}

OUT_PATH = "data/t2_proxy_scores_v1.tsv"


def _check_schema(df: pd.DataFrame, expected: set, source_label: str) -> None:
    actual = set(df.columns)
    if not expected.issubset(actual):
        sys.exit(
            f"SCHEMA MISMATCH in {source_label}\n"
            f"  expected (subset of): {sorted(expected)}\n"
            f"  actual columns:       {sorted(actual)}\n"
            f"This is the named cause to fix before any downstream code runs. "
            f"Do not remap columns by guessing -- confirm the real schema and "
            f"update REQUIRED_*_COLS / the join key explicitly."
        )


def compute_t2_proxy(variant_df: pd.DataFrame, am_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join variant_df onto am_df by (uniprot_id, protein_variant).
    T2 proxy value is am_pathogenicity verbatim -- no transformation,
    no rescaling, no derivation from other D(mu) terms.

    Rows with no match get t2_proxy = NaN and matched = False. This
    function does NOT drop unmatched rows and does NOT impute a
    placeholder value for them -- silently filling missing coverage
    with a default would be the same category of error the decision
    doc rejected Option A for (fabricating a T2-layer value from
    something other than an independent T2-layer measurement).
    """
    _check_schema(variant_df, REQUIRED_VARIANT_COLS, "variant_df (in compute_t2_proxy)")
    _check_schema(am_df, REQUIRED_AM_COLS, "am_df (in compute_t2_proxy)")

    am_slim = am_df[["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"]].drop_duplicates(
        subset=["uniprot_id", "protein_variant"]
    )

    merged = variant_df.merge(
        am_slim,
        on=["uniprot_id", "protein_variant"],
        how="left",
        indicator=True,
    )
    merged["t2_proxy"] = merged["am_pathogenicity"]
    merged["matched"] = merged["_merge"] == "both"
    merged = merged.drop(columns=["_merge", "am_pathogenicity"])

    return merged[["variant_id", "protein_variant", "t2_proxy", "am_class", "matched"]]


def synthetic_self_test() -> None:
    """
    Hand-derivable fixture: 6 fake variants, 4 with a matching
    AlphaMissense row (known am_pathogenicity values, copied verbatim
    into expected t2_proxy) and 2 deliberately unmatched (one with a
    protein_variant string that doesn't exist in the AM table, one with
    a uniprot_id that doesn't match TP53's -- e.g. a different gene
    accidentally present in the input). Expected values are the exact
    am_pathogenicity numbers written into the fixture, not statistically
    derived -- this tests join correctness, not the AlphaMissense model
    itself.
    """
    variant_df = pd.DataFrame({
        "variant_id": ["v1", "v2", "v3", "v4", "v5_unmatched_variant", "v6_wrong_gene"],
        "protein_variant": ["R175H", "R248Q", "G245S", "Y220C", "Z999Z", "R175H"],
        "uniprot_id": ["P04637", "P04637", "P04637", "P04637", "P04637", "P38398"],  # v6 is BRCA1's uniprot_id, not TP53's
    })

    am_df = pd.DataFrame({
        "uniprot_id": ["P04637", "P04637", "P04637", "P04637", "P04637"],
        "protein_variant": ["R175H", "R248Q", "G245S", "Y220C", "C176F"],
        "am_pathogenicity": [0.9912, 0.9845, 0.8734, 0.9203, 0.7711],
        "am_class": ["likely_pathogenic", "likely_pathogenic", "likely_pathogenic", "likely_pathogenic", "ambiguous"],
    })

    expected_t2 = {
        "v1": 0.9912,
        "v2": 0.9845,
        "v3": 0.8734,
        "v4": 0.9203,
        "v5_unmatched_variant": None,  # protein_variant "Z999Z" not in am_df
        "v6_wrong_gene": None,          # uniprot_id P38398 not in am_df (TP53-only table)
    }
    expected_matched = {
        "v1": True, "v2": True, "v3": True, "v4": True,
        "v5_unmatched_variant": False, "v6_wrong_gene": False,
    }

    result = compute_t2_proxy(variant_df, am_df)

    if len(result) != len(variant_df):
        print(f"[SELF-TEST FAIL] compute_t2_proxy returned {len(result)} rows, expected {len(variant_df)} (row count must be preserved, unmatched rows kept with NaN, not dropped).")
        sys.exit(1)

    for vid, exp_val in expected_t2.items():
        row = result.loc[result["variant_id"] == vid]
        if len(row) != 1:
            print(f"[SELF-TEST FAIL] variant_id {vid} appears {len(row)} times in result, expected exactly 1.")
            sys.exit(1)
        actual_val = row["t2_proxy"].values[0]
        actual_matched = bool(row["matched"].values[0])

        if exp_val is None:
            if not pd.isna(actual_val):
                print(f"[SELF-TEST FAIL] {vid}: expected NaN (unmatched), got t2_proxy={actual_val}.")
                sys.exit(1)
        else:
            if pd.isna(actual_val) or abs(actual_val - exp_val) > 1e-9:
                print(f"[SELF-TEST FAIL] {vid}: expected t2_proxy={exp_val}, got {actual_val}.")
                sys.exit(1)

        if actual_matched != expected_matched[vid]:
            print(f"[SELF-TEST FAIL] {vid}: expected matched={expected_matched[vid]}, got {actual_matched}.")
            sys.exit(1)

    # Coverage reporting check: with 4/6 matched, coverage must report
    # exactly 66.666...% and must list both unmatched variant_ids by
    # name, not just the count -- the decision doc requires unmatched
    # coverage to be inspectable, not just summarized.
    n_matched = result["matched"].sum()
    n_total = len(result)
    coverage_pct = 100.0 * n_matched / n_total
    unmatched_ids = sorted(result.loc[~result["matched"], "variant_id"].tolist())

    if n_matched != 4:
        print(f"[SELF-TEST FAIL] expected 4 matched rows, got {n_matched}.")
        sys.exit(1)
    if unmatched_ids != ["v5_unmatched_variant", "v6_wrong_gene"]:
        print(f"[SELF-TEST FAIL] expected unmatched=['v5_unmatched_variant', 'v6_wrong_gene'], got {unmatched_ids}.")
        sys.exit(1)

    print(f"[SELF-TEST] coverage: {n_matched}/{n_total} = {coverage_pct:.2f}%")
    print(f"[SELF-TEST] unmatched variant_ids: {unmatched_ids}")

    # Also confirm the function does not mutate its inputs -- catches a
    # class of bug where a later real-data run silently corrupts the
    # in-memory am_df across repeated calls.
    if list(am_df.columns) != ["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"]:
        print("[SELF-TEST FAIL] am_df was mutated in place by compute_t2_proxy -- fix to operate on copies.")
        sys.exit(1)

    print("[SELF-TEST PASS] join correctness confirmed on 4 matched + 2 deliberately-unmatched fixture rows; coverage reporting confirmed exact.")


def run_real_data() -> None:
    sys.exit(
        "NOT YET SCOPED FOR EXECUTION.\n"
        "Per the Day 56->57 forward note, Day 57 is scoping + synthetic "
        "self-test only. Real-data execution (loading "
        f"{VARIANT_FEATURES_PATH}, {ALPHAMISSENSE_PATH}, and "
        f"{VUS_LIST_PATH}, running the schema checks against REAL columns, "
        "computing coverage against the 601 VUS rows, and writing "
        f"{OUT_PATH}) is Day 58's task, gated on confirming the real "
        "variant_layer_features_v2.csv schema first -- see the SCHEMA "
        "CAVEAT in this file's module docstring."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                         help="Run only the synthetic self-test and exit.")
    args = parser.parse_args()

    print("Running synthetic_self_test() ...")
    synthetic_self_test()
    print("Self-test passed.\n")

    if args.self_test:
        return

    run_real_data()


if __name__ == "__main__":
    main()