"""
check_t2_t3_polarity.py

Day 38 — Block 2: Test whether the T2/T3 backward-polarity result is
explained by Giacomelli 2018's per-arm sign asymmetry.

IMPORTANT CAVEAT BEFORE RUNNING THIS:
The arm-letter mapping (-a/-b/-c -> WT+nutlin3 / NULL+nutlin3 / NULL+etoposide)
in the extraction doc is flagged UNRESOLVED — it was sourced from a
third-party keyword mirror, not confirmed directly on mavedb.org. This
script tests the sign-asymmetry HYPOTHESIS using that mapping, but the
result is conditional on that mapping being correct. Do not treat a
clean result here as closing the arm-letter question — that stays open
per the extraction doc until someone opens the mavedb.org score-set
pages directly and confirms the treatment condition in the abstract text.

This script diagnoses only. No formula changes, no reweighting.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import glob
import pandas as pd
import numpy as np

RESULTS_CSV = "tp53_transition_decomposition_results.csv"
REPORT_PATH = "t2_t3_polarity_check.txt"

report_lines = []

def log(line=""):
    print(line)
    report_lines.append(str(line))


# ----------------------------------------------------------------
# STEP 1 — Load transition decomposition results
# ----------------------------------------------------------------
log("=" * 70)
log("STEP 1: Load tp53_transition_decomposition_results.csv")
log("=" * 70)

if not os.path.exists(RESULTS_CSV):
    log(f"ERROR: {RESULTS_CSV} not found in {os.getcwd()}. Update path and rerun.")
    df = None
else:
    df = pd.read_csv(RESULTS_CSV)
    log(f"Rows: {len(df)}")
    log(f"Columns: {list(df.columns)}")
    if "function_class" not in df.columns:
        log("WARNING: 'function_class' column not found — check exact column name "
            "(e.g. 'label', 'pathogenicity_class') and adjust script.")

if df is not None and "function_class" in df.columns:
    log("\nfunction_class value counts:")
    log(df["function_class"].value_counts())

    log("\nq_2 / q_3 by function_class (baseline — as currently computed):")
    log(df.groupby("function_class")[["q_2", "q_3"]].describe())

    log("\nMean q_2 / q_3 by function_class:")
    means = df.groupby("function_class")[["q_2", "q_3"]].mean()
    log(means)

    # Naive expectation: deleterious mean > benign mean, for a metric
    # meant to increase with damage. Flag if inverted.
    if {"deleterious", "benign"}.issubset(set(df["function_class"].unique())):
        for col in ["q_2", "q_3"]:
            del_mean = means.loc["deleterious", col]
            ben_mean = means.loc["benign", col]
            direction = "CORRECT (del > ben)" if del_mean > ben_mean else "BACKWARD (del < ben)"
            log(f"{col}: deleterious mean={del_mean:.4f}, benign mean={ben_mean:.4f} -> {direction}")
    else:
        log("NOTE: function_class values don't match expected 'deleterious'/'benign' "
            "labels exactly — check actual category names above and adjust logic.")


# ----------------------------------------------------------------
# STEP 2 — Locate raw per-arm MaveDB score files
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 2: Locate raw MaveDB TP53 arm files")
log("=" * 70)

arm_files = sorted(glob.glob("*mavedb_00000068*"))
log(f"Files matching 'mavedb_00000068': {arm_files}")

if not arm_files:
    log("WARNING: No raw arm files found by glob pattern. If the raw MaveDB "
        "files live elsewhere, update the glob pattern above. Without these, "
        "Step 3's per-arm hypothesis test cannot run against real data — "
        "only the current q_2/q_3 columns can be inspected (Step 1).")


# ----------------------------------------------------------------
# STEP 3 — Test the per-arm sign-asymmetry hypothesis
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 3: Test per-arm sign hypothesis from Giacomelli extraction")
log("=" * 70)
log("Hypothesis (per sign_convention_extraction doc, arm mapping UNCONFIRMED "
    "on mavedb.org — treat conditionally):")
log("  -a (WT+nutlin3):   high score = damaging (dominant-negative)")
log("  -b (NULL+nutlin3): high score = damaging (loss-of-function)")
log("  -c (NULL+etoposide): high score = benign (protective/WT-like)")
log("")
log("If q_2/q_3 currently treat all three arms with the SAME sign "
    "(e.g. 'high score = benign' uniformly, matching naive/Kato-style "
    "intuition), then -a and -b contributions would be inverted while "
    "-c would be correctly oriented. This would produce exactly the "
    "backward group-mean pattern seen in Step 1.")

arm_suffix_map = {"-a": "WT+nutlin3 (high=damaging)",
                   "-b": "NULL+nutlin3 (high=damaging)",
                   "-c": "NULL+etoposide (high=benign)"}

for fpath in arm_files:
    arm_key = next((k for k in arm_suffix_map if k in fpath), None)
    log(f"\n--- {fpath} (arm: {arm_suffix_map.get(arm_key, 'UNIDENTIFIED — check filename')}) ---")
    try:
        raw = pd.read_csv(fpath)
        score_col = next((c for c in raw.columns if "score" in c.lower()
                           and "rna" not in c.lower()), None)
        if score_col is None:
            log(f"  Could not identify a 'score' column. Columns: {list(raw.columns)}")
            continue
        log(f"  Score column used: {score_col}")
        log(f"  {raw[score_col].describe()}")

        # If this file can be joined back to function_class via variant_id,
        # check within-arm directionality directly.
        id_col = next((c for c in raw.columns if "variant" in c.lower()
                       or "hgvs" in c.lower()), None)
        if id_col and df is not None and "variant_id" in df.columns:
            merged = df.merge(raw[[id_col, score_col]],
                               left_on="variant_id", right_on=id_col, how="inner")
            if len(merged) > 0 and "function_class" in merged.columns:
                arm_means = merged.groupby("function_class")[score_col].mean()
                log(f"  Raw {score_col} by function_class (this arm only):")
                log(f"  {arm_means}")
    except Exception as e:
        log(f"  Could not process {fpath}: {e}")


# ----------------------------------------------------------------
# STEP 4 — Verdict scaffold (fill in manually)
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 4: Verdict scaffold — complete by hand in sign_convention_audit_v1.md")
log("=" * 70)
log("[ ] q_2/q_3 code applies a single uniform sign across all three MaveDB "
    "arms (-a/-b/-c) rather than per-arm correction -> CONFIRMED CAUSE")
log("[ ] q_2/q_3 code already applies per-arm correction correctly -> "
    "backward result has a DIFFERENT cause, remains open for Day 39")
log("[ ] Raw per-arm files unavailable / arm identity unconfirmed -> "
    "cannot confirm cause today, carries forward")
log("")
log("REMINDER: the -a/-b/-c arm-letter mapping itself is UNRESOLVED per the "
    "extraction doc (sourced from a third-party keyword mirror, not "
    "mavedb.org directly). Any verdict here is conditional on that mapping "
    "until confirmed on the actual MaveDB score-set pages.")


# ----------------------------------------------------------------
# Write report
# ----------------------------------------------------------------
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nReport written to {REPORT_PATH}")