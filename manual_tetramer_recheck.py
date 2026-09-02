"""
manual_tetramer_recheck.py

Standalone recomputation of the tetramer-subset sign check, bypassing
recompute_dmu_tetramer_subset.py's file resolution entirely, since that
script's output has repeatedly matched stale (pre-fix) numbers that are
mathematically impossible from the confirmed-fresh input files.

This script hardcodes the two required input filenames, reads them from
the SAME folder it itself is run from (no --data-dir, no defaulting to
script location, no ambiguity), and writes its own output to a NEW
filename that cannot collide with any existing tetramer_subset_sign_check
file anywhere on disk.

Run this from inside the real project folder:
    cd "C:\\Users\\jamoo\\Downloads\\MUTATION TO MEANING"
    python manual_tetramer_recheck.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path.cwd()  # deliberately cwd, not __file__ -- you must run this FROM the project folder

VARIANT_SUBSET_FILE = HERE / "tp53_tetramer_variant_subset.csv"
STRUCTURAL_FEATURES_FILE = HERE / "tp53_tetramer_structural_features.csv"
OUTPUT_FILE = HERE / "tetramer_subset_sign_check_MANUAL_v1.md"

O_MAX = 50.0
Q_COLS = ["q_1", "q_2", "q_3", "q_4"]


def s_i(q):
    if pd.isna(q):
        return np.nan
    q = min(max(q, 0.0), 1.0)
    return np.log(1 + (O_MAX - 1) * q)


def aggregate_distance(row):
    s_vals = {c: s_i(row[c]) for c in Q_COLS}
    n_missing = sum(pd.isna(v) for v in s_vals.values())
    if n_missing >= 2:
        return np.nan
    available = {c: v for c, v in s_vals.items() if pd.notna(v)}
    if n_missing == 0:
        return sum(available.values())
    avg = sum(available.values()) / len(available)
    return avg * len(Q_COLS)


def main():
    print(f"Reading from: {HERE}\n")

    if not VARIANT_SUBSET_FILE.exists():
        print(f"STOP: {VARIANT_SUBSET_FILE.name} not found in {HERE}.")
        print("You must run this script from inside the real project folder.")
        sys.exit(1)
    if not STRUCTURAL_FEATURES_FILE.exists():
        print(f"STOP: {STRUCTURAL_FEATURES_FILE.name} not found in {HERE}.")
        sys.exit(1)

    variants = pd.read_csv(VARIANT_SUBSET_FILE)
    structural = pd.read_csv(STRUCTURAL_FEATURES_FILE)

    print(f"Loaded {VARIANT_SUBSET_FILE.name}: {len(variants)} rows")
    print(f"  function_class counts in this file:")
    print(variants["function_class"].value_counts(dropna=False).to_string())
    print()
    print(f"Loaded {STRUCTURAL_FEATURES_FILE.name}: {len(structural)} rows")
    print()

    # Overwrite q_3/q_4 from the 1OLG structural file, keyed on position --
    # same logic as recompute_dmu_tetramer_subset.py, reimplemented here
    # directly so there is no dependency on that script's import chain.
    struct_lookup = structural.set_index("canonical_position")[["q_3", "q_4"]]
    merged = variants.drop(columns=["q_3", "q_4"]).merge(
        struct_lookup, left_on="position", right_index=True, how="left"
    )

    merged["distance_score"] = merged.apply(aggregate_distance, axis=1)

    scoreable = merged.dropna(subset=["distance_score"])
    deleterious = scoreable.loc[scoreable["function_class"] == "deleterious", "distance_score"]
    benign = scoreable.loc[scoreable["function_class"] == "benign", "distance_score"]

    n_del, n_ben = len(deleterious), len(benign)
    mean_del = deleterious.mean() if n_del else float("nan")
    mean_ben = benign.mean() if n_ben else float("nan")

    print(f"n_deleterious (with valid distance_score): {n_del}")
    print(f"n_benign (with valid distance_score): {n_ben}")
    print(f"mean_deleterious: {mean_del:.4f}" if n_del else "mean_deleterious: n/a")
    print(f"mean_benign: {mean_ben:.4f}" if n_ben else "mean_benign: n/a")

    if n_del >= 3 and n_ben >= 3:
        u_stat, u_p = stats.mannwhitneyu(deleterious, benign, alternative="greater")
        t_stat, t_p = stats.ttest_ind(deleterious, benign, equal_var=False)
        direction_correct = mean_del > mean_ben
        print(f"Mann-Whitney U p-value: {u_p:.4g}")
        print(f"Welch's t-test p-value: {t_p:.4g}")
        print(f"Direction correct (deleterious > benign): {direction_correct}")

        verdict = "CORRECT-DIRECTION SEPARATION" if direction_correct else "FAIL REPLICATED"
        md = f"""# Tetramer Subset Sign-Convention Check -- MANUAL RECOMPUTATION

**Source files (confirmed read from {HERE}):**
- {VARIANT_SUBSET_FILE.name}
- {STRUCTURAL_FEATURES_FILE.name}

**n deleterious:** {n_del}
**n benign:** {n_ben}
**Mean D(mu), deleterious:** {mean_del:.4f}
**Mean D(mu), benign:** {mean_ben:.4f}
**Mann-Whitney U p-value:** {u_p:.4g}
**Welch's t-test p-value:** {t_p:.4g}

**VERDICT: {verdict}.**
"""
    else:
        md = f"""# Tetramer Subset Sign-Convention Check -- MANUAL RECOMPUTATION

**n deleterious:** {n_del}
**n benign:** {n_ben}

**VERDICT: UNDERPOWERED.** Fewer than 3 variants in one group -- no test run.
"""
        print("UNDERPOWERED -- fewer than 3 variants in one group.")

    OUTPUT_FILE.write_text(md)
    print(f"\nWritten to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()