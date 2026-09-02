"""
inspect_q2_degeneracy_v1.py

Day 54, follow-on to Block 1 once variant_layer_features_v2.csv was
uploaded. DIAGNOSTIC ONLY -- reproduces the q_2/consequence degeneracy
finding in arm_b_sign_diagnosis_v2.md from the file itself, so the numbers
in that doc are checked-in and rerunnable rather than only quoted.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import pandas as pd

INPUT_PATH = "data/variant_layer_features_v2.csv"
REQUIRED_COLS = ["variant_id", "gene", "condition", "is_canonical_source",
                  "source_file", "consequence", "raw_score", "q_2", "function_class"]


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


def main():
    df = load_and_validate(INPUT_PATH, REQUIRED_COLS)

    print("=" * 70)
    print("q_2 vs consequence -- global crosstab (all source files)")
    print("=" * 70)
    ct = pd.crosstab(df["consequence"], df["q_2"])
    print(ct)

    per_cons_nunique = df.groupby("consequence")["q_2"].nunique()
    print()
    print("Distinct q_2 values per consequence category:")
    print(per_cons_nunique)

    n_missense = (df["consequence"] == "missense").sum()
    missense_at_003 = ((df["consequence"] == "missense") & (df["q_2"] == 0.03)).sum()
    assert missense_at_003 == n_missense, (
        f"FATAL: expected ALL {n_missense} missense rows at q_2=0.03, "
        f"found {missense_at_003}. Degeneracy claim not reproduced -- "
        f"do not reuse the v2 diagnosis doc's numbers without re-checking."
    )

    print()
    print(f"CONFIRMED: all {n_missense} missense rows have q_2 == 0.03 exactly. "
          f"q_2 carries zero within-class variance for the missense category, "
          f"which is the large majority of every function_class group in this file.")

    print()
    print("=" * 70)
    print("Missense share of each function_class group (arm-b, TP53_68b only)")
    print("=" * 70)
    b = df[df["source_file"] == "TP53_68b"]
    for cls in ["benign", "deleterious", "intermediate"]:
        grp = b[b["function_class"] == cls]
        n_total = len(grp)
        n_miss = (grp["consequence"] == "missense").sum()
        print(f"{cls:<14} n={n_total:<6} missense={n_miss:<6} "
              f"({100 * n_miss / n_total:.1f}%)")

    vus = df[df["source_file"] == "clinvar_tp53_vus_raw"]
    n_vus = len(vus)
    n_vus_at_003 = (vus["q_2"] == 0.03).sum()
    print(f"{'VUS (ClinVar)':<14} n={n_vus:<6} q_2==0.03: {n_vus_at_003} "
          f"({100 * n_vus_at_003 / n_vus:.1f}%)")


if __name__ == "__main__":
    main()