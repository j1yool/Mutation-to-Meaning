"""
logistic_regression_reweight_v1.py

Day 47, Block 4, Branch A — Mutation-to-Meaning.
Runs ONLY if pooled_class_count_check_v1.py's reweighting_decision_v1.md
verdict includes at least one REWEIGHT_ATTEMPTABLE transition (never T1,
per locked degenerate-constant exclusion).

Reads which transitions are attemptable directly from
pooled_class_counts_v1.csv (Block 3 output) rather than hardcoding a
transition list -- avoids the same guess-the-schema mistake made earlier
today.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_FILE = Path("variant_layer_features_v1.csv")
COUNTS_FILE = Path("pooled_class_counts_v1.csv")
OUT_COEF = Path("reweighted_coefficients_v1.csv")

FLOOR = 30
KNOWN_DEGENERATE_TRANSITION = "T1"


def fatal(msg: str) -> None:
    print("\n" + "=" * 70)
    print("FATAL:", msg)
    print("=" * 70)
    sys.exit(1)


def synthetic_self_test() -> None:
    print("Running synthetic self-test: perfectly separable synthetic data, "
          "confirming logistic regression recovers correct coefficient sign...")
    rng = np.random.default_rng(42)
    n = 200
    # Class 0 centered low, class 1 centered high -- clearly separable
    x0 = rng.normal(loc=-2, scale=0.5, size=n // 2)
    x1 = rng.normal(loc=2, scale=0.5, size=n // 2)
    X = np.concatenate([x0, x1]).reshape(-1, 1)
    y = np.array([0] * (n // 2) + [1] * (n // 2))

    model = LogisticRegression(solver="liblinear")
    model.fit(X, y)
    coef = model.coef_[0][0]

    assert coef > 0, (
        f"Self-test FAILED: expected a positive coefficient (higher X -> class 1), "
        f"got {coef}. Logistic regression fit is not behaving as expected."
    )
    assert abs(coef) > 1.0, (
        f"Self-test FAILED: coefficient magnitude ({coef}) is implausibly small "
        f"for this clearly-separable synthetic data."
    )
    print(f"Synthetic self-test PASSED: recovered coefficient = {coef:.3f} "
          f"(correct sign, plausible magnitude).\n")


def main():
    synthetic_self_test()

    for f in (DATA_FILE, COUNTS_FILE):
        if not f.exists():
            fatal(f"{f} not found. Run pooled_class_count_check_v1.py (Block 3) first.")

    counts = pd.read_csv(COUNTS_FILE, index_col=0)
    print(f"Loaded {COUNTS_FILE}:\n{counts.to_string()}")

    attemptable = [
        t for t in counts.index
        if t != KNOWN_DEGENERATE_TRANSITION and counts.loc[t].min() >= FLOOR
    ]
    if not attemptable:
        fatal("No transition qualifies as REWEIGHT_ATTEMPTABLE per pooled_class_counts_v1.csv. "
              "This script should not be running -- Block 4 should have taken Branch B instead. "
              "Stopping rather than fabricating a fit on insufficient data.")

    print(f"Attemptable transitions (from Block 3 output): {attemptable}")

    df = pd.read_csv(DATA_FILE)
    class_col = next((c for c in ("function_class", "functional_class", "class", "label")
                       if c in df.columns), None)
    if class_col is None:
        fatal(f"No function_class-like column found in {DATA_FILE}. Columns: {list(df.columns)}")

    binary_mask = df[class_col].isin(["benign", "deleterious"])
    df_binary = df[binary_mask].copy()
    df_binary["y"] = (df_binary[class_col] == "deleterious").astype(int)
    print(f"\nUsing benign (y=0) vs deleterious (y=1) for fit: {len(df_binary)} rows "
          f"({(df_binary['y']==0).sum()} benign, {(df_binary['y']==1).sum()} deleterious).")

    results = []
    for transition in attemptable:
        col = None
        for cand in (transition.lower(), f"q_{transition[1]}", f"q{transition[1]}", transition,
                     f"{transition}_score", f"q{transition[1]}_score", f"q_{transition[1]}_score"):
            if cand in df_binary.columns:
                col = cand
                break
        if col is None:
            print(f"WARNING: could not re-identify column for {transition} in {DATA_FILE} "
                  f"(columns: {list(df_binary.columns)}). Skipping this transition.")
            continue

        sub = df_binary[[col, "y"]].dropna()
        if len(sub) < FLOOR * 2:
            print(f"WARNING: {transition} has only {len(sub)} non-missing rows after dropna "
                  f"in this binary (benign/deleterious) subset -- below floor. Skipping.")
            continue

        X = sub[[col]].values
        y = sub["y"].values
        model = LogisticRegression(solver="liblinear")
        model.fit(X, y)

        # Bootstrap standard error (simple, dependency-free)
        rng = np.random.default_rng(0)
        boot_coefs = []
        for _ in range(200):
            idx = rng.integers(0, len(sub), len(sub))
            Xb, yb = X[idx], y[idx]
            if len(np.unique(yb)) < 2:
                continue
            m = LogisticRegression(solver="liblinear")
            m.fit(Xb, yb)
            boot_coefs.append(m.coef_[0][0])
        se = float(np.std(boot_coefs)) if boot_coefs else float("nan")

        results.append({
            "transition": transition,
            "coefficient": model.coef_[0][0],
            "standard_error": se,
            "n_benign": int((y == 0).sum()),
            "n_deleterious": int((y == 1).sum()),
        })
        print(f"{transition}: coef={model.coef_[0][0]:.4f}, SE={se:.4f}, "
              f"n_benign={int((y==0).sum())}, n_deleterious={int((y==1).sum())}")

    if not results:
        fatal("No transition could be fit (all skipped due to column-identification "
              "failure or insufficient rows after dropna). Report the actual "
              f"{DATA_FILE} columns for a one-pass correction.")

    pd.DataFrame(results).to_csv(OUT_COEF, index=False)
    print(f"\nWrote {OUT_COEF}")


if __name__ == "__main__":
    main()