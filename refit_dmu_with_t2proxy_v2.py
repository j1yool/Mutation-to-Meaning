"""
refit_dmu_with_t2proxy_v2.py

Supersedes refit_dmu_with_t2proxy_v1.py. v1 fit fresh logistic-regression
weights using q_2_v2 as a predictor against the benign/deleterious label --
circular, because q_2_v2 = rank(raw_score) within source_file (confirmed
rho=1.0000 vs raw_score) and the label is itself thresholded on raw_score
(run_pipeline.py assign_function_class). Named cause logged in
RESEARCH_LOG.md. No new weights are fit here. w2/w3/w4 stay locked at
0.5767/0.3760/0.0473 (Day 47, fit on the non-circular original q_2).

WHAT THIS SCRIPT DOES INSTEAD:
  1. VALIDATION, not refitting: on the TP53_68b labeled population, coalesce
     q_2_v2 with t2_proxy (q_2_v2 where present -- which is 100% of this
     population, so this is a no-op there) and confirm D(mu) under the
     LOCKED weights still separates deleterious > benign (Mann-Whitney,
     alternative='greater'), matching the validation pattern compute_q2_v2.py
     itself used for its own gate.
  2. Apply the same coalesce to the 601 canonical TP53 VUS rows, where
     q_2_v2 is NaN 100% of the time -- there, coalesce reduces to using
     t2_proxy directly. Compute D(mu) with LOCKED weights for every VUS row
     where coalesced-q2, q_3, and q_4 are all present.
  3. Report the new UNDEFINED count against Block 1's 324-row gap.

No sklearn, no fresh fit, no train/test split -- there is nothing to train.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import glob
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

LOCKED_W2, LOCKED_W3, LOCKED_W4 = 0.5767, 0.3760, 0.0473
O_MAX = 50

GENE_COL = "gene"
CLASS_COL = "function_class"
CANONICAL_COL = "is_canonical_source"
SOURCE_COL = "source_file"
ID_COL = "variant_id"
Q2V2_COL = "q_2_v2"
Q3_COL = "q_3"
Q4_COL = "q_4"
T2PROXY_COL = "t2_proxy"

REQUIRED_FEATURE_COLS = [GENE_COL, CLASS_COL, CANONICAL_COL, SOURCE_COL, ID_COL, Q2V2_COL, Q3_COL, Q4_COL]
REQUIRED_T2_COLS = [ID_COL, T2PROXY_COL, SOURCE_COL]

DATA_DIR = "data"
OUTPUT_WEIGHTS_PATH = os.path.join(DATA_DIR, "dmu_weights_v2.json")
OUTPUT_VUS_SCORES_PATH = os.path.join(DATA_DIR, "vus_dmu_rescored_v2.csv")


def find_one(pattern, label):
    matches = sorted(glob.glob(os.path.join(DATA_DIR, pattern)))
    if not matches:
        sys.exit(f"FATAL: no file matching '{pattern}' found in {DATA_DIR}/ for {label}.")
    return matches[-1]


def load_and_validate(path, required_cols, **kw):
    if not os.path.exists(path):
        sys.exit(f"FATAL: input file not found at {path}.")
    df = pd.read_csv(path, **kw)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        sys.exit(f"FATAL: expected column(s) {missing} not in {path}. Actual: {list(df.columns)}")
    return df


def coalesce_q2(q2v2_series, t2proxy_series):
    return q2v2_series.where(q2v2_series.notna(), t2proxy_series)


def s_transform(q):
    q = np.clip(np.asarray(q, dtype=float), 0.0, 1.0)
    return np.log(1 + (O_MAX - 1) * q)


def dmu_locked(q2, q3, q4):
    return LOCKED_W2 * s_transform(q2) + LOCKED_W3 * s_transform(q3) + LOCKED_W4 * s_transform(q4)


# ── Self-tests ──────────────────────────────────────────────────────────
def self_test_coalesce():
    q2v2 = pd.Series([0.5, np.nan, np.nan, 0.2])
    t2p = pd.Series([0.9, 0.7, np.nan, 0.1])
    result = coalesce_q2(q2v2, t2p)
    expected = pd.Series([0.5, 0.7, np.nan, 0.2])
    assert result.equals(expected), f"FATAL: coalesce wrong. Expected {list(expected)}, got {list(result)}"
    print("Self-test PASSED (coalesce_q2).")


def self_test_dmu_locked():
    # Zero-input case
    assert abs(dmu_locked(0, 0, 0) - 0.0) < 1e-9, "FATAL: zero-input case failed."
    # Hand-derived: q2=1,q3=0.5,q4=0 -> w2*ln(50) + w3*s(0.5) + w4*0
    expected = LOCKED_W2 * np.log(50) + LOCKED_W3 * np.log(1 + 49 * 0.5)
    got = dmu_locked(1, 0.5, 0)
    assert abs(got - expected) < 1e-6, f"FATAL: hand-derived case failed. Expected {expected}, got {got}"
    print("Self-test PASSED (dmu_locked matches hand-derived value).")


def self_test_validation_gate():
    # Synthetic labeled population: deleterious rows have higher coalesced-q2
    # than benign rows, by construction. Gate must detect this.
    synth = pd.DataFrame({
        Q2V2_COL: [0.05, 0.10, 0.15, 0.20, 0.25, 0.70, 0.75, 0.80, 0.85, 0.90],
        Q3_COL: [0.5] * 10, Q4_COL: [0.5] * 10,
        CLASS_COL: ["benign"] * 5 + ["deleterious"] * 5,
    })
    synth["q2_eff"] = coalesce_q2(synth[Q2V2_COL], pd.Series([np.nan] * 10))
    synth["dmu"] = dmu_locked(synth["q2_eff"], synth[Q3_COL], synth[Q4_COL])
    ben = synth[synth[CLASS_COL] == "benign"]["dmu"]
    dele = synth[synth[CLASS_COL] == "deleterious"]["dmu"]
    _, p = mannwhitneyu(dele, ben, alternative="greater")
    assert p < 0.05, f"FATAL: validation gate did not detect known-by-construction separation, p={p}"
    print(f"Self-test PASSED (validation gate detects known separation, p={p:.4g}).")


# ── Real-data run ──────────────────────────────────────────────────────
def run_real_data():
    feat_path = find_one("*q2corrected*.csv", "q2-corrected feature table")
    t2_path = find_one("t2_proxy_scores*.tsv", "t2_proxy scores")
    feat_df = load_and_validate(feat_path, REQUIRED_FEATURE_COLS)
    t2_df = load_and_validate(t2_path, REQUIRED_T2_COLS, sep="\t")
    print(f"Loaded {feat_path} ({len(feat_df)} rows), {t2_path} ({len(t2_df)} rows)\n")

    # ── Step 1: validation gate on TP53_68b labeled population ──────────
    train = feat_df[
        (feat_df[GENE_COL] == "TP53") & (feat_df[SOURCE_COL] == "TP53_68b")
        & (feat_df[CANONICAL_COL].astype(str) == "True")
        & (feat_df[CLASS_COL].isin(["benign", "deleterious"]))
    ].copy()
    t2_train = t2_df[t2_df[SOURCE_COL] == "TP53_68b"][[ID_COL, T2PROXY_COL]]
    train = train.merge(t2_train, on=ID_COL, how="left")
    train["q2_eff"] = coalesce_q2(train[Q2V2_COL], train[T2PROXY_COL])

    train_scoreable = train.dropna(subset=["q2_eff", Q3_COL, Q4_COL]).copy()
    train_scoreable["dmu"] = dmu_locked(train_scoreable["q2_eff"], train_scoreable[Q3_COL], train_scoreable[Q4_COL])
    ben = train_scoreable[train_scoreable[CLASS_COL] == "benign"]["dmu"]
    dele = train_scoreable[train_scoreable[CLASS_COL] == "deleterious"]["dmu"]
    u, p = mannwhitneyu(dele, ben, alternative="greater")

    print(f"VALIDATION GATE (TP53_68b, coalesced q2 -> LOCKED w2/w3/w4, no refitting):")
    print(f"  n_benign={len(ben)}, n_deleterious={len(dele)}")
    print(f"  mean D(mu): benign={ben.mean():.4f}, deleterious={dele.mean():.4f}")
    print(f"  Mann-Whitney U={u:.1f}, p={p:.4g}")
    gate_passed = p < 0.05
    if not gate_passed:
        sys.exit(f"GATE FAILED: p={p:.4g} >= 0.05. Not proceeding to VUS rescoring.")
    print("  GATE PASSED.\n")

    # ── Step 2: rescope the 601 canonical TP53 VUS ───────────────────────
    vus = feat_df[
        (feat_df[GENE_COL] == "TP53") & (feat_df[SOURCE_COL] == "clinvar_tp53_vus_raw")
        & (feat_df[CANONICAL_COL].astype(str) == "True") & (feat_df[CLASS_COL] == "VUS")
    ].copy()
    t2_vus = t2_df[t2_df[SOURCE_COL] == "clinvar_tp53_vus_raw"][[ID_COL, T2PROXY_COL]]
    vus = vus.merge(t2_vus, on=ID_COL, how="left")
    vus["q2_eff"] = coalesce_q2(vus[Q2V2_COL], vus[T2PROXY_COL])

    vus_scoreable = vus.dropna(subset=["q2_eff", Q3_COL, Q4_COL]).copy()
    vus_undefined = len(vus) - len(vus_scoreable)
    vus_scoreable["dmu_v2"] = dmu_locked(vus_scoreable["q2_eff"], vus_scoreable[Q3_COL], vus_scoreable[Q4_COL])
    vus_scoreable[[ID_COL, "q2_eff", Q3_COL, Q4_COL, "dmu_v2"]].to_csv(OUTPUT_VUS_SCORES_PATH, index=False)

    print(f"VUS RESCOPING (coalesce(q_2_v2, t2_proxy), LOCKED weights, no refit):")
    print(f"  Now scoreable: {len(vus_scoreable)}/601")
    print(f"  Still UNDEFINED: {vus_undefined}/601")
    print(f"  Rows newly classifiable vs Block 1's 324-row gap: {324 - vus_undefined}")
    print(f"  Wrote {OUTPUT_VUS_SCORES_PATH}")

    weights_out = {
        "method": "coalesce_and_validate_v2",
        "note": "w2/w3/w4 remain LOCKED (0.5767/0.3760/0.0473, Day 47 fit). "
                 "v1's refit was circular (q_2_v2 vs raw_score rho=1.0000, "
                 "label thresholded on raw_score) and is superseded, not used.",
        "locked_weights": {"w2": LOCKED_W2, "w3": LOCKED_W3, "w4": LOCKED_W4},
        "validation_gate": {"n_benign": int(len(ben)), "n_deleterious": int(len(dele)),
                             "mean_dmu_benign": float(ben.mean()), "mean_dmu_deleterious": float(dele.mean()),
                             "mannwhitney_u": float(u), "p_value": float(p), "passed": bool(gate_passed)},
        "vus_rescoping": {"n_scoreable": int(len(vus_scoreable)), "n_undefined": int(vus_undefined),
                           "n_newly_classifiable_vs_324": int(324 - vus_undefined)},
    }
    with open(OUTPUT_WEIGHTS_PATH, "w") as f:
        json.dump(weights_out, f, indent=2)
    print(f"\nWrote {OUTPUT_WEIGHTS_PATH}")


if __name__ == "__main__":
    self_test_coalesce()
    self_test_dmu_locked()
    self_test_validation_gate()
    print("\nAll self-tests passed. Proceeding to real-data run.\n")
    run_real_data()