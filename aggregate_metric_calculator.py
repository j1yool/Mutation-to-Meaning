"""
aggregate_metric_calculator.py  (corrected against locked aggregate_metric_v1.md)

Implements D(mu) exactly as specified:

    For transition i in {1,2,3,4}:
        O_i = 1 + (O_max - 1) * q_i         O_max = 50 (provisional, [unvalidated])
        s_i = ln(O_i)                        s_i = 0 when q_i = 0

    D(mu) = sum_{i=1..4} w_i * s_i,  w_i = 1  (equal-weight null model, Day 21-30)

    Transition 5 (Function->Phenotype) is EXCLUDED from D(mu) by design -- it is
    a qualitative re-typing C(phi, Omega), not summed here.

SIGN CONVENTION (Day 28 resolution, Option b -- this is the part that failed
Day 21 and must not be re-inverted):
    D(mu) measures cumulative PREDICTED DISRUPTION MAGNITUDE, not confidence.
    - Clean, unambiguous LOF variants -> LONGEST D(mu) (near-maximal q_i at
      T2-T4, compounding).
    - Synonymous / molecularly quiet variants -> SHORTEST D(mu).
    - Genuinely ambiguous missense (midpoint q_3, q_4) -> INTERMEDIATE D(mu).
    Do not test for "deleterious = short distance." That was the Day 21 bug.

Reads variant_layer_features_v1.csv (q_1..q_4 per variant, from
layer_feature_extraction.py) and produces variant_distance_scores_v1.csv.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from pathlib import Path

INPUT_PATH = Path("variant_layer_features_v1.csv")
OUTPUT_PATH = Path("variant_distance_scores_v1.csv")

Q_COLS = ["q_1", "q_2", "q_3", "q_4"]   # T1: DNA->RNA, T2: RNA->Protein,
                                          # T3: Protein->Structure, T4: Structure->Function
O_MAX = 50.0                             # provisional common ceiling, [unvalidated]
WEIGHTS = {c: 1.0 for c in Q_COLS}       # equal-weight null model, per Section 2


def s_i(q, o_max=O_MAX):
    """s_i = ln(1 + (O_max-1)*q).  q must be in [0,1]. NaN passes through."""
    if pd.isna(q):
        return np.nan
    q = min(max(q, 0.0), 1.0)
    o = 1 + (o_max - 1) * q
    return np.log(o)


def aggregate_distance(row):
    """
    D(mu) with the locked missing-data policy applied at the transition level:
        - 0 missing among T1-T4: straight sum of s_1..s_4 (w_i = 1, so sum = average * 4,
          but since w_i=1 for all, this is just the unweighted sum as specified).
        - exactly 1 missing: renormalize -- rescale the sum of the 3 available s_i
          up to what 4 equal-weighted terms would represent, i.e. multiply the
          available-term average by 4. This keeps units comparable to the
          full-data case rather than silently producing a smaller number just
          because one transition is absent.
        - 2+ missing: return NaN (flag_undefined), per policy. Zero-fill is
          never used.
    """
    s_vals = {c: s_i(row[c]) for c in Q_COLS}
    n_missing = sum(pd.isna(v) for v in s_vals.values())

    if n_missing >= 2:
        return np.nan, n_missing, "flag_undefined"

    available = {c: v for c, v in s_vals.items() if pd.notna(v)}
    if n_missing == 0:
        d = sum(WEIGHTS[c] * v for c, v in available.items())
        return d, n_missing, "complete"

    # n_missing == 1: renormalize over the 3 available transitions
    avg_available = sum(WEIGHTS[c] * v for c, v in available.items()) / len(available)
    d = avg_available * len(Q_COLS)  # rescale to 4-term equivalent
    return d, n_missing, "renormalize"


def run_sign_convention_check(df, gene, class_col="function_class"):
    """
    Correct direction per Day 28 resolution:
        deleterious/LOF  -> LONGER D(mu)
        benign/functional -> SHORTER D(mu)
    """
    print(f"\n{'='*70}\nSIGN CONVENTION CHECK -- {gene}\n"
          f"Prediction: deleterious -> LONGER D(mu), benign -> SHORTER D(mu)\n{'='*70}")

    sub = df[df["gene"] == gene].dropna(subset=["distance_score"])
    if sub.empty:
        print("  No scoreable variants for this gene (all flagged undefined "
              "or gene absent). See missing-data summary above.")
        return None

    del_scores = sub[sub[class_col] == "deleterious"]["distance_score"]
    ben_scores = sub[sub[class_col] == "benign"]["distance_score"]

    print(f"  n deleterious (scored): {len(del_scores)}", 
          f" mean D(mu) = {del_scores.mean():.4f}" if len(del_scores) else "")
    print(f"  n benign (scored):      {len(ben_scores)}",
          f" mean D(mu) = {ben_scores.mean():.4f}" if len(ben_scores) else "")

    if len(del_scores) and len(ben_scores):
        direction_holds = del_scores.mean() > ben_scores.mean()  # NOTE: > not <
        print(f"  Direction holds (deleterious D(mu) > benign D(mu)): {direction_holds}")
        return direction_holds
    else:
        print("  INSUFFICIENT DATA (need both classes scored) to evaluate direction.")
        return None


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"{INPUT_PATH} not found -- run layer_feature_extraction.py first."
        )

    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} variants from {INPUT_PATH}")

    results = df.apply(lambda r: pd.Series(aggregate_distance(r),
                                            index=["distance_score", "n_missing_transitions", "policy_action"]),
                        axis=1)
    df = pd.concat([df, results], axis=1)

    out_cols = ["variant_id", "gene", "distance_score", "n_missing_transitions",
                "policy_action"] + ([c for c in ("function_class",) if c in df.columns])
    df[out_cols].to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH}")

    print(f"\n{'='*70}\nMISSING-TRANSITION SUMMARY (T1-T4)\n{'='*70}")
    for gene in df["gene"].unique():
        sub = df[df["gene"] == gene]
        n = len(sub)
        n0 = (sub["policy_action"] == "complete").sum()
        n1 = (sub["policy_action"] == "renormalize").sum()
        n2 = (sub["policy_action"] == "flag_undefined").sum()
        print(f"{gene} (n={n}): complete={n0} ({100*n0/n:.1f}%)  "
              f"renormalize={n1} ({100*n1/n:.1f}%)  "
              f"flag_undefined={n2} ({100*n2/n:.1f}%)")

    if "function_class" in df.columns:
        for gene in df["gene"].unique():
            run_sign_convention_check(df, gene)
    else:
        print("\n[!] No function_class column present -- ground-truth labels not "
              "yet assigned (see layer_feature_extraction.py output). Sign-convention "
              "check cannot run until Edward confirms which MaveDB score column is "
              "the actual function score and a threshold is set.")


if __name__ == "__main__":
    main()