"""
synthetic_test_tp53_transition_decomposition.py

Verifies tp53_transition_decomposition.py's logic BEFORE it touches real
data, per the no-debugging-sessions rule. Builds a synthetic file matching
the CONFIRMED schema of variant_layer_features_v1.csv exactly (columns
and dtypes per variant_layer_features_schema_deep_check.txt):

    variant_id, gene, condition, is_canonical_source, source_file,
    consequence, position, raw_score, q_1, q_2, q_3, q_4,
    function_class, n_missing_transitions

Deliberately injects a KNOWN separating signal into q_2 only (deleterious
mean higher than benign), keeps q_1 CONSTANT (matching the real, alarming
q_1=0.05-for-everyone finding), and leaves q_3/q_4 with the same ~50%
missingness pattern as real TP53 data. If the decomposition script is
correct, it must:
  (a) detect the planted q_2 signal as significant with correct direction,
  (b) correctly flag q_1 as constant / degenerate rather than silently
      running a meaningless test on it,
  (c) handle q_3/q_4 missingness by dropping NaNs per-transition, not
      zero-filling.
"""

import os
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

OUTPUT_PATH = "synthetic_variant_layer_features_transition_test.csv"


def build_synthetic_data(rng):
    rows = []
    vid = 0

    def make_group(n, fclass, q2_mean, missing_struct_frac):
        nonlocal vid
        for _ in range(n):
            vid += 1
            pos = int(rng.integers(1, 394))
            has_struct = rng.random() > missing_struct_frac
            rows.append({
                "variant_id": f"v{vid}",
                "gene": "TP53",
                "condition": "nutlin3_plus_WTp53",
                "is_canonical_source": True,
                "source_file": "TP53_68a",
                "consequence": "missense",
                "position": pos,
                "raw_score": np.nan,
                "q_1": 0.05,  # CONSTANT -- matches real data exactly
                "q_2": float(np.clip(rng.normal(q2_mean, 0.15), 0.02, 0.95)),
                "q_3": float(rng.uniform(0, 1)) if has_struct else np.nan,
                "q_4": float(rng.uniform(0, 1)) if has_struct else np.nan,
                "function_class": fclass,
                "n_missing_transitions": 0 if has_struct else 2,
            })

    # Deliberate, known signal: deleterious q_2 mean = 0.65, benign = 0.25.
    # q_3/q_4 given NO planted signal (pure noise) -- decomposition should
    # find q_2 significant, q_3/q_4 null, q_1 undefined/degenerate.
    make_group(150, "deleterious", q2_mean=0.65, missing_struct_frac=0.85)
    make_group(150, "benign", q2_mean=0.25, missing_struct_frac=0.29)

    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(7)
    df = build_synthetic_data(rng)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Synthetic test file written: {OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print(df["function_class"].value_counts())
    print("\nExpected outcome when tp53_transition_decomposition.py runs against this file:")
    print("  q_1: flagged as CONSTANT / degenerate (zero variance) -- no test run")
    print("  q_2: significant, deleterious mean > benign mean (planted signal)")
    print("  q_3: not significant (pure noise, no planted signal)")
    print("  q_4: not significant (pure noise, no planted signal)")


if __name__ == "__main__":
    main()