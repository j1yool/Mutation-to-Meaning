"""
tp53_transition_decomposition.py

Block 5, Day 37 -- Mutation-to-Meaning Distance project.

Day 36 confirmed the TP53 sign-convention FAIL is real under the locked,
policy-correct (drop-missing, never zero-fill) missing-data handling
(p=0.51, near-equal means). This script localizes WHERE -- if anywhere --
separating signal exists, by decomposing D(mu) back into its four
individual transition scores (s_1..s_4) and testing each independently,
rather than only looking at the combined metric.

Locked formula (do not re-derive): s_i = ln(1 + (O_max - 1) * q_i), O_max = 50.

Schema used (CONFIRMED via variant_layer_features_schema_deep_check.txt,
not assumed):
    variant_layer_features_v1.csv columns:
        variant_id, gene, condition, is_canonical_source, source_file,
        consequence, position, raw_score, q_1, q_2, q_3, q_4,
        function_class, n_missing_transitions

Filtering applied (matches the convention already established in
tp53_dbd_restricted_signcheck.py, line 220, so results are comparable):
    gene == "TP53"
    is_canonical_source == True   (restricts to nutlin3_plus_WTp53 / TP53_68a,
                                    avoiding triple-counting the same variant
                                    across all three MAVE assay conditions)
    function_class in {"deleterious", "benign"}   (excludes "intermediate"
                                                     and NaN/unscored rows)

Per-transition handling of missing q_i:
    Each transition is tested on its OWN non-missing subset -- i.e. a
    missing q_3 does not exclude that variant from the q_2 test. This is
    the correct per-transition analogue of the locked policy (drop/flag,
    never zero-fill), applied at the individual-transition level rather
    than only at the combined-D(mu) level.

Degenerate-column handling:
    If a transition's q_i is constant (zero variance) across the tested
    population -- as q_1 is confirmed to be (0.05 for all 24,822 TP53
    rows, per the schema check) -- no statistical test is run on it. A
    Mann-Whitney U test against a constant vector is not meaningful (there
    is no distribution to compare), and reporting a p-value from it would
    misrepresent "no information available" as "no significant effect,"
    which are different claims. This is flagged explicitly in the output,
    not silently skipped.

Before trusting this script's output, run
synthetic_test_tp53_transition_decomposition.py first and confirm this
script correctly (a) detects the planted q_2 signal, (b) flags q_1 as
degenerate, (c) finds q_3/q_4 null on pure noise.

Output:
    tp53_transition_decomposition_results.csv -- one row per transition,
        with n_deleterious, n_benign, mean_deleterious, mean_benign,
        U statistic, p-value, correct_direction, and a status flag
        (TESTED / DEGENERATE_CONSTANT / INSUFFICIENT_N).
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

LAYER_FEATURES_PATH = "variant_layer_features_v1.csv"
OUTPUT_PATH = "tp53_transition_decomposition_results.csv"

O_MAX = 50  # locked constant, reweighting_protocol_v1.md / layers_v1.md
MIN_N_PER_GROUP = 3  # below this, a U-test is not meaningful; flag instead


def s_transform(q):
    """Locked formula: s_i = ln(1 + (O_max - 1) * q_i). Vectorized, NaN-safe."""
    return np.log1p((O_MAX - 1) * q)


def test_one_transition(df, q_col, label):
    """
    Run the per-transition comparison on df's q_col, dropping rows where
    q_col is missing (per-transition, not per-combined-metric). Returns a
    result dict with an explicit status flag rather than silently
    producing a misleading p-value for degenerate or underpowered cases.
    """
    sub = df[["function_class", q_col]].dropna(subset=[q_col]).copy()
    sub["s_val"] = s_transform(sub[q_col])

    delet = sub.loc[sub["function_class"] == "deleterious", "s_val"]
    benign = sub.loc[sub["function_class"] == "benign", "s_val"]

    n_del, n_ben = len(delet), len(benign)
    mean_del = delet.mean() if n_del > 0 else np.nan
    mean_ben = benign.mean() if n_ben > 0 else np.nan

    # Degenerate check: is the RAW q_i (not just s_val) constant across
    # the tested population? A constant q_i implies a constant s_val
    # (monotonic transform), so checking q_i directly is sufficient and
    # avoids any floating-point near-equality ambiguity from the log1p step.
    combined_q = pd.concat([
        df.loc[df["function_class"] == "deleterious", q_col].dropna(),
        df.loc[df["function_class"] == "benign", q_col].dropna(),
    ])
    is_constant = combined_q.nunique(dropna=True) <= 1

    if is_constant:
        return {
            "transition": label,
            "q_column": q_col,
            "n_deleterious": n_del,
            "n_benign": n_ben,
            "mean_deleterious": mean_del,
            "mean_benign": mean_ben,
            "U_statistic": np.nan,
            "p_value": np.nan,
            "correct_direction": None,
            "status": "DEGENERATE_CONSTANT",
            "note": f"q_i constant at {combined_q.iloc[0] if len(combined_q) else 'N/A'} "
                    f"across entire tested population -- no test run, no information available.",
        }

    if n_del < MIN_N_PER_GROUP or n_ben < MIN_N_PER_GROUP:
        return {
            "transition": label,
            "q_column": q_col,
            "n_deleterious": n_del,
            "n_benign": n_ben,
            "mean_deleterious": mean_del,
            "mean_benign": mean_ben,
            "U_statistic": np.nan,
            "p_value": np.nan,
            "correct_direction": None,
            "status": "INSUFFICIENT_N",
            "note": f"Fewer than {MIN_N_PER_GROUP} variants in one group after "
                    f"dropping missing {q_col} -- U-test not meaningful.",
        }

    stat, p = mannwhitneyu(delet, benign, alternative="greater")
    correct_direction = bool(mean_del > mean_ben)

    return {
        "transition": label,
        "q_column": q_col,
        "n_deleterious": n_del,
        "n_benign": n_ben,
        "mean_deleterious": mean_del,
        "mean_benign": mean_ben,
        "U_statistic": stat,
        "p_value": p,
        "correct_direction": correct_direction,
        "status": "TESTED",
        "note": "",
    }


def main(layer_features_path=LAYER_FEATURES_PATH, output_path=OUTPUT_PATH):
    lf = pd.read_csv(layer_features_path)

    required_cols = {
        "variant_id", "gene", "is_canonical_source", "function_class",
        "q_1", "q_2", "q_3", "q_4",
    }
    missing_cols = required_cols - set(lf.columns)
    if missing_cols:
        raise ValueError(
            f"{layer_features_path} is missing expected columns: {missing_cols}. "
            f"Actual columns: {list(lf.columns)}. Do not proceed -- confirm schema first."
        )

    tp53 = lf[lf["gene"] == "TP53"].copy()
    canon = tp53[tp53["is_canonical_source"] == True].copy()  # noqa: E712
    sub = canon[canon["function_class"].isin(["deleterious", "benign"])].copy()

    print(f"TP53, canonical source only, deleterious+benign: n={len(sub)}")
    print(sub["function_class"].value_counts().to_string())

    transitions = [
        ("q_1", "T1_DNA_to_RNA"),
        ("q_2", "T2_RNA_to_Protein"),
        ("q_3", "T3_Protein_to_Structure"),
        ("q_4", "T4_Structure_to_Function"),
    ]

    results = []
    for q_col, label in transitions:
        result = test_one_transition(sub, q_col, label)
        results.append(result)
        print(f"\n--- {label} ({q_col}) ---")
        print(f"  status: {result['status']}")
        print(f"  n_deleterious={result['n_deleterious']}, n_benign={result['n_benign']}")
        print(f"  mean_deleterious={result['mean_deleterious']}, mean_benign={result['mean_benign']}")
        if result["status"] == "TESTED":
            print(f"  U={result['U_statistic']}, p={result['p_value']}, "
                  f"correct_direction={result['correct_direction']}")
        else:
            print(f"  {result['note']}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"\nWrote {output_path}")

    # Summary verdict, printed but NOT auto-written to the .md interpretation
    # file -- that synthesis step is a writing task, done by hand against
    # this CSV, not generated blind by this script.
    tested = results_df[results_df["status"] == "TESTED"]
    print("\n" + "=" * 70)
    if tested.empty:
        print("No transition could be tested (all degenerate or underpowered).")
    else:
        any_significant_correct = (
            (tested["p_value"] < 0.05) & (tested["correct_direction"] == True)  # noqa: E712
        ).any()
        if any_significant_correct:
            print("At least one transition shows significant, correctly-directed")
            print("separating signal that the combined D(mu) metric is diluting.")
            print("See tp53_transition_decomposition_results.csv for which one(s).")
        else:
            print("No individual transition shows significant, correctly-directed")
            print("separation either. This is a STRONGER negative result than the")
            print("combined-metric FAIL alone: it is not that four weak signals")
            print("cancel out when combined -- none of the tested transitions")
            print("carry a detectable deleterious/benign separating signal on")
            print("this population, individually or combined.")
    print("=" * 70)


if __name__ == "__main__":
    if "--synthetic-check" in sys.argv:
        synthetic_path = "synthetic_variant_layer_features_transition_test.csv"
        if not os.path.exists(synthetic_path):
            raise FileNotFoundError(
                f"{synthetic_path} not found. Run "
                f"synthetic_test_tp53_transition_decomposition.py first."
            )
        print(f"Running against synthetic file: {synthetic_path}\n")
        main(layer_features_path=synthetic_path, output_path="synthetic_decomposition_results.csv")
    else:
        main()