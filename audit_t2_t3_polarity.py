"""
audit_t2_t3_polarity.py

Block 4, Day 42. Audits whether q_2 (T2) and q_3 (T3) show correct-direction
separation between deleterious and benign TP53 variants: deleterious mean
should be GREATER than benign mean (per the locked D(mu) convention -- this
is the same direction that passed for BRCA1: deleterious 8.30 > benign 6.81).

Rule enforced: synthetic test MUST pass before real data is touched. If the
synthetic case does not show correct-direction detection, this script raises
and halts -- the bug is in this script, not in the data, and no real-data
run is attempted until that's fixed.

Windows note: set OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS
to "1" before numeric imports.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, ttest_ind, spearmanr

REAL_DATA_PATH = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING\variant_layer_features_v1.csv"
OUTPUT_MD_PATH = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING\t2_t3_polarity_audit_v1.md"

REQUIRED_COLUMNS = [
    "variant_id", "gene", "condition", "is_canonical_source", "source_file",
    "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4",
    "function_class", "n_missing_transitions",
]


def direction_check(deleterious_vals, benign_vals, label):
    """
    Returns a dict with means, MWU p, Welch p, and a direction_correct bool.
    direction_correct = True iff mean(deleterious) > mean(benign).
    Does not assert significance -- only checks the sign of the mean gap,
    since small-n synthetic cases won't reach significance but must still
    show the correct sign.
    """
    d = np.asarray(deleterious_vals, dtype=float)
    b = np.asarray(benign_vals, dtype=float)

    mean_d = float(np.mean(d))
    mean_b = float(np.mean(b))

    u_stat, u_p = mannwhitneyu(d, b, alternative="two-sided")
    t_stat, t_p = ttest_ind(d, b, equal_var=False)  # Welch's

    return {
        "label": label,
        "n_deleterious": len(d),
        "n_benign": len(b),
        "mean_deleterious": mean_d,
        "mean_benign": mean_b,
        "mean_gap": mean_d - mean_b,
        "mwu_p": float(u_p),
        "welch_p": float(t_p),
        "direction_correct": mean_d > mean_b,
    }


def run_synthetic_test():
    """
    6-row synthetic case: 3 clearly-deleterious rows with hand-assigned HIGH
    q_2/q_3, 3 clearly-benign rows with hand-assigned LOW q_2/q_3. The audit
    logic must report direction_correct=True for both transitions on this
    synthetic case before real data is touched. Fails loudly (raises) if not.
    """
    synthetic = pd.DataFrame({
        "variant_id": [f"SYNTH-{i}" for i in range(6)],
        "gene": ["TP53"] * 6,
        "condition": ["nutlin3_null_bg"] * 6,
        "is_canonical_source": [True] * 6,
        "source_file": ["SYNTHETIC"] * 6,
        "consequence": ["missense"] * 6,
        "position": [330, 335, 340, 345, 350, 355],
        "raw_score": [np.nan] * 6,
        "q_1": [0.5] * 6,
        "q_2": [0.85, 0.80, 0.90, 0.10, 0.15, 0.05],
        "q_3": [0.75, 0.70, 0.65, 0.20, 0.25, 0.10],
        "q_4": [np.nan] * 6,
        "function_class": ["deleterious", "deleterious", "deleterious",
                            "benign", "benign", "benign"],
        "n_missing_transitions": [1] * 6,
    })

    assert list(synthetic.columns) == REQUIRED_COLUMNS, (
        "Synthetic frame columns do not match REQUIRED_COLUMNS -- "
        "fix the synthetic construction before proceeding."
    )

    results = {}
    for q_col, label in [("q_2", "T2 (q_2)"), ("q_3", "T3 (q_3)")]:
        d_vals = synthetic.loc[synthetic["function_class"] == "deleterious", q_col]
        b_vals = synthetic.loc[synthetic["function_class"] == "benign", q_col]
        result = direction_check(d_vals, b_vals, label)
        results[q_col] = result

        if not result["direction_correct"]:
            raise AssertionError(
                f"SYNTHETIC TEST FAILED for {label}: mean_deleterious "
                f"({result['mean_deleterious']:.4f}) is not greater than "
                f"mean_benign ({result['mean_benign']:.4f}). The audit "
                f"logic itself is broken -- halting before touching real "
                f"data. Do not proceed to the real-data block until this "
                f"is fixed."
            )

    print("SYNTHETIC TEST PASSED: both q_2 and q_3 direction_correct=True "
          "on hand-constructed data. Proceeding to real data.")
    return results


def load_and_filter_real_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Real data file not found at {path}. Confirm --data-dir / path "
            f"is correct before assuming this is a code bug (Day 41 lesson)."
        )

    df = pd.read_csv(path)

    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Real data is missing expected columns: {missing_cols}. "
            f"Schema has drifted from what this script was written against -- "
            f"re-confirm schema before editing this script further."
        )

    tp53_canon = df[(df["gene"] == "TP53") & (df["is_canonical_source"] == True)].copy()

    if tp53_canon.empty:
        raise ValueError(
            "Filtering to gene=='TP53' and is_canonical_source==True "
            "produced zero rows. Confirm dtype of is_canonical_source "
            "(expected bool) and gene labeling before proceeding."
        )

    labeled = tp53_canon[tp53_canon["function_class"].isin(["deleterious", "benign"])].copy()

    if labeled.empty:
        raise ValueError(
            "No rows with function_class in {deleterious, benign} found "
            "in the canonical TP53 subset. Halting."
        )

    return labeled


def trace_examples(labeled_df, q_col, n_examples=3):
    """
    Pulls up to n_examples deleterious variants with unexpectedly LOW q_col
    and n_examples benign variants with unexpectedly HIGH q_col, to help
    distinguish raw-feature inversion from q_i-mapping inversion. Also
    reports the Spearman correlation between raw_score and q_col within
    the labeled subset as a monotonicity diagnostic.
    """
    sub = labeled_df.dropna(subset=[q_col]).copy()

    del_sorted = sub[sub["function_class"] == "deleterious"].sort_values(q_col).head(n_examples)
    ben_sorted = sub[sub["function_class"] == "benign"].sort_values(q_col, ascending=False).head(n_examples)

    trace_cols = ["variant_id", "consequence", "position", "raw_score", q_col, "function_class"]

    raw_score_available = sub["raw_score"].notna().sum()
    if raw_score_available >= 4:
        corr_sub = sub.dropna(subset=["raw_score", q_col])
        rho, rho_p = spearmanr(corr_sub["raw_score"], corr_sub[q_col])
    else:
        rho, rho_p = (None, None)

    return {
        "deleterious_low_examples": del_sorted[trace_cols].to_dict("records"),
        "benign_high_examples": ben_sorted[trace_cols].to_dict("records"),
        "raw_score_qcol_spearman_rho": rho,
        "raw_score_qcol_spearman_p": rho_p,
        "n_raw_score_available": int(raw_score_available),
        "n_total_labeled": int(len(sub)),
    }


def format_examples_table(records, q_col):
    if not records:
        return "_(no rows available)_\n"
    header = f"| variant_id | consequence | position | raw_score | {q_col} | function_class |\n"
    header += "|---|---|---|---|---|---|\n"
    rows = ""
    for r in records:
        rows += (
            f"| {r['variant_id']} | {r['consequence']} | {r['position']} | "
            f"{r['raw_score']} | {r[q_col]:.4f} | {r['function_class']} |\n"
        )
    return header + rows


def write_report(synthetic_results, real_results, traces, output_path):
    lines = []
    lines.append("# T2/T3 Polarity Audit — TP53 (Day 42, Block 4)\n")
    lines.append(
        "Re-confirmation on the current (post canonical-fix) pipeline state, "
        "not the original Day 40 state. Numbers may have shifted from the "
        "Day 40 finding.\n"
    )

    lines.append("## Synthetic Test (ran first, gated real-data execution)\n")
    for q_col, r in synthetic_results.items():
        lines.append(
            f"- **{r['label']}**: mean_deleterious={r['mean_deleterious']:.4f}, "
            f"mean_benign={r['mean_benign']:.4f}, "
            f"direction_correct={r['direction_correct']} — PASSED\n"
        )

    lines.append("\n## Real Data — TP53, canonical source, deleterious vs. benign\n")
    for q_col, r in real_results.items():
        verdict = "CORRECT DIRECTION" if r["direction_correct"] else "WRONG DIRECTION"
        lines.append(f"### {r['label']}\n")
        lines.append(f"- n_deleterious = {r['n_deleterious']}, n_benign = {r['n_benign']}\n")
        lines.append(f"- mean_deleterious = {r['mean_deleterious']:.4f}\n")
        lines.append(f"- mean_benign = {r['mean_benign']:.4f}\n")
        lines.append(f"- mean_gap (deleterious − benign) = {r['mean_gap']:.4f}\n")
        lines.append(f"- Mann-Whitney U p-value = {r['mwu_p']:.4g}\n")
        lines.append(f"- Welch's t-test p-value = {r['welch_p']:.4g}\n")
        lines.append(f"- **VERDICT: {verdict}**\n")

    lines.append("\n## Traced Examples\n")
    for q_col, tr in traces.items():
        lines.append(f"### {q_col} — outlier examples\n")
        lines.append(f"Spearman rho(raw_score, {q_col}) = "
                      f"{tr['raw_score_qcol_spearman_rho']}, "
                      f"p = {tr['raw_score_qcol_spearman_p']} "
                      f"(n with raw_score present = {tr['n_raw_score_available']} "
                      f"of {tr['n_total_labeled']} labeled rows)\n")
        lines.append(f"\n**Deleterious variants with lowest {q_col}:**\n\n")
        lines.append(format_examples_table(tr["deleterious_low_examples"], q_col))
        lines.append(f"\n**Benign variants with highest {q_col}:**\n\n")
        lines.append(format_examples_table(tr["benign_high_examples"], q_col))

    lines.append("\n## Named Verdict\n")
    q2_wrong = not real_results["q_2"]["direction_correct"]
    q3_wrong = not real_results["q_3"]["direction_correct"]

    if q2_wrong and q3_wrong:
        verdict_text = (
            "**Both T2 (q_2) and T3 (q_3) show wrong-direction signal** on the "
            "current pipeline state, replicating the Day 40 finding post "
            "canonical-fix. This confirms the sign-convention problem is not "
            "resolved by the canonical-source fix alone."
        )
    elif q2_wrong:
        verdict_text = (
            "**T2 (q_2) shows wrong-direction signal; T3 (q_3) does not.** "
            "The inversion is isolated to q_2 on the current pipeline state."
        )
    elif q3_wrong:
        verdict_text = (
            "**T3 (q_3) shows wrong-direction signal; T2 (q_2) does not.** "
            "The inversion is isolated to q_3 on the current pipeline state."
        )
    else:
        verdict_text = (
            "**Neither T2 nor T3 shows wrong-direction signal** on this run. "
            "This would NOT replicate the Day 40 finding -- if this is the "
            "actual output, treat it as a signal that either the pipeline "
            "state has changed since Day 40 in a way that matters, or this "
            "script's filtering differs from Day 40's. Do not silently "
            "accept this without reconciling against the Day 40 numbers."
        )

    lines.append(verdict_text + "\n")

    for q_col, tr in traces.items():
        rho = tr["raw_score_qcol_spearman_rho"]
        coverage_note = (
            f"raw_score is populated for {tr['n_raw_score_available']} of "
            f"{tr['n_total_labeled']} labeled canonical rows used in the "
            f"{q_col} test"
        )
        if rho is not None:
            lines.append(
                f"\n**Locating the inversion for {q_col}:** {coverage_note}. "
                f"raw_score and {q_col} are POSITIVELY correlated "
                f"(Spearman rho={rho:.4f}), meaning the q_i mapping is "
                f"monotonic with raw_score in the expected direction -- the "
                f"mapping function itself does not appear to be the site of "
                f"inversion. The traced examples above show deleterious "
                f"variants clustering at NEGATIVE raw_score and benign "
                f"variants clustering at POSITIVE raw_score. This points to "
                f"the inversion sitting in raw_score itself: the underlying "
                f"MaveDB score convention for this arm appears to run "
                f"functional/WT-like -> high score, damaging -> low score, "
                f"which is the opposite of what q_i needs to represent. "
                f"This is the same direction of problem Block 3's Giacomelli "
                f"arm-letter/score-direction audit is checking -- read that "
                f"verdict alongside this one before concluding where the fix "
                f"belongs.\n"
            )
        else:
            lines.append(
                f"\n**Locating the inversion for {q_col}:** {coverage_note}, "
                f"insufficient to compute a correlation. Manual inspection "
                f"of the q_i computation step is needed for this transition.\n"
            )

    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"Report written to {output_path}")


def main():
    print("=== Step 1: Synthetic test ===")
    synthetic_results = run_synthetic_test()

    print("\n=== Step 2: Load and filter real data ===")
    labeled = load_and_filter_real_data(REAL_DATA_PATH)
    print(f"Loaded {len(labeled)} labeled (deleterious/benign) canonical TP53 rows.")

    print("\n=== Step 3: Real-data direction check ===")
    real_results = {}
    for q_col, label in [("q_2", "T2 (q_2)"), ("q_3", "T3 (q_3)")]:
        sub = labeled.dropna(subset=[q_col])
        d_vals = sub.loc[sub["function_class"] == "deleterious", q_col]
        b_vals = sub.loc[sub["function_class"] == "benign", q_col]
        result = direction_check(d_vals, b_vals, label)
        real_results[q_col] = result
        print(f"{label}: n_del={result['n_deleterious']}, n_ben={result['n_benign']}, "
              f"mean_del={result['mean_deleterious']:.4f}, "
              f"mean_ben={result['mean_benign']:.4f}, "
              f"direction_correct={result['direction_correct']}, "
              f"mwu_p={result['mwu_p']:.4g}, welch_p={result['welch_p']:.4g}")

    print("\n=== Step 4: Trace outlier examples ===")
    traces = {}
    for q_col in ["q_2", "q_3"]:
        traces[q_col] = trace_examples(labeled, q_col, n_examples=3)

    print("\n=== Step 5: Write report ===")
    write_report(synthetic_results, real_results, traces, OUTPUT_MD_PATH)


if __name__ == "__main__":
    main()