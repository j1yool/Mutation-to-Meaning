"""
structural_coverage_impact_v1.py

Day 47, Block 4, Branch B — Mutation-to-Meaning.
Runs ONLY if Block 3's reweighting_decision_v1.md verdict is REWEIGHT_BLOCKED
for every transition (excluding T1).

Question: does the 46.1%-outside-1TUP-DBD-range VUS exclusion (residues
94-289) introduce a systematic bias in D(mu) scores -- i.e. do VUS with full
q1-q4 coverage get systematically different (e.g. "shorter distance") scores
than VUS with q3/q4 permanently flag_undefined due to falling outside
structural coverage?

Same honest constraint as Block 3: exact column names for D(mu) aggregate
score and structural position are not independently confirmed here -- this
script detects them at runtime and reports what it finds rather than
guessing.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

SCORES_FILE = Path("variant_distance_scores_v2.csv")
FEATURES_FILE = Path("variant_layer_features_v2.csv")
OUT_FINDINGS = Path("coverage_impact_findings_v1.md")

DBD_START, DBD_END = 94, 289  # 1TUP empirical structural coverage, locked


def fatal(msg: str) -> None:
    print("\n" + "=" * 70)
    print("FATAL:", msg)
    print("=" * 70)
    sys.exit(1)


def detect_column(df: pd.DataFrame, candidates: list, purpose: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    fatal(f"No column found for '{purpose}'. Tried {candidates}. "
          f"Actual columns: {list(df.columns)}. Report these for a one-pass fix.")


def synthetic_self_test() -> None:
    print("Running synthetic self-test: known covered vs uncovered groups with "
          "a deliberately injected mean difference, confirming the comparison "
          "logic detects it correctly...")
    rng = np.random.default_rng(7)
    covered = rng.normal(loc=5.0, scale=1.0, size=100)
    uncovered = rng.normal(loc=7.0, scale=1.0, size=100)  # deliberately shifted

    t_stat, p_val = stats.mannwhitneyu(covered, uncovered, alternative="two-sided")
    assert p_val < 0.01, (
        f"Self-test FAILED: injected a clear mean shift (5.0 vs 7.0, n=100 each) "
        f"but Mann-Whitney p-value ({p_val}) did not detect it as significant. "
        f"Statistical logic is not behaving as expected."
    )
    print(f"Synthetic self-test PASSED: injected shift correctly detected "
          f"(p={p_val:.2e}).\n")


def main():
    synthetic_self_test()

    for f in (SCORES_FILE, FEATURES_FILE):
        if not f.exists():
            fatal(f"{f} not found. Confirm working directory is mutation-to-meaning-distance/code/.")

    scores = pd.read_csv(SCORES_FILE)
    features = pd.read_csv(FEATURES_FILE)
    print(f"Loaded {SCORES_FILE}: {len(scores)} rows, columns: {list(scores.columns)}")
    print(f"Loaded {FEATURES_FILE}: {len(features)} rows, columns: {list(features.columns)}")

    id_col_scores = detect_column(scores, ["variant_id", "id", "hgvs_pro", "variant"], "variant identifier (scores file)")
    id_col_features = detect_column(features, ["variant_id", "id", "hgvs_pro", "variant"], "variant identifier (features file)")
    dmu_col = detect_column(scores, ["dmu", "D_mu", "distance_score", "aggregate_distance", "d_mu_score"], "D(mu) aggregate score")
    position_col = detect_column(features, ["position", "residue_position", "aa_position"], "structural position")

    merged = scores.merge(features, left_on=id_col_scores, right_on=id_col_features, how="inner")
    print(f"\nMerged on variant identifier: {len(merged)} rows.")

    merged["in_dbd_coverage"] = merged[position_col].between(DBD_START, DBD_END)
    n_covered = merged["in_dbd_coverage"].sum()
    n_uncovered = (~merged["in_dbd_coverage"]).sum()
    print(f"In DBD coverage ({DBD_START}-{DBD_END}): {n_covered}")
    print(f"Outside DBD coverage: {n_uncovered}")
    pct_uncovered = 100 * n_uncovered / len(merged) if len(merged) > 0 else float("nan")
    print(f"Percent outside coverage: {pct_uncovered:.1f}% (expected ~46.1% per locked finding)")

    covered_dmu = merged.loc[merged["in_dbd_coverage"], dmu_col].dropna()
    uncovered_dmu = merged.loc[~merged["in_dbd_coverage"], dmu_col].dropna()

    if len(covered_dmu) < 5 or len(uncovered_dmu) < 5:
        fatal(f"Too few non-missing D(mu) values in one or both groups "
              f"(covered={len(covered_dmu)}, uncovered={len(uncovered_dmu)}) "
              f"to run a meaningful comparison.")

    u_stat, p_val = stats.mannwhitneyu(covered_dmu, uncovered_dmu, alternative="two-sided")
    mean_covered = covered_dmu.mean()
    mean_uncovered = uncovered_dmu.mean()

    print(f"\nMean D(mu), covered: {mean_covered:.4f} (n={len(covered_dmu)})")
    print(f"Mean D(mu), uncovered: {mean_uncovered:.4f} (n={len(uncovered_dmu)})")
    print(f"Mann-Whitney p-value: {p_val:.4e}")

    bias_detected = p_val < 0.05
    direction = "SHORTER" if mean_uncovered < mean_covered else "LONGER"

    findings = f"""# Structural Coverage Impact — Findings (Day 47, Block 4B)

## Schema detected
- Variant ID: `{id_col_scores}` (scores) / `{id_col_features}` (features)
- D(mu) column: `{dmu_col}`
- Structural position column: `{position_col}`

## Coverage split
- In DBD coverage (residues {DBD_START}-{DBD_END}): {n_covered}
- Outside DBD coverage: {n_uncovered} ({pct_uncovered:.1f}% of merged set)

## D(mu) comparison
- Mean D(mu), covered VUS: {mean_covered:.4f} (n={len(covered_dmu)})
- Mean D(mu), uncovered VUS: {mean_uncovered:.4f} (n={len(uncovered_dmu)})
- Mann-Whitney p = {p_val:.4e}

## Verdict
{"BIAS DETECTED: " if bias_detected else "NO SIGNIFICANT BIAS DETECTED: "}Structural coverage status {"is" if bias_detected else "is not"} significantly associated with D(mu) score (p {"<" if bias_detected else ">="} 0.05).
{"Uncovered VUS show systematically " + direction + " D(mu) scores than covered VUS. This means the 46.1% structural-coverage gap is NOT a neutral missing-data pattern -- it correlates with the very quantity being measured, and this needs to be addressed in the D(mu) interpretation writeup as a real limitation, not a footnote." if bias_detected else "The structural-coverage gap does not appear to introduce a systematic scoring bias by itself, based on this comparison."}

## Feeds into
This is the empirical basis for the still-outstanding T1 degenerate-constant
write-up for D(mu) interpretation -- use these numbers directly rather than
re-deriving them.
"""
    OUT_FINDINGS.write_text(findings)
    print(f"\nWrote {OUT_FINDINGS}")


if __name__ == "__main__":
    main()