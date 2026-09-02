"""
vus_significance_test_v1.py

Day 45, Block 1 — Mutation-to-Meaning Distance.

Purpose: run a formal Mann-Whitney U test comparing the raw per-variant
distance_score array for ClinVar TP53 VUS against the benign and
deleterious reference classes, replacing the summary-statistics-only
comparison used in clinvar_vus_preliminary_findings_v1.md.

Per standing project rules:
  - Synthetic self-test must pass before real data is touched.
  - Schema is confirmed from the actual files at runtime, not assumed.
  - All output goes to a file, never terminal-only.
  - No fix before named cause: if schema doesn't match expectations,
    this script fails loudly with a specific message rather than
    coercing or guessing.

CONFIRMED SCHEMA (from direct inspection of variant_distance_scores_v2.csv,
601 rows): columns = variant_id, gene, distance_score, n_missing_transitions,
policy_action, function_class. ALL 601 rows are gene=TP53, function_class=VUS.
This file contains ONLY VUS — no benign/deleterious/intermediate rows.
The 324-row 'complete' subset (n_missing_transitions == 0) has
distance_score mean = 5.810040, matching the preliminary findings doc
exactly — confirms this is the correct VUS source file.

ASSUMED (NOT YET CONFIRMED) SCHEMA: variant_distance_scores_v1.csv is
expected to hold the tri-class (deleterious/intermediate/benign) scored
population referenced in the preliminary findings table (deleterious
n=1220, intermediate n=1607, benign n=1282). This script checks that
assumption at runtime and fails with a clear message if the expected
columns or function_class values are not found — it does NOT silently
substitute or reconstruct missing data.
"""

import os

# Windows threading fix — must precede any numeric imports.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Scripts default to their own folder, matching run_pipeline.py's convention.
DATA_DIR = Path(__file__).resolve().parent

V1_PATH = DATA_DIR / "variant_distance_scores_v1.csv"
V2_PATH = DATA_DIR / "variant_distance_scores_v2.csv"
OUTPUT_PATH = DATA_DIR / ".." / "writing" / "vus_significance_test_results_v1.md"


# ---------------------------------------------------------------------------
# Rank-biserial effect size helper
# ---------------------------------------------------------------------------
def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """
    Rank-biserial correlation from a Mann-Whitney U statistic.
    r = 1 - (2U) / (n1 * n2), ranges [-1, 1].
    Sign convention here: positive r means the *first* sample
    (group1, as passed to mannwhitneyu) tends to have larger values.
    """
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


# ---------------------------------------------------------------------------
# Synthetic self-test — MUST pass before real data is touched
# ---------------------------------------------------------------------------
def run_synthetic_self_test() -> None:
    rng = np.random.default_rng(seed=42)

    # Known, well-separated synthetic populations mirroring real scale.
    benign_synth = rng.normal(loc=5.5, scale=0.8, size=1200)
    deleterious_synth = rng.normal(loc=6.5, scale=0.9, size=1200)
    vus_synth = rng.normal(loc=5.6, scale=0.85, size=300)  # deliberately near benign

    # VUS vs benign: should NOT be strongly separated (small effect expected)
    u_vb, p_vb = stats.mannwhitneyu(
        vus_synth, benign_synth, alternative="two-sided"
    )
    r_vb = rank_biserial(u_vb, len(vus_synth), len(benign_synth))

    # VUS vs deleterious: should be strongly separated (large effect expected)
    u_vd, p_vd = stats.mannwhitneyu(
        vus_synth, deleterious_synth, alternative="two-sided"
    )
    r_vd = rank_biserial(u_vd, len(vus_synth), len(deleterious_synth))

    assert p_vd < 0.001, (
        f"SELF-TEST FAILED: synthetic VUS-vs-deleterious p={p_vd:.4g} "
        f"is not small; separated synthetic populations should be "
        f"clearly significant. Do not trust real-data results until "
        f"this passes."
    )
    assert abs(r_vd) > 0.3, (
        f"SELF-TEST FAILED: synthetic VUS-vs-deleterious effect size "
        f"r={r_vd:.4f} is too small for a deliberately separated "
        f"synthetic population (means 5.6 vs 6.5)."
    )
    # VUS-vs-benign in the synthetic case is a weak/near-null comparison
    # by construction (means 5.6 vs 5.5) — just confirm the test runs
    # and produces a sane, much smaller effect size than the deleterious case.
    assert abs(r_vb) < abs(r_vd), (
        f"SELF-TEST FAILED: synthetic VUS-vs-benign effect size "
        f"(r={r_vb:.4f}) should be smaller in magnitude than "
        f"VUS-vs-deleterious (r={r_vd:.4f}) given the construction "
        f"of the synthetic populations."
    )

    print("[SELF-TEST PASSED] Synthetic Mann-Whitney behaves as expected:")
    print(f"  VUS vs benign (synthetic):      U={u_vb:.1f}, p={p_vb:.4g}, r={r_vb:.4f}")
    print(f"  VUS vs deleterious (synthetic): U={u_vd:.1f}, p={p_vd:.4g}, r={r_vd:.4f}")
    print()


# ---------------------------------------------------------------------------
# Schema-confirmed data loading
# ---------------------------------------------------------------------------
def load_vus_scores() -> np.ndarray:
    if not V2_PATH.exists():
        sys.exit(
            f"FATAL: {V2_PATH} not found. Cannot proceed without confirming "
            f"the VUS score file is in the expected location."
        )

    df = pd.read_csv(V2_PATH)

    required_cols = {
        "variant_id", "gene", "distance_score",
        "n_missing_transitions", "policy_action", "function_class",
    }
    missing = required_cols - set(df.columns)
    if missing:
        sys.exit(
            f"FATAL: {V2_PATH} is missing expected columns {missing}. "
            f"Actual columns: {list(df.columns)}. "
            f"Per project rule, schema must be confirmed from the real file "
            f"before this script proceeds — fix the mismatch, don't patch "
            f"around it here."
        )

    if not (df["gene"] == "TP53").all():
        sys.exit(
            f"FATAL: {V2_PATH} contains non-TP53 rows "
            f"({(df['gene'] != 'TP53').sum()} of {len(df)}). This script "
            f"assumes a TP53-only VUS file; if scope has expanded, this "
            f"script needs an explicit gene filter added, not a silent one."
        )

    complete = df[df["policy_action"] == "complete"]
    vus_scores = complete["distance_score"].to_numpy()

    if len(vus_scores) != 324:
        print(
            f"WARNING: expected 324 complete-scoring VUS per Day 44 "
            f"summary, found {len(vus_scores)}. Proceeding, but note this "
            f"discrepancy in tonight's RESEARCH_LOG.md — do not silently "
            f"treat it as unchanged."
        )

    if np.isnan(vus_scores).any():
        sys.exit(
            f"FATAL: {len(vus_scores)}-row 'complete' VUS subset contains "
            f"NaN distance_score values. policy_action == 'complete' should "
            f"guarantee a real score. Named-cause investigation required "
            f"before proceeding."
        )

    return vus_scores


def load_reference_classes() -> tuple[np.ndarray, np.ndarray]:
    if not V1_PATH.exists():
        sys.exit(
            f"FATAL: {V1_PATH} not found. This script expects the "
            f"tri-class (deleterious/intermediate/benign) scored "
            f"population here, per the memory of key pipeline files. "
            f"variant_distance_scores_v2.csv contains ONLY VUS rows "
            f"(confirmed by direct inspection: 601/601 rows are "
            f"gene=TP53, function_class=VUS) — the benign and "
            f"deleterious arrays must come from a different file. "
            f"If v1 is not the correct file, locate the correct one "
            f"and update V1_PATH above before rerunning. Do not guess "
            f"or reconstruct these arrays from summary statistics."
        )

    df = pd.read_csv(V1_PATH)

    required_cols = {"distance_score", "function_class"}
    missing = required_cols - set(df.columns)
    if missing:
        sys.exit(
            f"FATAL: {V1_PATH} is missing expected columns {missing}. "
            f"Actual columns: {list(df.columns)}. Confirm this is the "
            f"correct reference file before proceeding — do not adapt "
            f"this script to a different schema without understanding "
            f"why it differs from what was assumed."
        )

    if "gene" in df.columns:
        df = df[df["gene"] == "TP53"]

    benign = df.loc[
        df["function_class"].str.lower() == "benign", "distance_score"
    ].dropna().to_numpy()
    deleterious = df.loc[
        df["function_class"].str.lower() == "deleterious", "distance_score"
    ].dropna().to_numpy()

    if len(benign) == 0 or len(deleterious) == 0:
        found_classes = sorted(df["function_class"].dropna().unique().tolist())
        sys.exit(
            f"FATAL: could not find non-empty 'benign' and 'deleterious' "
            f"groups in {V1_PATH}. function_class values found: "
            f"{found_classes}. Named-cause investigation required — "
            f"the value spelling/casing may differ from what this script "
            f"assumes ('benign', 'deleterious')."
        )

    if len(benign) != 1282:
        print(
            f"WARNING: expected n=1282 benign per preliminary findings "
            f"table, found {len(benign)}. Note discrepancy in "
            f"RESEARCH_LOG.md."
        )
    if len(deleterious) != 1220:
        print(
            f"WARNING: expected n=1220 deleterious per preliminary "
            f"findings table, found {len(deleterious)}. Note discrepancy "
            f"in RESEARCH_LOG.md."
        )

    return benign, deleterious


# ---------------------------------------------------------------------------
# Real-data test + report
# ---------------------------------------------------------------------------
def run_real_data_tests(vus, benign, deleterious) -> str:
    lines = []
    lines.append("# VUS Significance Test Results — v1\n")
    lines.append(
        "Formal Mann-Whitney U tests on the raw per-variant `distance_score` "
        "array, replacing the summary-statistics-only comparison in "
        "`clinvar_vus_preliminary_findings_v1.md`.\n"
    )

    lines.append("## Group sizes and medians\n")
    lines.append("| group | n | mean | median |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| VUS (complete) | {len(vus)} | {np.mean(vus):.5f} | {np.median(vus):.5f} |"
    )
    lines.append(
        f"| benign | {len(benign)} | {np.mean(benign):.5f} | {np.median(benign):.5f} |"
    )
    lines.append(
        f"| deleterious | {len(deleterious)} | {np.mean(deleterious):.5f} | "
        f"{np.median(deleterious):.5f} |\n"
    )

    results_table = ["| comparison | alternative | U | p | rank-biserial r |",
                      "|---|---|---|---|---|"]

    test_specs = [
        ("VUS vs benign", vus, benign, "two-sided"),
        ("VUS vs benign", vus, benign, "greater"),   # directional: VUS > benign
        ("VUS vs deleterious", vus, deleterious, "two-sided"),
        ("VUS vs deleterious", vus, deleterious, "less"),  # directional: VUS < deleterious
    ]

    computed = {}
    for label, group1, group2, alt in test_specs:
        u_stat, p_val = stats.mannwhitneyu(group1, group2, alternative=alt)
        r = rank_biserial(u_stat, len(group1), len(group2))
        results_table.append(
            f"| {label} | {alt} | {u_stat:.1f} | {p_val:.4g} | {r:.4f} |"
        )
        computed[(label, alt)] = (u_stat, p_val, r)

    lines.append("## Test results\n")
    lines.extend(results_table)
    lines.append("")

    # Interpretation — numbers only, not the final verdict (that's Block 4).
    _, p_vb_two, r_vb = computed[("VUS vs benign", "two-sided")]
    _, p_vd_two, r_vd = computed[("VUS vs deleterious", "two-sided")]

    lines.append("## Interpretation (numbers only — final verdict is Block 4)\n")
    interp = []
    interp.append(
        f"VUS vs. benign: two-sided p = {p_vb_two:.4g}, rank-biserial r = "
        f"{r_vb:.4f}. "
        + (
            "This is statistically significant"
            if p_vb_two < 0.05
            else "This does not reach significance"
        )
        + f" at alpha=0.05, with a "
        + (
            "small"
            if abs(r_vb) < 0.1
            else "small-to-moderate"
            if abs(r_vb) < 0.3
            else "moderate-to-large"
        )
        + " effect size."
    )
    interp.append(
        f"VUS vs. deleterious: two-sided p = {p_vd_two:.4g}, rank-biserial r = "
        f"{r_vd:.4f}. "
        + (
            "This is statistically significant"
            if p_vd_two < 0.05
            else "This does not reach significance"
        )
        + f" at alpha=0.05, with a "
        + (
            "small"
            if abs(r_vd) < 0.1
            else "small-to-moderate"
            if abs(r_vd) < 0.3
            else "moderate-to-large"
        )
        + " effect size."
    )
    interp.append(
        "These numbers alone do not settle CONFIRMED vs. NOT CONFIRMED — "
        "that requires folding in the Block 2 coverage-skew check before "
        "writing `clinvar_vus_final_findings_v1.md`."
    )
    lines.append(" ".join(interp))
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    print("Running synthetic self-test...")
    run_synthetic_self_test()

    print("Loading VUS scores from variant_distance_scores_v2.csv...")
    vus = load_vus_scores()
    print(f"  Loaded {len(vus)} complete-scoring VUS.\n")

    print("Loading reference classes from variant_distance_scores_v1.csv...")
    benign, deleterious = load_reference_classes()
    print(f"  Loaded {len(benign)} benign, {len(deleterious)} deleterious.\n")

    print("Running real-data Mann-Whitney tests...")
    report = run_real_data_tests(vus, benign, deleterious)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(f"Results written to {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()