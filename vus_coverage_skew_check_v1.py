"""
vus_coverage_skew_check_v1.py

Day 45, Block 2 — Mutation-to-Meaning Distance.

Purpose: determine whether the 324 complete-scoring VUS (structurally
covered by 1TUP, residues 94-289) differ systematically from the 277
flag_undefined VUS (outside that coverage window) on any available
feature — primarily protein position, secondarily consequence category.
If they differ systematically, Block 1's significance result may be a
structural-coverage artifact rather than a genuine distance-to-meaning
finding, and the Block 4 verdict needs that caveat.

Per standing project rules:
  - Synthetic self-test must pass before real data is touched, covering
    BOTH the no-skew case (test should NOT flag skew) and the deliberate-
    skew case (test SHOULD flag skew) — a self-test that only checks one
    direction can't tell you the test actually discriminates.
  - Schema is confirmed from the actual files at runtime, not assumed.
  - All output goes to a file, never terminal-only.
  - No fix before named cause: on any schema mismatch or merge failure,
    this script exits with a specific diagnostic message rather than
    guessing or silently dropping rows.

SCHEMA STATUS: variant_distance_scores_v2.csv is CONFIRMED (601 rows,
gene=TP53, function_class=VUS, policy_action in {complete, flag_undefined}
— verified directly). variant_layer_features_v2.csv (NOT v1) is the
CONFIRMED source for VUS position/consequence — named by reading
merge_clinvar_tp53_vus_v1.py directly: that script loads
variant_layer_features_v1.csv (MaveDB-only, no ClinVar rows) as a base,
concatenates the 601 parsed ClinVar VUS rows onto it, and writes the
result to variant_layer_features_v2.csv. v1 was never touched — it will
never contain ClinVar rows by the merge script's own design. Columns per
OUTPUT_COLUMNS in that script: variant_id, gene, condition,
is_canonical_source, source_file, consequence, position, raw_score,
q_1, q_2, q_3, q_4, function_class, n_missing_transitions.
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

DATA_DIR = Path(__file__).resolve().parent

V2_PATH = DATA_DIR / "variant_distance_scores_v2.csv"
FEATURES_PATH = DATA_DIR / "variant_layer_features_v2.csv"
OUTPUT_PATH = DATA_DIR / ".." / "writing" / "vus_coverage_skew_v1.md"

COVERAGE_MIN = 94
COVERAGE_MAX = 289


# ---------------------------------------------------------------------------
# Effect size helper (reused from Block 1 pattern)
# ---------------------------------------------------------------------------
def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


# ---------------------------------------------------------------------------
# Synthetic self-test — MUST pass before real data is touched.
# Tests BOTH directions: no-skew should NOT flag, deliberate-skew SHOULD flag.
# ---------------------------------------------------------------------------
def run_synthetic_self_test() -> None:
    rng = np.random.default_rng(seed=7)

    # --- Scenario A: coverage flag assigned RANDOMLY, independent of position.
    n = 2000
    position_a = rng.uniform(1, 393, size=n)
    flag_a = rng.choice(["complete", "flag_undefined"], size=n, p=[0.5, 0.5])
    pos_complete_a = position_a[flag_a == "complete"]
    pos_undefined_a = position_a[flag_a == "flag_undefined"]

    ks_stat_a, ks_p_a = stats.ks_2samp(pos_complete_a, pos_undefined_a)
    u_a, p_a = stats.mannwhitneyu(
        pos_complete_a, pos_undefined_a, alternative="two-sided"
    )
    r_a = rank_biserial(u_a, len(pos_complete_a), len(pos_undefined_a))

    assert ks_p_a > 0.01, (
        f"SELF-TEST FAILED: no-skew synthetic scenario produced KS "
        f"p={ks_p_a:.4g}, suggesting the test flags skew even when none "
        f"exists by construction. Do not trust real-data results until "
        f"this passes."
    )
    assert p_a > 0.01, (
        f"SELF-TEST FAILED: no-skew synthetic scenario produced MWU "
        f"p={p_a:.4g}, suggesting the test flags skew even when none "
        f"exists by construction."
    )
    assert abs(r_a) < 0.1, (
        f"SELF-TEST FAILED: no-skew synthetic effect size r={r_a:.4f} is "
        f"larger than expected for a randomly-assigned flag."
    )

    # --- Scenario B: coverage flag deliberately correlated with position —
    # flag_undefined concentrated outside the 94-289 window, mimicking the
    # real 1TUP structural coverage boundary. This produces a BIMODAL
    # flag_undefined distribution (low tail + high tail straddling a
    # central 'complete' band), which is a non-monotonic alternative.
    # IMPORTANT: Mann-Whitney U tests stochastic dominance (a location/rank
    # shift) and has LOW POWER against this specific bimodal-vs-central
    # shape difference — a symmetric two-tailed exclusion can rank-cancel
    # even though the distributions are clearly different. Discovered this
    # empirically while building this self-test: MWU alone gave p=0.55 on
    # a constructed case where the flag deterministically follows position.
    # Kolmogorov-Smirnov (sensitive to ANY distributional difference, not
    # just a shift) is the correct primary test for this shape of
    # alternative, so this script uses KS as the gating test for the
    # position comparison and reports MWU alongside as a secondary,
    # location-specific statistic — not as the pass/fail criterion.
    position_b = rng.uniform(1, 393, size=n)
    flag_b = np.where(
        (position_b >= COVERAGE_MIN) & (position_b <= COVERAGE_MAX),
        "complete",
        "flag_undefined",
    )
    pos_complete_b = position_b[flag_b == "complete"]
    pos_undefined_b = position_b[flag_b == "flag_undefined"]

    ks_stat_b, ks_p_b = stats.ks_2samp(pos_complete_b, pos_undefined_b)
    u_b, p_b = stats.mannwhitneyu(
        pos_complete_b, pos_undefined_b, alternative="two-sided"
    )
    r_b = rank_biserial(u_b, len(pos_complete_b), len(pos_undefined_b))

    assert ks_p_b < 0.001, (
        f"SELF-TEST FAILED: deliberate-skew synthetic scenario produced "
        f"KS p={ks_p_b:.4g}, which should be strongly significant given "
        f"position deterministically decides the flag by construction. "
        f"(MWU on the same data gave p={p_b:.4g} — MWU is known to have "
        f"low power here; KS is the gating test.)"
    )
    assert ks_stat_b > 0.3, (
        f"SELF-TEST FAILED: deliberate-skew synthetic KS statistic "
        f"D={ks_stat_b:.4f} is too small given a deterministic "
        f"position-flag relationship."
    )

    # --- Categorical (chi-square) self-test, same two-scenario logic,
    # for the consequence-category comparison used on real data.
    categories = ["missense", "nonsense", "synonymous", "splice_region"]

    # No skew: category drawn independent of flag.
    cats_nc = rng.choice(categories, size=n, p=[0.6, 0.15, 0.15, 0.1])
    flag_nc = rng.choice(["complete", "flag_undefined"], size=n, p=[0.5, 0.5])
    table_nc = pd.crosstab(cats_nc, flag_nc)
    chi2_nc, p_chi_nc, _, _ = stats.chi2_contingency(table_nc)

    assert p_chi_nc > 0.01, (
        f"SELF-TEST FAILED: no-skew synthetic chi-square produced "
        f"p={p_chi_nc:.4g}; category and flag were generated independently "
        f"and should not show significant association."
    )

    # Skew: category distribution shifts sharply depending on flag.
    cats_skew = []
    flag_skew = rng.choice(["complete", "flag_undefined"], size=n, p=[0.5, 0.5])
    for f in flag_skew:
        if f == "complete":
            cats_skew.append(rng.choice(categories, p=[0.8, 0.05, 0.1, 0.05]))
        else:
            cats_skew.append(rng.choice(categories, p=[0.2, 0.4, 0.1, 0.3]))
    table_skew = pd.crosstab(pd.Series(cats_skew), pd.Series(flag_skew))
    chi2_skew, p_chi_skew, _, _ = stats.chi2_contingency(table_skew)

    assert p_chi_skew < 0.001, (
        f"SELF-TEST FAILED: deliberate-skew synthetic chi-square produced "
        f"p={p_chi_skew:.4g}, which should be strongly significant given "
        f"category distributions were deliberately built to differ by flag."
    )

    print("[SELF-TEST PASSED] Position (KS, gating; MWU, secondary) and "
          "category (chi-square) skew tests correctly discriminate no-skew "
          "vs. deliberate-skew synthetic scenarios:")
    print(f"  Position KS,  no skew:     p={ks_p_a:.4g}, D={ks_stat_a:.4f}  (expected: not significant)")
    print(f"  Position KS,  deliberate:  p={ks_p_b:.4g}, D={ks_stat_b:.4f}  (expected: significant)")
    print(f"  Position MWU, no skew:     p={p_a:.4g}, r={r_a:.4f}  (expected: not significant)")
    print(f"  Position MWU, deliberate:  p={p_b:.4g}, r={r_b:.4f}  (informational only — MWU has low power vs. this bimodal alternative)")
    print(f"  Category,     no skew:     p={p_chi_nc:.4g}  (expected: not significant)")
    print(f"  Category,     deliberate:  p={p_chi_skew:.4g}  (expected: significant)")
    print()


# ---------------------------------------------------------------------------
# Schema-confirmed data loading
# ---------------------------------------------------------------------------
def load_vus_flags() -> pd.DataFrame:
    """VUS variant_id + policy_action ('complete' vs 'flag_undefined') from
    the already-confirmed v2 file."""
    if not V2_PATH.exists():
        sys.exit(f"FATAL: {V2_PATH} not found.")

    df = pd.read_csv(V2_PATH)
    required = {"variant_id", "gene", "policy_action", "function_class"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(
            f"FATAL: {V2_PATH} missing expected columns {missing}. "
            f"Actual columns: {list(df.columns)}."
        )

    if not (df["gene"] == "TP53").all() or not (df["function_class"] == "VUS").all():
        sys.exit(
            f"FATAL: {V2_PATH} contains rows outside gene=TP53 / "
            f"function_class=VUS. This script assumes the file is "
            f"TP53-VUS-only, as confirmed in Block 1 — if that's changed, "
            f"this needs an explicit filter, not a silent assumption."
        )

    return df[["variant_id", "policy_action"]].copy()


def load_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        sys.exit(
            f"FATAL: {FEATURES_PATH} not found. This is the merge script's "
            f"actual output file (v1 + ClinVar VUS rows concatenated), per "
            f"merge_clinvar_tp53_vus_v1.py — variant_layer_features_v1.csv "
            f"will NOT contain ClinVar rows by that script's own design, so "
            f"do not fall back to v1 if v2 is missing. If v2 hasn't been "
            f"generated yet, rerun merge_clinvar_tp53_vus_v1.py first."
        )

    df = pd.read_csv(FEATURES_PATH)

    required = {"variant_id", "gene", "position", "consequence"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(
            f"FATAL: {FEATURES_PATH} is missing expected columns {missing}. "
            f"Actual columns: {list(df.columns)}. Confirm schema before "
            f"proceeding — do not guess which column stands in for "
            f"'position' or 'consequence'."
        )

    if "gene" in df.columns:
        n_before = len(df)
        df = df[df["gene"] == "TP53"]
        if len(df) == 0:
            sys.exit(
                f"FATAL: filtering {FEATURES_PATH} to gene=='TP53' left 0 "
                f"rows (started with {n_before}). Check the actual gene "
                f"values present — spelling/casing may differ from 'TP53'."
            )

    return df


def merge_flags_and_features(flags: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    merged = flags.merge(features, on="variant_id", how="inner")

    n_flags = len(flags)
    n_merged = len(merged)
    if n_merged == 0:
        sys.exit(
            f"FATAL: merging VUS flags ({n_flags} rows) with layer "
            f"features on 'variant_id' produced 0 matches. The variant_id "
            f"formatting likely differs between the two files (e.g. "
            f"'clinvar:VCV...' vs a bare accession) — inspect both files' "
            f"variant_id columns directly before adjusting this script."
        )
    if n_merged < 0.9 * n_flags:
        print(
            f"WARNING: only {n_merged}/{n_flags} VUS variant_ids matched "
            f"between the two files ({n_merged / n_flags:.1%}). This is "
            f"below 90% — note this gap explicitly in RESEARCH_LOG.md, "
            f"since an unmatched subset could itself be a source of bias "
            f"in this analysis."
        )

    # Position must be numeric to run Mann-Whitney; fail loudly if not.
    non_numeric = pd.to_numeric(merged["position"], errors="coerce").isna()
    if non_numeric.any():
        bad_examples = merged.loc[non_numeric, ["variant_id", "position"]].head(5)
        sys.exit(
            f"FATAL: {non_numeric.sum()} rows have non-numeric 'position' "
            f"values after merge. Examples:\n{bad_examples.to_string()}\n"
            f"Confirm whether 'position' is meant to be purely numeric "
            f"(protein residue) before coercing or filtering these."
        )
    merged["position"] = pd.to_numeric(merged["position"])

    return merged


# ---------------------------------------------------------------------------
# Real-data skew tests + report
# ---------------------------------------------------------------------------
def run_real_data_tests(merged: pd.DataFrame) -> str:
    complete = merged[merged["policy_action"] == "complete"]
    undefined = merged[merged["policy_action"] == "flag_undefined"]

    lines = []
    lines.append("# VUS Coverage Skew Check — v1\n")
    lines.append(
        "Tests whether the 324 complete-scoring VUS differ systematically "
        "from the 277 flag_undefined VUS (outside 1TUP's 94-289 residue "
        "coverage) on position and consequence category. If they differ, "
        "Block 1's significance result may reflect coverage bias rather "
        "than a genuine distance-to-meaning pattern.\n"
    )

    lines.append(
        f"Merged rows: {len(merged)} (complete={len(complete)}, "
        f"flag_undefined={len(undefined)})\n"
    )

    # --- Position test ---
    lines.append("## Position distribution\n")
    lines.append("| group | n | mean position | median position |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| complete | {len(complete)} | {complete['position'].mean():.1f} | "
        f"{complete['position'].median():.1f} |"
    )
    lines.append(
        f"| flag_undefined | {len(undefined)} | "
        f"{undefined['position'].mean():.1f} | "
        f"{undefined['position'].median():.1f} |\n"
    )

    if len(complete) > 0 and len(undefined) > 0:
        ks_stat, ks_p = stats.ks_2samp(complete["position"], undefined["position"])
        u_pos, p_pos = stats.mannwhitneyu(
            complete["position"], undefined["position"], alternative="two-sided"
        )
        r_pos = rank_biserial(u_pos, len(complete), len(undefined))
        lines.append(
            f"Kolmogorov-Smirnov (primary — sensitive to any distributional "
            f"difference, including the bimodal split expected here): "
            f"D={ks_stat:.4f}, p={ks_p:.4g}.\n"
        )
        lines.append(
            f"Mann-Whitney (secondary — location/rank test; has low power "
            f"against a symmetric two-tailed exclusion, so a non-significant "
            f"MWU here does NOT rule out a real position skew): "
            f"U={u_pos:.1f}, p={p_pos:.4g}, rank-biserial r={r_pos:.4f}.\n"
        )
        pos_significant = ks_p < 0.05
    else:
        lines.append("Could not run position test — one group is empty.\n")
        pos_significant = None

    # Sanity check: flag_undefined should be ~entirely outside the coverage
    # window by construction (per reweighting_protocol_v1.md policy). This
    # confirms the flag itself is doing what it's supposed to before
    # interpreting any downstream skew finding.
    in_window_but_undefined = undefined[
        (undefined["position"] >= COVERAGE_MIN) & (undefined["position"] <= COVERAGE_MAX)
    ]
    lines.append(
        f"Sanity check: {len(in_window_but_undefined)} of {len(undefined)} "
        f"flag_undefined VUS fall INSIDE the 94-289 coverage window despite "
        f"being flagged undefined. "
        + (
            "This is unexpected and should be investigated at file/line "
            "level before trusting the coverage-boundary explanation — "
            "flag_undefined may be driven by something other than "
            "structural coverage for these variants."
            if len(in_window_but_undefined) > 0
            else "This is 0, consistent with flag_undefined being driven "
            "purely by the structural coverage boundary."
        )
        + "\n"
    )

    # --- Consequence category test ---
    lines.append("## Consequence category distribution\n")
    table = pd.crosstab(merged["consequence"], merged["policy_action"])
    try:
        lines.append(table.to_markdown())
    except ImportError:
        # 'tabulate' package may not be installed in the genomics env;
        # fall back to a plain-text table rather than crashing the run.
        lines.append("```\n" + table.to_string() + "\n```")
    lines.append("")

    if table.shape[0] >= 2 and table.shape[1] == 2:
        chi2, p_chi, dof, expected = stats.chi2_contingency(table)
        min_expected = expected.min()
        lines.append(
            f"\nChi-square test: chi2={chi2:.3f}, dof={dof}, p={p_chi:.4g}. "
            f"Minimum expected cell count = {min_expected:.2f}"
            + (
                " (below 5 — chi-square approximation may be unreliable "
                "for the sparsest categories; treat p-value as approximate)."
                if min_expected < 5
                else "."
            )
            + "\n"
        )
        cat_significant = p_chi < 0.05
    else:
        lines.append("\nCould not build a valid contingency table for chi-square test.\n")
        cat_significant = None
        p_chi = None

    # --- Overall interpretation ---
    lines.append("## Interpretation (numbers only — final verdict is Block 4)\n")
    verdict_bits = []
    if pos_significant is True:
        verdict_bits.append(
            "Position differs significantly between complete and "
            "flag_undefined VUS — consistent with a coverage-driven skew."
        )
    elif pos_significant is False:
        verdict_bits.append(
            "Position does NOT differ significantly between complete and "
            "flag_undefined VUS beyond what the coverage-boundary "
            "definition itself guarantees."
        )
    if cat_significant is True:
        verdict_bits.append(
            "Consequence category is significantly associated with "
            "coverage status — the two groups are not a random split on "
            "this feature."
        )
    elif cat_significant is False:
        verdict_bits.append(
            "Consequence category shows no significant association with "
            "coverage status."
        )
    verdict_bits.append(
        "This does not by itself confirm or rule out coverage-driven bias "
        "in the Block 1 distance-score result — position differing is "
        "expected by construction (that's what defines flag_undefined); "
        "the real question for Block 4 is whether any feature OTHER than "
        "position/coverage itself correlates with coverage status, which "
        "would indicate a confound rather than a tautology."
    )
    lines.append(" ".join(verdict_bits))
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    print("Running synthetic self-test...")
    run_synthetic_self_test()

    print("Loading VUS coverage flags from variant_distance_scores_v2.csv...")
    flags = load_vus_flags()
    print(f"  Loaded {len(flags)} VUS flag rows.\n")

    print("Loading layer features from variant_layer_features_v2.csv...")
    features = load_features()
    print(f"  Loaded {len(features)} TP53 feature rows.\n")

    print("Merging flags with features on variant_id...")
    merged = merge_flags_and_features(flags, features)
    print(f"  Merged to {len(merged)} rows.\n")

    print("Running real-data skew tests...")
    report = run_real_data_tests(merged)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(f"Results written to {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()