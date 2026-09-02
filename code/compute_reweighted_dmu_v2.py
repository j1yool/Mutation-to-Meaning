"""
compute_reweighted_dmu_v2.py

Day 49 Block 3 rerun of compute_reweighted_dmu_v1.py with ONE change:
COMPARATOR_GENE default flipped from "TP53" to None (pooled comparator).

Per v1's own docstring, this branch already existed and was flagged as an
open assumption -- v1's run_real_data() already handles COMPARATOR_GENE=None
via `comparator = canonical if COMPARATOR_GENE is None else ...`. This script
does not add that logic; it flips the config value and adds ONE thing v1
never actually tested: the comparator-SELECTION logic itself. v1's synthetic
self-test validates the D(mu) math transform (zero/max/monotonicity/weight-
sum/T4-marginal) but never exercised the TP53-only vs. pooled branch. That
branch is extracted into select_comparator_groups() below (identical logic,
just isolated so it's testable without touching real files) and one new
synthetic check is added for it, per the "extend minimally, don't rewrite"
rule.

CORRECTION vs. the Day 49 schedule's assumption: there is no separate
"pooled ClinVar variant table." COMPARATOR_GENE=None does not mean a
different input file -- INPUT_PATH is unchanged (data/variant_layer_features_v2.csv).
That file already has a GENE_COL with multiple gene values; "pooled" means
not filtering canonical[GENE_COL] == "TP53", nothing else changes about
where the data comes from.

Everything else (weights, O_max, T1 exclusion, schema, dropna behavior) is
carried over from v1 unmodified -- per the project's supersede-don't-append
rule, this is a new versioned file, not an edit to v1.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# ── Locked constants (unchanged from v1) ─────────────────────────────────
W2, W3, W4 = 0.5767, 0.3760, 0.0473
O_MAX = 50

# ── Confirmed real column names (unchanged from v1) ──────────────────────
Q2_COL = "q_2"
Q3_COL = "q_3"
Q4_COL = "q_4"
CLASS_COL = "function_class"
GENE_COL = "gene"
CANONICAL_COL = "is_canonical_source"

INPUT_PATH = "data/variant_layer_features_v2.csv"  # SAME file as v1 -- see module docstring
OUTPUT_PATH = "data/dmu_reweighted_scores_pooled_v1.csv"  # new file, not overwriting v1's output

# ── The one change this script makes ──────────────────────────────────────
COMPARATOR_GENE = None  # v1 default was "TP53"; this rerun pools across all genes present

REQUIRED_COLS = [GENE_COL, CANONICAL_COL, Q2_COL, Q3_COL, Q4_COL, CLASS_COL]


# ── Core transform (unchanged from v1) ────────────────────────────────────
def s_transform(q):
    """Log-compression transform, locked from Day 5/14: s = ln(1 + (O_max-1)*q)."""
    q = np.asarray(q, dtype=float)
    if np.any((q < 0) | (q > 1)):
        sys.exit(f"FATAL: q values outside [0,1] range detected. "
                  f"min={np.nanmin(q)}, max={np.nanmax(q)}. Not proceeding.")
    return np.log(1 + (O_MAX - 1) * q)


def compute_dmu_reweighted(q2, q3, q4):
    """Reweighted D(mu) = w2*s(q2) + w3*s(q3) + w4*s(q4). T1 excluded (see v1 docstring)."""
    return W2 * s_transform(q2) + W3 * s_transform(q3) + W4 * s_transform(q4)


# ── Comparator-group selection (extracted from v1's run_real_data body,
#    identical logic, isolated so the self-test can exercise it) ─────────
def select_comparator_groups(canonical_df, comparator_gene):
    """
    Given the already-canonical-filtered dataframe, return (benign_rows, del_rows)
    for the comparator group. comparator_gene=None pools across every gene
    present in canonical_df; a string value restricts to that gene only.
    This is the exact logic v1 had inline -- only the input dataframe/gene
    are now parameters instead of module-level globals, so it can be tested
    on synthetic data without touching real files.
    """
    comparator = canonical_df if comparator_gene is None else canonical_df[canonical_df[GENE_COL] == comparator_gene]
    benign_rows = comparator[comparator[CLASS_COL] == "benign"].copy()
    del_rows = comparator[comparator[CLASS_COL] == "deleterious"].copy()
    return benign_rows, del_rows


# ── Synthetic self-test (v1's five checks, unchanged, plus one new check) ─
def synthetic_self_test():
    # --- v1's original five checks, verbatim, unchanged ---
    result_zero = compute_dmu_reweighted(0, 0, 0)
    assert abs(result_zero - 0.0) < 1e-9, \
        f"FATAL: zero-input case failed, expected 0.0, got {result_zero}"

    expected_max = np.log(50) * (W2 + W3 + W4)
    result_max = compute_dmu_reweighted(1, 1, 1)
    assert abs(result_max - expected_max) < 1e-6, \
        f"FATAL: max-input case failed, expected {expected_max}, got {result_max}"

    low = compute_dmu_reweighted(0.2, 0.3, 0.3)
    high = compute_dmu_reweighted(0.9, 0.3, 0.3)
    assert low < high, f"FATAL: non-monotonic in q2, low={low}, high={high}"

    x = 0.4
    single = s_transform(x)
    combined = compute_dmu_reweighted(x, x, x)
    weight_sum_check = combined / single
    assert abs(weight_sum_check - (W2 + W3 + W4)) < 1e-6, \
        f"FATAL: weight sum inconsistency, expected {W2+W3+W4}, got {weight_sum_check}"

    base = compute_dmu_reweighted(0.5, 0.5, 0.0)
    with_t4 = compute_dmu_reweighted(0.5, 0.5, 1.0)
    marginal_t4 = with_t4 - base
    expected_marginal_t4 = W4 * np.log(50)
    assert abs(marginal_t4 - expected_marginal_t4) < 1e-6, \
        f"FATAL: T4 marginal contribution mismatch, expected {expected_marginal_t4:.4f}, got {marginal_t4:.4f}"
    marginal_t2 = compute_dmu_reweighted(1.0, 0.5, 0.5) - compute_dmu_reweighted(0.0, 0.5, 0.5)
    marginal_t3 = compute_dmu_reweighted(0.5, 1.0, 0.5) - compute_dmu_reweighted(0.5, 0.0, 0.5)
    assert marginal_t4 < marginal_t3 < marginal_t2, \
        (f"FATAL: expected marginal ordering T4 < T3 < T2 given weight ordering, "
         f"got T2={marginal_t2:.4f}, T3={marginal_t3:.4f}, T4={marginal_t4:.4f}")

    # --- NEW: comparator-group selection check (the actual thing this
    #     rerun changes). Six synthetic rows: TP53 VUS/benign/deleterious
    #     (all canonical), BRCA1 benign/deleterious (canonical), and one
    #     TP53 benign row marked NON-canonical to confirm the canonical
    #     filter is still applied upstream of comparator selection. ---
    synthetic_df = pd.DataFrame({
        GENE_COL:      ["TP53", "TP53", "TP53",  "BRCA1", "BRCA1",      "TP53"],
        CANONICAL_COL: ["True", "True", "True",  "True",  "True",       "False"],
        CLASS_COL:     ["VUS",  "benign", "deleterious", "benign", "deleterious", "benign"],
        Q2_COL: [0.5] * 6, Q3_COL: [0.5] * 6, Q4_COL: [0.5] * 6,
    })
    canonical_synth = synthetic_df[synthetic_df[CANONICAL_COL].astype(str) == "True"].copy()
    assert len(canonical_synth) == 5, \
        f"FATAL: canonical filter on synthetic data failed, expected 5 rows, got {len(canonical_synth)}"

    benign_tp53, del_tp53 = select_comparator_groups(canonical_synth, "TP53")
    assert len(benign_tp53) == 1 and len(del_tp53) == 1, \
        (f"FATAL: TP53-only comparator selection wrong on synthetic data, "
         f"expected benign=1/del=1, got benign={len(benign_tp53)}/del={len(del_tp53)}")

    benign_pooled, del_pooled = select_comparator_groups(canonical_synth, None)
    assert len(benign_pooled) == 2 and len(del_pooled) == 2, \
        (f"FATAL: pooled (COMPARATOR_GENE=None) comparator selection wrong on synthetic data, "
         f"expected benign=2/del=2 (TP53+BRCA1), got benign={len(benign_pooled)}/del={len(del_pooled)}")

    print("Synthetic self-test PASSED. v1's five math checks plus the new "
          "comparator-selection check (TP53-only=1/1, pooled=2/2) all succeeded.")


# ── Schema confirmation — no guessing column names (unchanged from v1) ──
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


# ── Real-data run ─────────────────────────────────────────────────────────
def run_real_data():
    df = load_and_validate(INPUT_PATH, REQUIRED_COLS)

    canonical = df[df[CANONICAL_COL].astype(str) == "True"].copy()

    vus_rows = canonical[
        (canonical[GENE_COL] == "TP53") & (canonical[CLASS_COL] == "VUS")
    ].copy()

    benign_rows, del_rows = select_comparator_groups(canonical, COMPARATOR_GENE)

    if len(vus_rows) == 0 or len(benign_rows) == 0 or len(del_rows) == 0:
        sys.exit(
            f"FATAL: one or more groups empty after filtering. "
            f"VUS={len(vus_rows)}, benign={len(benign_rows)}, deleterious={len(del_rows)}. "
            f"Not proceeding."
        )

    # Report the ACTUAL genes present in the pooled comparator rather than
    # assuming it's only TP53+BRCA1 -- v1's docstring assumed two genes;
    # this confirms it against the real data instead.
    if COMPARATOR_GENE is None:
        genes_in_comparator = sorted(pd.concat([benign_rows[GENE_COL], del_rows[GENE_COL]]).unique().tolist())
        print(f"NOTE: pooled comparator (COMPARATOR_GENE=None) actually spans "
              f"{len(genes_in_comparator)} gene(s): {genes_in_comparator}")

    out_cols = [GENE_COL, CLASS_COL, Q2_COL, Q3_COL, Q4_COL]
    groups = {}
    for name, g in [("VUS", vus_rows), ("benign", benign_rows), ("deleterious", del_rows)]:
        before = len(g)
        g = g.dropna(subset=[Q2_COL, Q3_COL, Q4_COL])
        after = len(g)
        if after < before:
            print(f"NOTE: dropped {before - after} {name} rows with missing q_2/q_3/q_4.")
        g = g.copy()
        g["dmu_reweighted"] = compute_dmu_reweighted(g[Q2_COL], g[Q3_COL], g[Q4_COL])
        groups[name] = g

    combined = pd.concat([
        groups["VUS"][out_cols + ["dmu_reweighted"]].assign(variant_class="VUS"),
        groups["benign"][out_cols + ["dmu_reweighted"]].assign(variant_class="benign"),
        groups["deleterious"][out_cols + ["dmu_reweighted"]].assign(variant_class="deleterious"),
    ])
    combined.to_csv(OUTPUT_PATH, index=False)

    u_benign, p_benign = mannwhitneyu(
        groups["VUS"]["dmu_reweighted"], groups["benign"]["dmu_reweighted"], alternative="two-sided"
    )
    u_del, p_del = mannwhitneyu(
        groups["VUS"]["dmu_reweighted"], groups["deleterious"]["dmu_reweighted"], alternative="two-sided"
    )

    comparator_label = "TP53-only" if COMPARATOR_GENE == "TP53" else "pooled (all genes)" if COMPARATOR_GENE is None else COMPARATOR_GENE

    print(f"\nReweighted D(mu) — TP53 canonical-source VUS vs {comparator_label} benign/deleterious")
    print(f"n={len(groups['VUS'])} VUS, n={len(groups['benign'])} benign, "
          f"n={len(groups['deleterious'])} deleterious")
    print(f"Group means: VUS={groups['VUS']['dmu_reweighted'].mean():.4f}, "
          f"benign={groups['benign']['dmu_reweighted'].mean():.4f}, "
          f"deleterious={groups['deleterious']['dmu_reweighted'].mean():.4f}")
    print(f"Mann-Whitney VUS vs benign:      U={u_benign:.1f}, p={p_benign:.4g}")
    print(f"Mann-Whitney VUS vs deleterious: U={u_del:.1f}, p={p_del:.4g}")
    print(f"\nTP53-only (Day 48) comparison: VUS vs benign p=0.000225")
    print(f"Equal-weight (Day 45) comparison: VUS vs benign p=0.6966, "
          f"VUS vs deleterious p=1.77e-21")
    print(f"\nWrote per-variant scores to {OUTPUT_PATH}")
    print(f"\nDo NOT interpret agreement/disagreement here automatically -- write the "
          f"comparison verdict by hand in vus_verdict_reweighted_v2.md, unhedged first line, "
          f"per Block 4.")


if __name__ == "__main__":
    synthetic_self_test()
    print("\nSelf-test passed. Proceeding to real-data run.\n")
    run_real_data()