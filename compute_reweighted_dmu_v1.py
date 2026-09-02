"""
compute_reweighted_dmu_v1.py

Computes the reweighted Mutation-to-Meaning D(mu) score using logistic
coefficients derived from the Day 47 reweighting run (Branch A fired,
pooled TP53+BRCA1 canonical-source, n=7,771 benign/deleterious).

Locked weights (see mutation_distance/writing/reweighted_dmu_scheme_v1.md):
    beta_2 = 3.644 (SE 0.176)
    beta_3 = 2.376 (SE 0.123)
    beta_4 = 0.299 (SE 0.141)
    beta_sum = 6.319
    w2 = 0.5767, w3 = 0.3760, w4 = 0.0473

T1 is excluded: q_1 = 0.05 identically for all 28,715 rows (locked constant,
reconfirmed Day 47). An identical additive constant across every row cannot
shift a rank-based Mann-Whitney U result, so its inclusion/exclusion is an
algebraic no-op, not a data decision.

O_max = 50 (locked, unchanged from equal-weight formula).

SCHEMA NOTE (confirmed against real files, 2026-XX-XX):
    All q-values live in ONE file: variant_layer_features_v2.csv.
    Real column names: q_1, q_2, q_3, q_4 (not the placeholder names
    used in the Block 1 draft). Class column is function_class, values
    {VUS, benign, deleterious, intermediate, ''}. Canonical-source flag
    is is_canonical_source, stored as the STRING 'True'/'False'.
    variant_distance_scores_v2.csv is NOT used by this script — it has
    no q_1..q_4 columns and is a separate TP53-VUS-only output file
    with an empty distance_score column.

OPEN ASSUMPTION (flagged, not silently decided):
    The VUS-vs-benign/deleterious Mann-Whitney comparator groups are set
    to TP53-ONLY canonical benign/deleterious, to match the exact cohort
    sizes behind the Day 45 verdict (n=601 VUS, TP53 benign/deleterious).
    The reweighting COEFFICIENTS themselves were fit on pooled TP53+BRCA1
    canonical data per the Day 47 forward note -- that pooling is already
    baked into W2/W3/W4 and is not re-done here. If Day 45's comparator
    was actually pooled TP53+BRCA1, change COMPARATOR_GENE below to None
    and re-run.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# ── Locked constants ─────────────────────────────────────────────────────
W2, W3, W4 = 0.5767, 0.3760, 0.0473
O_MAX = 50

# ── Confirmed real column names ──────────────────────────────────────────
Q2_COL = "q_2"
Q3_COL = "q_3"
Q4_COL = "q_4"
CLASS_COL = "function_class"
GENE_COL = "gene"
CANONICAL_COL = "is_canonical_source"

INPUT_PATH = "data/variant_layer_features_v2.csv"
OUTPUT_PATH = "data/dmu_reweighted_scores_v1.csv"

# Flagged assumption -- see module docstring. Set to None to pool TP53+BRCA1
# for the comparator groups instead of restricting to TP53-only.
COMPARATOR_GENE = "TP53"

REQUIRED_COLS = [GENE_COL, CANONICAL_COL, Q2_COL, Q3_COL, Q4_COL, CLASS_COL]


# ── Core transform ───────────────────────────────────────────────────────
def s_transform(q):
    """Log-compression transform, locked from Day 5/14: s = ln(1 + (O_max-1)*q)."""
    q = np.asarray(q, dtype=float)
    if np.any((q < 0) | (q > 1)):
        sys.exit(f"FATAL: q values outside [0,1] range detected. "
                  f"min={np.nanmin(q)}, max={np.nanmax(q)}. Not proceeding.")
    return np.log(1 + (O_MAX - 1) * q)


def compute_dmu_reweighted(q2, q3, q4):
    """Reweighted D(mu) = w2*s(q2) + w3*s(q3) + w4*s(q4). T1 excluded (see module docstring)."""
    return W2 * s_transform(q2) + W3 * s_transform(q3) + W4 * s_transform(q4)


# ── Synthetic self-test (must pass before any real data is touched) ─────
def synthetic_self_test():
    # Zero input on all transitions -> D(mu) must be exactly 0.
    result_zero = compute_dmu_reweighted(0, 0, 0)
    assert abs(result_zero - 0.0) < 1e-9, \
        f"FATAL: zero-input case failed, expected 0.0, got {result_zero}"

    # Max input (q=1 on all transitions) -> D(mu) = ln(50) * (w2+w3+w4).
    expected_max = np.log(50) * (W2 + W3 + W4)
    result_max = compute_dmu_reweighted(1, 1, 1)
    assert abs(result_max - expected_max) < 1e-6, \
        f"FATAL: max-input case failed, expected {expected_max}, got {result_max}"

    # Monotonicity: increasing q2 alone, holding q3/q4 fixed, must strictly increase D(mu).
    low = compute_dmu_reweighted(0.2, 0.3, 0.3)
    high = compute_dmu_reweighted(0.9, 0.3, 0.3)
    assert low < high, f"FATAL: non-monotonic in q2, low={low}, high={high}"

    # Weight-sum sanity: with q2=q3=q4=x, D(mu) must equal s(x) * (w2+w3+w4).
    x = 0.4
    single = s_transform(x)
    combined = compute_dmu_reweighted(x, x, x)
    weight_sum_check = combined / single
    assert abs(weight_sum_check - (W2 + W3 + W4)) < 1e-6, \
        f"FATAL: weight sum inconsistency, expected {W2+W3+W4}, got {weight_sum_check}"

    # T4's marginal contribution across its full range must equal w4 * ln(50)
    # exactly (0.0473 * 3.912 = 0.1851), and must be the smallest of the three
    # transitions' full-range contributions given w4 << w2, w3.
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

    print("Synthetic self-test PASSED. All five checks (zero, max, monotonicity, "
          "weight-sum, T4-marginal) succeeded.")


# ── Schema confirmation — no guessing column names ──────────────────────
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

    comparator = canonical if COMPARATOR_GENE is None else canonical[canonical[GENE_COL] == COMPARATOR_GENE]
    benign_rows = comparator[comparator[CLASS_COL] == "benign"].copy()
    del_rows = comparator[comparator[CLASS_COL] == "deleterious"].copy()

    if len(vus_rows) == 0 or len(benign_rows) == 0 or len(del_rows) == 0:
        sys.exit(
            f"FATAL: one or more groups empty after filtering. "
            f"VUS={len(vus_rows)}, benign={len(benign_rows)}, deleterious={len(del_rows)}. "
            f"Not proceeding."
        )

    # Drop rows with any missing q_2/q_3/q_4 within each group rather than
    # silently propagating NaN into the transform -- report the drop count.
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

    comparator_label = "TP53-only" if COMPARATOR_GENE == "TP53" else "pooled TP53+BRCA1" if COMPARATOR_GENE is None else COMPARATOR_GENE

    print(f"\nReweighted D(mu) — TP53 canonical-source VUS vs {comparator_label} benign/deleterious")
    print(f"n={len(groups['VUS'])} VUS, n={len(groups['benign'])} benign, "
          f"n={len(groups['deleterious'])} deleterious")
    print(f"Group means: VUS={groups['VUS']['dmu_reweighted'].mean():.4f}, "
          f"benign={groups['benign']['dmu_reweighted'].mean():.4f}, "
          f"deleterious={groups['deleterious']['dmu_reweighted'].mean():.4f}")
    print(f"Mann-Whitney VUS vs benign:      U={u_benign:.1f}, p={p_benign:.4g}")
    print(f"Mann-Whitney VUS vs deleterious: U={u_del:.1f}, p={p_del:.4g}")
    print(f"\nEqual-weight (Day 45) comparison: VUS vs benign p=0.6966, "
          f"VUS vs deleterious p=1.77e-21")
    print(f"\nWrote per-variant scores to {OUTPUT_PATH}")


if __name__ == "__main__":
    synthetic_self_test()
    print("\nSelf-test passed. Proceeding to real-data run.\n")
    run_real_data()