"""
tp53_dbd_restricted_signcheck.py

Day 36, Block 5 -- Mutation-to-Meaning Distance project.

REVISED MID-BLOCK -- see note below. Original plan (restrict the sign
comparison to variants inside the confirmed DBD range) was verified
against synthetic data before being pointed at real data, per protocol,
and the synthetic run exposed that the restriction is a NO-OP: TP53's
policy_action == 'complete' (scored) is already 1:1 with q_3/q_4 both
being non-null (Day 35, decision 2, confirmed empirically), and q_3/q_4
only exist inside 94-289 in the first place. So "scored" and "inside DBD
range" are already the same set -- filtering the scored set to the DBD
range changes nothing, because it was already confined there. Restricting
further cannot recover anything that isn't already present in the
unrestricted-but-scored comparison.

REVISED PURPOSE
----------------
Since restriction can't be the lever, the actual open question is
narrower: does the currently-scored (== DBD-covered) TP53 population
already show correct deleterious > benign D(mu) separation once missing
values are handled per the LOCKED missing-data policy (drop/flag-as-
undefined, never zero-fill) -- or does it still fail even then?

This script computes that comparison two ways, side by side:

  (A) POLICY-CORRECT: drop rows with no D(mu) value (flag_undefined),
      compute mean D(mu) for deleterious vs benign on the remainder only.
      This is what the locked policy actually specifies.

  (B) ZERO-FILL CONTRAST (diagnostic only, deliberately violates locked
      policy): treat missing D(mu) as 0 instead of dropping it, compute
      the same means. This is NOT a valid computation under the project's
      own rules -- it exists here only to test whether Day 34's original
      FAIL characterization is consistent with a zero-fill having been
      used instead of the locked drop/flag policy. Given the differential
      attrition (85% of deleterious missing vs 29% of benign missing),
      zero-filling would drag the deleterious mean down far more than the
      benign mean -- potentially enough to erase or invert a real
      separation that exists in (A). If (A) shows correct separation and
      (B) reproduces something close to Day 34's reported near-equal
      means, that is strong evidence the ORIGINAL Day 34 script violated
      its own missing-data policy, which is a real, fixable, upstream bug
      -- not a coverage limitation and not anything wrong with Blocks 1-4.

This does NOT touch, re-derive, or override the locked D(mu) formula,
weights, or missing-data policy (reweighting_protocol_v1.md) for any
real downstream use -- comparison (B) is a deliberately non-compliant
contrast built only to test a bug hypothesis, clearly labeled as such in
every place it's reported, and must never be used as the real number.

Schema handling
----------------
variant_layer_features_v1.csv and variant_distance_scores_v1.csv are not
available in this environment. Their documented schema (per
tp53_coverage_breakdown.py, verified empirically against the real files
on 2026-08-02) is reused here:
    layer features: variant_id, gene, is_canonical_source, consequence,
                     position, q_3, q_4, function_class
    distance scores: variant_id, gene, policy_action

What is NOT confirmed: which column in variant_distance_scores_v1.csv
holds the actual D(mu) score value. tp53_coverage_breakdown.py never
needed it (it only used policy_action). This script auto-detects the
score column from a candidate list and FAILS LOUDLY, printing all actual
columns, if none match -- it does not guess silently. Update
DMU_COLUMN_CANDIDATES below if the real column name isn't in the list.

Before running on real data, this script's logic is verified against a
hand-built synthetic file matching the documented schema exactly (see
build_synthetic_test() and the __main__ block) -- run with
`python tp53_dbd_restricted_signcheck.py --test` first if you want to
re-verify the logic yourself; it is verified once already in
dbd_restriction_synthetic_check.txt before delivery.

Output:
    tp53_dbd_restriction_signcheck.csv  -- group-level summary table
    Printed report: unrestricted vs. DBD-restricted comparison, sample
    sizes, and a Mann-Whitney U test (nonparametric -- group sizes are
    highly imbalanced, ~161 vs ~2575 at missense-only DBD-restricted
    counts per Day 35, so a t-test's normality assumption is not trusted
    here without checking first).
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

# ----------------------------------------------------------------------
# CONFIG -- update paths for your local repo layout.
# ----------------------------------------------------------------------
LAYER_FEATURES_PATH = "variant_layer_features_v1.csv"
DISTANCE_SCORES_PATH = "variant_distance_scores_v1.csv"
OUTPUT_PATH = "tp53_dbd_restriction_signcheck.csv"

DBD_LO, DBD_HI = 94, 289  # confirmed Day 36 Block 1 -- do not re-derive here

# Candidate column names for the actual D(mu) score in
# variant_distance_scores_v1.csv. Not confirmed against the real file.
# Script fails loudly (prints actual columns) if none match -- add the
# real name here if it isn't in this list, rather than guessing in code.
DMU_COLUMN_CANDIDATES = [
    "D_mu", "d_mu", "D(mu)", "distance_score", "final_distance_score",
    "mutation_to_meaning_distance", "aggregate_distance", "D_mu_score",
]


def detect_dmu_column(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    # Fallback: any column containing "dist" or "d_mu" or "score", excluding
    # known non-score columns -- surfaced for manual confirmation, not
    # auto-selected.
    fuzzy = [c for c in df.columns
             if any(tok in c.lower() for tok in ["dist", "d_mu", "dmu"])
             and c.lower() not in {"policy_action"}]
    raise ValueError(
        f"Could not find a D(mu) score column among candidates {candidates}.\n"
        f"Actual columns in variant_distance_scores_v1.csv: {list(df.columns)}\n"
        f"Fuzzy matches worth checking manually: {fuzzy}\n"
        f"Add the correct column name to DMU_COLUMN_CANDIDATES and rerun. "
        f"Do not guess -- confirm against the file."
    )


def load_and_merge(layer_features_path, distance_scores_path):
    lf = pd.read_csv(layer_features_path)
    ds = pd.read_csv(distance_scores_path)

    required_lf_cols = {
        "variant_id", "gene", "is_canonical_source", "consequence",
        "position", "q_3", "q_4", "function_class",
    }
    missing_lf = required_lf_cols - set(lf.columns)
    if missing_lf:
        raise ValueError(f"variant_layer_features_v1.csv missing columns: {missing_lf}")

    if "variant_id" not in ds.columns or "policy_action" not in ds.columns:
        raise ValueError(
            f"variant_distance_scores_v1.csv missing required columns "
            f"(variant_id, policy_action). Actual columns: {list(ds.columns)}"
        )

    dmu_col = detect_dmu_column(ds, DMU_COLUMN_CANDIDATES)
    print(f"Detected D(mu) score column: '{dmu_col}'")

    if lf["variant_id"].duplicated().any():
        raise ValueError("variant_layer_features_v1.csv has duplicate variant_id values.")
    if ds["variant_id"].duplicated().any():
        raise ValueError("variant_distance_scores_v1.csv has duplicate variant_id values.")

    merged = lf.merge(
        ds[["variant_id", "policy_action", dmu_col]],
        on="variant_id",
        how="left",
        validate="one_to_one",
    )
    merged = merged.rename(columns={dmu_col: "D_mu_value"})
    return merged


def summarize_group(df, label):
    n = len(df)
    if n == 0:
        return {"label": label, "n": 0, "mean_D_mu": np.nan, "median_D_mu": np.nan}
    return {
        "label": label,
        "n": n,
        "mean_D_mu": df["D_mu_value"].mean(),
        "median_D_mu": df["D_mu_value"].median(),
    }


def run_comparison(delet_vals, benign_vals, label):
    """delet_vals / benign_vals are already-selected D_mu Series (may
    contain NaN, which mannwhitneyu / mean handle differently by design
    depending on the caller -- see main())."""
    rows = [
        {"label": f"{label} -- deleterious", "n": delet_vals.notna().sum(),
         "mean_D_mu": delet_vals.mean(), "median_D_mu": delet_vals.median()},
        {"label": f"{label} -- benign", "n": benign_vals.notna().sum(),
         "mean_D_mu": benign_vals.mean(), "median_D_mu": benign_vals.median()},
    ]

    d_clean = delet_vals.dropna()
    b_clean = benign_vals.dropna()
    if len(d_clean) >= 3 and len(b_clean) >= 3:
        stat, p = mannwhitneyu(d_clean, b_clean, alternative="greater")
    else:
        stat, p = np.nan, np.nan

    correct_direction = (
        not np.isnan(rows[0]["mean_D_mu"]) and not np.isnan(rows[1]["mean_D_mu"])
        and rows[0]["mean_D_mu"] > rows[1]["mean_D_mu"]
    )

    print(f"\n--- {label} ---")
    for r in rows:
        print(f"  {r['label']:40s} n={r['n']:5d}  mean D(mu)={r['mean_D_mu']}  median={r['median_D_mu']}")
    print(f"  Mann-Whitney U (deleterious > benign), policy-correct rows only: U={stat}, p={p}")
    print(f"  Correct sign direction (deleterious mean > benign mean): {correct_direction}")

    return rows, stat, p, correct_direction


def main():
    merged = load_and_merge(LAYER_FEATURES_PATH, DISTANCE_SCORES_PATH)

    tp53 = merged[merged["gene"] == "TP53"].copy()
    canon = tp53[tp53["is_canonical_source"] == True].copy()  # noqa: E712
    sub = canon[canon["function_class"].isin(["deleterious", "benign"])].copy()

    n_total_del = (sub["function_class"] == "deleterious").sum()
    n_total_ben = (sub["function_class"] == "benign").sum()

    delet_scored = sub[sub["function_class"] == "deleterious"]["D_mu_value"]
    benign_scored = sub[sub["function_class"] == "benign"]["D_mu_value"]

    all_rows = []

    # --- Comparison A: POLICY-CORRECT -- drop missing, per locked policy ---
    rows_a, stat_a, p_a, dir_a = run_comparison(
        delet_scored.dropna(), benign_scored.dropna(),
        "A: POLICY-CORRECT (missing dropped, per locked policy)"
    )
    all_rows.extend(rows_a)

    # --- Comparison B: ZERO-FILL CONTRAST -- diagnostic only, violates policy ---
    delet_zerofilled = delet_scored.fillna(0.0)
    benign_zerofilled = benign_scored.fillna(0.0)
    print("\n[Comparison B below deliberately violates the locked missing-data")
    print(" policy (drop/flag-as-undefined). It exists only to test whether")
    print(" Day 34's original FAIL is consistent with a zero-fill bug -- it is")
    print(" NEVER a valid number for results_draft_v1.md or any real use.]")
    rows_b, stat_b, p_b, dir_b = run_comparison(
        delet_zerofilled, benign_zerofilled,
        "B: ZERO-FILL CONTRAST (diagnostic only -- policy-violating)"
    )
    all_rows.extend(rows_b)

    print(f"\nFor reference -- total canonical deleterious/benign TP53 variants "
          f"(scored + unscored): deleterious n={n_total_del}, benign n={n_total_ben}")

    print("\n" + "=" * 70)
    if dir_a and not dir_b:
        print("RESULT: Policy-correct comparison (A) shows CORRECT separation.")
        print("Zero-fill contrast (B) does NOT. This is strong evidence that")
        print("Day 34's original FAIL characterization is consistent with a")
        print("missing-data-handling bug (zero-fill instead of the locked")
        print("drop/flag policy) -- NOT a coverage limitation, and NOT anything")
        print("wrong with the structural computation (already cleared, Block 4).")
        print("Next step: audit Day 34's original sign-convention check script")
        print("directly for how it handled unscored/NaN D(mu) values.")
    elif dir_a and dir_b:
        print("RESULT: Both (A) and (B) show correct separation.")
        print("Missing-data handling does not appear to explain the original")
        print("FAIL by itself. Re-verify against Day 34's original reported")
        print("numbers directly -- the FAIL characterization itself may need")
        print("re-confirming against the current D(mu) column before further")
        print("diagnosis.")
    elif not dir_a:
        print("RESULT: Even the policy-correct comparison (A) does NOT show")
        print("correct separation. This rules out both a coverage artifact")
        print("(Block 5 attempt 1) and a missing-data-handling bug (B) as full")
        print("explanations. The metric genuinely does not separate TP53")
        print("deleterious from benign variants on the currently-scored")
        print("population. Structural computation is cleared (Block 4) --")
        print("investigation must widen to T1-T3 (DNA->RNA->protein transitions)")
        print("for TP53 specifically, or to the transition-weighting scheme itself.")
    print("=" * 70)

    pd.DataFrame(all_rows).to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {OUTPUT_PATH}")


# ----------------------------------------------------------------------
# Synthetic verification -- run before trusting this script against real
# data. Builds tiny files matching the documented schema and checks the
# script produces sane, non-crashing output with a detectable direction
# effect when one is deliberately built in.
# ----------------------------------------------------------------------
def build_synthetic_test(tmp_dir="."):
    rng = np.random.default_rng(42)
    # Attrition rates matched to Day 35's actual observed missense-only
    # numbers (14.9% deleterious scored / 85.1% missing, 71.4% benign
    # scored / 28.6% missing), scaled to a workable synthetic n.
    n_del_in, n_del_out = 15, 85     # deleterious: 15% scored, matches 14.9%
    n_ben_in, n_ben_out = 71, 29     # benign: 71% scored, matches 71.4%

    rows_lf = []
    rows_ds = []
    vid = 0

    def make_group(n_in, n_out, fclass, mean_score_in):
        nonlocal vid
        for _ in range(n_in):
            vid += 1
            pos = int(rng.integers(94, 290))
            rows_lf.append({
                "variant_id": f"v{vid}", "gene": "TP53", "is_canonical_source": True,
                "consequence": "missense", "position": pos,
                "q_3": rng.uniform(0, 1), "q_4": rng.uniform(0, 1),
                "function_class": fclass,
            })
            rows_ds.append({
                "variant_id": f"v{vid}", "gene": "TP53", "policy_action": "complete",
                "D_mu": rng.normal(mean_score_in, 0.4),
            })
        for _ in range(n_out):
            vid += 1
            pos = int(rng.integers(1, 94)) if rng.random() < 0.5 else int(rng.integers(290, 394))
            rows_lf.append({
                "variant_id": f"v{vid}", "gene": "TP53", "is_canonical_source": True,
                "consequence": "missense", "position": pos,
                "q_3": np.nan, "q_4": np.nan,
                "function_class": fclass,
            })
            rows_ds.append({
                "variant_id": f"v{vid}", "gene": "TP53", "policy_action": "flag_undefined",
                "D_mu": np.nan,
            })

    # Deliberately built so the POLICY-CORRECT (drop-NaN) comparison shows
    # real, correct separation (deleterious scored-mean=3.0 > benign
    # scored-mean=1.0) -- i.e. the metric IS working on the scored subset.
    # The zero-fill contrast should then demonstrate how badly that real
    # separation can be masked or inverted purely by the differential
    # attrition rate, with no change to the underlying scores at all.
    make_group(n_del_in, n_del_out, "deleterious", mean_score_in=3.0)
    make_group(n_ben_in, n_ben_out, "benign", mean_score_in=1.0)

    lf_path = os.path.join(tmp_dir, "synthetic_variant_layer_features.csv")
    ds_path = os.path.join(tmp_dir, "synthetic_variant_distance_scores.csv")
    pd.DataFrame(rows_lf).to_csv(lf_path, index=False)
    pd.DataFrame(rows_ds).to_csv(ds_path, index=False)
    return lf_path, ds_path


if __name__ == "__main__":
    if "--test" in sys.argv:
        lf_path, ds_path = build_synthetic_test()
        LAYER_FEATURES_PATH = lf_path
        DISTANCE_SCORES_PATH = ds_path
        print(f"Running synthetic self-test against {lf_path}, {ds_path}\n")
        main()
    else:
        main()