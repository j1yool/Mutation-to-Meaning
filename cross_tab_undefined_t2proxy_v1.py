"""
cross_tab_undefined_t2proxy_v1.py

Day 59 Block 1. Decision gate for the rest of the day.

WHAT "UNDEFINED" MEANS HERE (confirmed against compute_q2_v2.py, not assumed):
compute_q2_v2.py's classify() function drops any canonical TP53 VUS row from
dmu computation via dropna(subset=[q_2_v2, q_3, q_4]) before nearest-centroid
assignment, then labels every row not present in that surviving set as
UNDEFINED. q_2_v2 is NaN for all 601 canonical VUS rows (raw_score is NaN for
100% of clinvar_tp53_vus_raw -- confirmed by direct inspection), so the
UNDEFINED set is NOT "any of the three missing" (that would be all 601, which
collapses the distinction Day 55 diagnosed). It is specifically: rows that
HAD a computable dmu under the old degenerate q_2 (i.e. q_3 and q_4 both
present) but LOST it when q_2 was corrected to q_2_v2. That is the 324 the
forward note refers to. Confirmed count = 324 by direct inspection before
writing this script.

JOIN KEY: variant_id, not protein_variant. variant_layer_features_v3_q2corrected.csv
does not carry a protein_variant column at all (only the uncorrected v3.csv
does), and t2_proxy_scores_v1 is keyed on variant_id directly. Confirmed from
actual headers, not assumed from the Day 59 schedule text.

INPUT FORMAT: t2_proxy_scores_v1 is a TSV (tab-separated), not a CSV. Confirmed
from the actual file before writing the pd.read_csv call below.

Schema is confirmed from the real uploaded files before any merge logic was
written. If either file's columns don't match what's hardcoded below, this
script sys.exits with the actual column list rather than guessing.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import glob
import pandas as pd

# ── Auto-discovery by filename pattern (no hardcoded day-numbered paths) ──
DATA_DIR = "data"

def find_one(pattern, label):
    matches = sorted(glob.glob(os.path.join(DATA_DIR, pattern)))
    if not matches:
        sys.exit(f"FATAL: no file matching '{pattern}' found in {DATA_DIR}/ for {label}. Not proceeding.")
    if len(matches) > 1:
        print(f"NOTE: multiple files match '{pattern}' for {label}: {matches}. Using most recent by name: {matches[-1]}")
    return matches[-1]

Q2CORRECTED_PATH = find_one("*q2corrected*.csv", "q2-corrected feature table")
T2PROXY_PATH = find_one("t2_proxy_scores*.tsv", "t2_proxy scores")

# ── Confirmed real column names (confirmed against the actual uploaded
#    files on Day 59 before writing this -- not assumed) ──────────────────
GENE_COL = "gene"
CLASS_COL = "function_class"
CANONICAL_COL = "is_canonical_source"
Q2V2_COL = "q_2_v2"
Q3_COL = "q_3"
Q4_COL = "q_4"
ID_COL = "variant_id"
SOURCE_COL = "source_file"
CONSEQUENCE_COL = "consequence"
T2PROXY_COL = "t2_proxy"

REQUIRED_FEATURE_COLS = [GENE_COL, CLASS_COL, CANONICAL_COL, Q2V2_COL, Q3_COL, Q4_COL, ID_COL, SOURCE_COL, CONSEQUENCE_COL]
REQUIRED_T2_COLS = [ID_COL, T2PROXY_COL, SOURCE_COL]


def load_and_validate(path, required_cols, **read_kwargs):
    if not os.path.exists(path):
        sys.exit(f"FATAL: input file not found at {path}. Not proceeding.")
    df = pd.read_csv(path, **read_kwargs)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        sys.exit(
            f"FATAL: expected column(s) {missing} not found in {path}.\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"Not proceeding with a guessed schema."
        )
    return df


# ── Synthetic self-test (hand-derivable expected values) ──────────────────
def synthetic_self_test():
    """
    4 synthetic VUS rows mimicking the real structure:
      v1: q_3/q_4 present, q_2_v2 NaN, t2_proxy present   -> UNDEFINED, covered
      v2: q_3/q_4 present, q_2_v2 NaN, t2_proxy NaN        -> UNDEFINED, uncovered
      v3: q_3/q_4 present, q_2_v2 present                  -> NOT in the 324 set
      v4: q_3 NaN                                          -> NOT in the 324 set
          (already unclassifiable before the q_2 correction; not part of
          the gap this metric is measuring)
    Expected: undefined_set = {v1, v2}, overlap = {v1}, overlap_pct = 50.0
    """
    feat = pd.DataFrame({
        ID_COL: ["v1", "v2", "v3", "v4"],
        GENE_COL: ["TP53"] * 4,
        CLASS_COL: ["VUS"] * 4,
        CANONICAL_COL: ["True"] * 4,
        Q2V2_COL: [float("nan"), float("nan"), 0.5, 0.4],
        Q3_COL: [0.3, 0.6, 0.7, float("nan")],
        Q4_COL: [0.1, 0.2, 0.3, 0.0],
        SOURCE_COL: ["clinvar_tp53_vus_raw"] * 4,
        CONSEQUENCE_COL: ["missense", "synonymous", "missense", "missense"],
    })
    t2 = pd.DataFrame({
        ID_COL: ["v1", "v3", "v4"],  # v2 deliberately absent -> uncovered
        T2PROXY_COL: [0.9, 0.5, 0.2],
        SOURCE_COL: ["clinvar_tp53_vus_raw"] * 3,
    })

    undefined_set, overlap_ids, overlap_pct = compute_overlap(feat, t2)

    assert set(undefined_set[ID_COL]) == {"v1", "v2"}, (
        f"FATAL: UNDEFINED-set derivation wrong. Expected {{'v1','v2'}}, got {set(undefined_set[ID_COL])}"
    )
    assert overlap_ids == {"v1"}, (
        f"FATAL: overlap set wrong. Expected {{'v1'}}, got {overlap_ids}"
    )
    assert abs(overlap_pct - 50.0) < 1e-9, (
        f"FATAL: overlap percentage wrong. Expected 50.0, got {overlap_pct}"
    )
    print("Synthetic self-test PASSED. UNDEFINED-set derivation (q_3 & q_4 "
          "present, q_2_v2 null) and t2_proxy overlap join both verified "
          "against known ground truth.\n")


# ── Core logic, shared by self-test and real run ──────────────────────────
def compute_overlap(feat_df, t2_df):
    vus = feat_df[
        (feat_df[GENE_COL] == "TP53")
        & (feat_df[CLASS_COL] == "VUS")
        & (feat_df[CANONICAL_COL].astype(str) == "True")
    ].copy()

    undefined_set = vus[
        vus[Q3_COL].notna() & vus[Q4_COL].notna() & vus[Q2V2_COL].isna()
    ].copy()

    t2_vus = t2_df[t2_df[SOURCE_COL] == "clinvar_tp53_vus_raw"][[ID_COL, T2PROXY_COL]]

    merged = undefined_set.merge(t2_vus, on=ID_COL, how="left")
    covered = merged[merged[T2PROXY_COL].notna()]
    overlap_ids = set(covered[ID_COL])
    overlap_pct = 100.0 * len(overlap_ids) / len(undefined_set) if len(undefined_set) else 0.0

    return undefined_set, overlap_ids, overlap_pct


# ── Real-data run ───────────────────────────────────────────────────────
def run_real_data():
    feat_df = load_and_validate(Q2CORRECTED_PATH, REQUIRED_FEATURE_COLS)
    t2_df = load_and_validate(T2PROXY_PATH, REQUIRED_T2_COLS, sep="\t")

    undefined_set, overlap_ids, overlap_pct = compute_overlap(feat_df, t2_df)
    n_undefined = len(undefined_set)
    n_overlap = len(overlap_ids)

    print(f"Loaded feature table: {Q2CORRECTED_PATH} ({len(feat_df)} rows)")
    print(f"Loaded t2_proxy table: {T2PROXY_PATH} ({len(t2_df)} rows)\n")

    print(f"OVERLAP: {n_overlap}/{n_undefined} ({overlap_pct:.1f}%) of UNDEFINED rows have a real t2_proxy value.\n")

    if overlap_pct >= 50.0:
        print("DECISION: overlap >= 50% -> PATH A. t2_proxy has real reach into "
              "the 324-row gap. Proceed to Block 2, Path A (define reweighting "
              "protocol v2, fold t2_proxy into D(mu), refit, re-validate).")
    else:
        print("DECISION: overlap < 50% -> PATH B. t2_proxy mostly covers rows "
              "that were already classifiable. Proceed to Block 2, Path B "
              "(characterize the unmatched rows by consequence type; defer "
              "the revise-or-drop decision to tomorrow).")

    # Unmatched breakdown printed regardless -- cheap, and Path B needs it
    # immediately without a second script run.
    merged = undefined_set.merge(t2_df[t2_df[SOURCE_COL] == "clinvar_tp53_vus_raw"][[ID_COL, T2PROXY_COL]], on=ID_COL, how="left")
    unmatched = merged[merged[T2PROXY_COL].isna()]
    print(f"\nUnmatched rows (UNDEFINED but no t2_proxy value), n={len(unmatched)}:")
    if len(unmatched):
        print(unmatched[CONSEQUENCE_COL].value_counts().to_string())
    else:
        print("  (none)")


if __name__ == "__main__":
    synthetic_self_test()
    print("Self-test passed. Proceeding to real-data run.\n")
    run_real_data()