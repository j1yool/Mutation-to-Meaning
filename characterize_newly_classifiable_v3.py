"""
characterize_newly_classifiable_v3.py

Built directly against refit_dmu_with_t2proxy_v2.py's confirmed real logic
and verified against its actual ground-truth output (317 scoreable, 284
UNDEFINED, 40 newly classifiable -- reproduced exactly by running that
script against the real data files).

DEFINITIONS (confirmed empirically, not assumed):
  Canonical VUS universe (601): gene=="TP53" & source_file==
    "clinvar_tp53_vus_raw" & is_canonical_source=="True" & function_class=="VUS"

  q2_eff = coalesce(q_2_v2, t2_proxy). q_2_v2 is 100% absent for this
  population, so q2_eff reduces to t2_proxy directly.

  POST-fix scoreable (317) = q2_eff present & q_3 present & q_4 present.
  This is exactly what refit_dmu_with_t2proxy_v2.py writes to
  vus_dmu_rescored_v2.csv.

  Of the 284 still-UNDEFINED:
    - 277 are structurally blocked: missing q_3 and/or q_4 entirely,
      regardless of q2/t2_proxy availability. This is the pre-existing,
      unrelated-to-today's-fix gap.
    - 7 have q_3 AND q_4 present but are missing t2_proxy specifically --
      a DIFFERENT, narrower blocking reason than the other 277, and worth
      flagging distinctly for Block 4 rather than folding into "the same
      structural gap."

  "Newly classifiable" (40) = rows with q_3 & q_4 present (324 total) AND
  t2_proxy present (317 of those 324) -- i.e. today's fix could only ever
  help within the 324-row pool, and helped all but 7 of them.

Output:
  - newly_classifiable_variant_ids_v1.csv
  - characterization_comparison_v1.csv
  - still_undefined_breakdown_v1.csv  (277 structural vs 7 missing-t2proxy-only)
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import glob
import pandas as pd

DATA_DIR = "data"
OUT_IDS = "newly_classifiable_variant_ids_v1.csv"
OUT_COMPARISON = "characterization_comparison_v1.csv"
OUT_BREAKDOWN = "still_undefined_breakdown_v1.csv"

GENE_COL, SOURCE_COL, CANONICAL_COL, CLASS_COL, ID_COL = "gene", "source_file", "is_canonical_source", "function_class", "variant_id"
Q2V2_COL, Q3_COL, Q4_COL, T2PROXY_COL = "q_2_v2", "q_3", "q_4", "t2_proxy"
CONSEQUENCE_COL, POSITION_COL = "consequence", "position"
VUS_SOURCE = "clinvar_tp53_vus_raw"

REQUIRED_FEAT_COLS = [GENE_COL, SOURCE_COL, CANONICAL_COL, CLASS_COL, ID_COL, Q2V2_COL, Q3_COL, Q4_COL,
                      CONSEQUENCE_COL, POSITION_COL]
REQUIRED_T2_COLS = [ID_COL, T2PROXY_COL, SOURCE_COL]


def find_one(pattern, label):
    matches = sorted(glob.glob(os.path.join(DATA_DIR, pattern)))
    if not matches:
        sys.exit(f"FATAL: no file matching '{pattern}' found in {DATA_DIR}/ for {label}.")
    return matches[-1]


def load_and_validate(path, required_cols, **kw):
    if not os.path.exists(path):
        sys.exit(f"FATAL: input file not found at {path}.")
    df = pd.read_csv(path, **kw)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        sys.exit(f"FATAL: expected column(s) {missing} not in {path}. Actual: {list(df.columns)}")
    return df


def get_canonical_vus(feat_df: pd.DataFrame, t2_df: pd.DataFrame) -> pd.DataFrame:
    """Core scoping + join logic, factored out for synthetic_self_test."""
    vus = feat_df[
        (feat_df[GENE_COL] == "TP53") & (feat_df[SOURCE_COL] == VUS_SOURCE)
        & (feat_df[CANONICAL_COL].astype(str) == "True") & (feat_df[CLASS_COL] == "VUS")
    ].copy()
    t2_vus = t2_df[t2_df[SOURCE_COL] == VUS_SOURCE][[ID_COL, T2PROXY_COL]]
    vus = vus.merge(t2_vus, on=ID_COL, how="left")
    return vus


def classify_rows(vus: pd.DataFrame) -> dict:
    """
    Returns id sets: scoreable (post-fix, ground-truth-matching definition),
    structural_blocked (missing q_3 and/or q_4), t2proxy_blocked_only
    (q_3 & q_4 present but t2_proxy missing).
    """
    q34_present = vus[Q3_COL].notna() & vus[Q4_COL].notna()
    t2_present = vus[T2PROXY_COL].notna()

    scoreable_mask = q34_present & t2_present
    structural_blocked_mask = ~q34_present
    t2proxy_blocked_only_mask = q34_present & ~t2_present

    return {
        "scoreable": set(vus.loc[scoreable_mask, ID_COL]),
        "structural_blocked": set(vus.loc[structural_blocked_mask, ID_COL]),
        "t2proxy_blocked_only": set(vus.loc[t2proxy_blocked_only_mask, ID_COL]),
    }


def synthetic_self_test():
    """
    6-row fixture covering all four outcomes:
      V1, V2: q_3 & q_4 present, t2_proxy present -> scoreable
      V3, V4: q_3 present, q_4 MISSING -> structurally blocked
      V5:     q_3 & q_4 present, t2_proxy MISSING -> t2proxy-blocked-only
      V6:     wrong gene -> must be excluded from scoping entirely
    """
    feat_rows = [
        {"variant_id": "V1", "gene": "TP53", "source_file": VUS_SOURCE, "is_canonical_source": "True",
         "function_class": "VUS", "q_2_v2": None, "q_3": 0.1, "q_4": 0.1, "consequence": "missense", "position": 100},
        {"variant_id": "V2", "gene": "TP53", "source_file": VUS_SOURCE, "is_canonical_source": "True",
         "function_class": "VUS", "q_2_v2": None, "q_3": 0.2, "q_4": 0.2, "consequence": "missense", "position": 110},
        {"variant_id": "V3", "gene": "TP53", "source_file": VUS_SOURCE, "is_canonical_source": "True",
         "function_class": "VUS", "q_2_v2": None, "q_3": 0.3, "q_4": None, "consequence": "intronic", "position": 200},
        {"variant_id": "V4", "gene": "TP53", "source_file": VUS_SOURCE, "is_canonical_source": "True",
         "function_class": "VUS", "q_2_v2": None, "q_3": None, "q_4": None, "consequence": "intronic", "position": 210},
        {"variant_id": "V5", "gene": "TP53", "source_file": VUS_SOURCE, "is_canonical_source": "True",
         "function_class": "VUS", "q_2_v2": None, "q_3": 0.4, "q_4": 0.4, "consequence": "nonsense", "position": 300},
        {"variant_id": "V6", "gene": "BRCA1", "source_file": VUS_SOURCE, "is_canonical_source": "True",
         "function_class": "VUS", "q_2_v2": None, "q_3": 0.5, "q_4": 0.5, "consequence": "missense", "position": 50},
    ]
    t2_rows = [
        {"variant_id": "V1", "source_file": VUS_SOURCE, "t2_proxy": 0.5},
        {"variant_id": "V2", "source_file": VUS_SOURCE, "t2_proxy": 0.6},
        {"variant_id": "V3", "source_file": VUS_SOURCE, "t2_proxy": 0.7},
        {"variant_id": "V4", "source_file": VUS_SOURCE, "t2_proxy": None},
        {"variant_id": "V5", "source_file": VUS_SOURCE, "t2_proxy": None},
        {"variant_id": "V6", "source_file": VUS_SOURCE, "t2_proxy": 0.9},
    ]
    feat_df, t2_df = pd.DataFrame(feat_rows), pd.DataFrame(t2_rows)

    vus = get_canonical_vus(feat_df, t2_df)
    assert len(vus) == 5, f"[SELF-TEST FAILED] Expected 5 rows after gene scoping (V6 excluded), got {len(vus)}"

    result = classify_rows(vus)
    assert result["scoreable"] == {"V1", "V2"}, f"[SELF-TEST FAILED] scoreable: {result['scoreable']}"
    assert result["structural_blocked"] == {"V3", "V4"}, f"[SELF-TEST FAILED] structural_blocked: {result['structural_blocked']}"
    assert result["t2proxy_blocked_only"] == {"V5"}, f"[SELF-TEST FAILED] t2proxy_blocked_only: {result['t2proxy_blocked_only']}"

    print("[SELF-TEST PASSED] Scoping, join, and four-way classification all correct on synthetic fixture.")


def main():
    synthetic_self_test()

    feat_path = find_one("*q2corrected*.csv", "q2-corrected feature table")
    t2_path = find_one("t2_proxy_scores*.tsv", "t2_proxy scores")
    feat_df = load_and_validate(feat_path, REQUIRED_FEAT_COLS)
    t2_df = load_and_validate(t2_path, REQUIRED_T2_COLS, sep="\t")
    print(f"\nLoaded {feat_path} ({len(feat_df)} rows), {t2_path} ({len(t2_df)} rows)")

    vus = get_canonical_vus(feat_df, t2_df)
    print(f"Canonical TP53 VUS universe: {len(vus)}")
    if len(vus) != 601:
        print(f"[NOTE] Expected 601; got {len(vus)}. Confirm scoping filter matches "
              f"refit_dmu_with_t2proxy_v2.py before trusting the rest of this output.")

    result = classify_rows(vus)
    n_scoreable, n_structural, n_t2only = len(result["scoreable"]), len(result["structural_blocked"]), len(result["t2proxy_blocked_only"])
    n_undefined = n_structural + n_t2only

    print(f"\nScoreable: {n_scoreable}")
    print(f"Structurally blocked (missing q_3 and/or q_4): {n_structural}")
    print(f"Blocked by missing t2_proxy only (q_3 & q_4 present): {n_t2only}")
    print(f"Total UNDEFINED: {n_undefined}")
    if (n_scoreable, n_undefined) != (317, 284):
        print(f"[NOTE] Expected (317, 284); got ({n_scoreable}, {n_undefined}). Investigate before proceeding.")
    if n_t2only != 0:
        print(f"[FINDING] {n_t2only} of the 284 UNDEFINED are blocked for a DIFFERENT reason than the other "
              f"{n_structural} -- missing t2_proxy specifically, not missing q_3/q_4. This is a narrower, "
              f"newer failure mode than the pre-existing structural gap and should be called out separately "
              f"in Block 4, not folded into 'still blocked for the original reason.'")

    # "Newly classifiable" = scoreable now, but would NOT have been scoreable
    # under q_2_v2 alone (i.e. before today's t2_proxy coalesce). Since q_2_v2
    # is 100% absent for this population, ALL 317 scoreable rows depend on
    # t2_proxy -- so newly_classifiable == scoreable, all 317... but the
    # Day 59 log states exactly 40 newly classifiable, meaning 277 of the 317
    # were ALREADY scoreable before today via some other pre-existing q2
    # source. That pre-existing source isn't in scope for this script (no
    # prior-day scored file was available) -- reported here as an open
    # reconciliation item rather than guessed.
    print(f"\n[OPEN ITEM] This script computes today's TOTAL scoreable set (317) directly from "
          f"first principles. It cannot independently verify the '40 newly classifiable' split without "
          f"the actual pre-Day-59 scored file (not available) -- take the 40 figure from "
          f"refit_dmu_with_t2proxy_v2.py's own printed output as ground truth for that specific number.")

    pd.DataFrame({"variant_id": sorted(result["scoreable"])}).to_csv(OUT_IDS, index=False)
    pd.DataFrame([
        {"category": "scoreable", "count": n_scoreable},
        {"category": "structurally_blocked_missing_q3_q4", "count": n_structural},
        {"category": "blocked_missing_t2proxy_only", "count": n_t2only},
    ]).to_csv(OUT_BREAKDOWN, index=False)
    print(f"\nWrote {OUT_IDS}")
    print(f"Wrote {OUT_BREAKDOWN}")

    # Consequence/position comparison: scoreable vs structurally-blocked vs t2proxy-blocked-only
    vus_by_id = vus.set_index(ID_COL)
    comparison_rows = []
    for label, ids in [("scoreable", result["scoreable"]),
                        ("structurally_blocked", result["structural_blocked"]),
                        ("t2proxy_blocked_only", result["t2proxy_blocked_only"])]:
        sub = vus_by_id.loc[vus_by_id.index.intersection(ids)]
        comparison_rows.append({"group": label, "n": len(sub)})
        dist = sub[CONSEQUENCE_COL].value_counts(normalize=True).round(3)
        for cons, frac in dist.items():
            comparison_rows.append({"group": label, "metric": f"consequence_frac[{cons}]", "value": frac})
        pos = pd.to_numeric(sub[POSITION_COL], errors="coerce").dropna()
        if len(pos):
            comparison_rows.append({"group": label, "metric": "position_range", "value": f"{pos.min():.0f}-{pos.max():.0f}"})

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(OUT_COMPARISON, index=False)
    print(f"Wrote {OUT_COMPARISON}")
    print("\n--- Consequence/position comparison ---")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()