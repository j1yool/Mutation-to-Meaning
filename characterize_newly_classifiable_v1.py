"""
characterize_newly_classifiable_v1.py

PURPOSE (Day 60, M2M, Block 3)
--------------------------------
The Day 59 coalesce-and-validate fix moved 40 TP53 VUS from UNDEFINED to
scoreable (324 -> 284 UNDEFINED). Before treating that as clean progress,
characterize what distinguishes those 40 from the 284 still stuck:
consequence type, t2_proxy value distribution, and position.

This script does NOT assume exact column names for either the pre-fix or
post-fix scored file -- it resolves them from a candidate list and hard-exits
with the real column list on a genuine mismatch, per schema-before-code.

Output:
  - Printed comparison table (40 newly-classifiable vs 284 still-UNDEFINED)
  - newly_classifiable_variant_ids_v1.csv
  - characterization_comparison_v1.csv
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import glob
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG -- update these two paths if auto-detection below doesn't find them
# ---------------------------------------------------------------------------
POST_FIX_PATH = "vus_dmu_rescored_v2.csv"   # current, post-coalesce-fix file
PRE_FIX_PATH = None                          # set explicitly if auto-detect is wrong/ambiguous

OUT_IDS = "newly_classifiable_variant_ids_v1.csv"
OUT_COMPARISON = "characterization_comparison_v1.csv"

ID_CANDIDATES = ["variant_id", "vus_id", "id", "clinvar_id"]
STATUS_CANDIDATES = ["dmu_verdict", "verdict", "dmu_status", "classification", "status", "dmu_score_status"]
CONSEQUENCE_CANDIDATES = ["consequence", "molecular_consequence", "consequence_type", "clinvar_consequence", "mc"]
T2PROXY_CANDIDATES = ["t2_proxy", "q_2_v2", "t2proxy", "t2_proxy_score"]
POSITION_CANDIDATES = ["position", "pos", "protein_position", "aa_position", "codon_position"]

UNDEFINED_TOKEN = "undefined"


def _resolve_column(df: pd.DataFrame, candidates: list, label: str, required: bool = True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        sys.exit(
            f"[SCHEMA MISMATCH] Could not find a {label} column.\n"
            f"Tried: {candidates}\nActual columns present: {list(df.columns)}\n"
            f"Add the real column name to the candidate list at the top of this script."
        )
    return None


def resolve_pre_fix_path() -> str:
    if PRE_FIX_PATH is not None:
        if not os.path.exists(PRE_FIX_PATH):
            sys.exit(f"[FILE NOT FOUND] PRE_FIX_PATH set explicitly but does not exist: {PRE_FIX_PATH}")
        return PRE_FIX_PATH

    candidates = [
        f for f in glob.glob("*rescored*") + glob.glob("*dmu*")
        if os.path.isfile(f) and f != POST_FIX_PATH and f.lower().endswith((".csv", ".tsv"))
    ]
    if len(candidates) == 1:
        print(f"[AUTO-DETECTED] Using {candidates[0]} as the pre-fix scored file.")
        return candidates[0]
    if len(candidates) > 1:
        sys.exit(
            f"[AMBIGUOUS] Multiple candidate pre-fix files found: {candidates}\n"
            f"Set PRE_FIX_PATH explicitly at the top of this script to the correct one "
            f"(the last scored file BEFORE the Day 59 coalesce fix -- should show 324 UNDEFINED)."
        )
    sys.exit(
        f"[FILE NOT FOUND] No candidate pre-fix scored file found in {os.getcwd()}.\n"
        f"Files present: {[f for f in glob.glob('*.csv') + glob.glob('*.tsv')]}\n"
        f"Set PRE_FIX_PATH explicitly at the top of this script."
    )


def resolve_and_normalize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    id_col = _resolve_column(df, ID_CANDIDATES, f"{label} variant ID")
    status_col = _resolve_column(df, STATUS_CANDIDATES, f"{label} status/verdict")
    out = df.copy()
    out["_variant_id"] = out[id_col].astype(str)
    out["_is_undefined"] = out[status_col].astype(str).str.strip().str.lower() == UNDEFINED_TOKEN
    return out


def find_newly_classifiable(pre_df: pd.DataFrame, post_df: pd.DataFrame) -> set:
    """
    Core diff logic, factored out so synthetic_self_test can exercise it
    directly. Returns the set of variant_ids that were UNDEFINED pre-fix
    and are NOT UNDEFINED post-fix.
    """
    pre_undefined = set(pre_df.loc[pre_df["_is_undefined"], "_variant_id"])
    post_undefined = set(post_df.loc[post_df["_is_undefined"], "_variant_id"])
    post_all_ids = set(post_df["_variant_id"])

    # newly classifiable = was undefined before, exists post-fix, and is NOT undefined post-fix
    newly_classifiable = (pre_undefined & post_all_ids) - post_undefined
    return newly_classifiable


def build_comparison_table(post_df: pd.DataFrame, newly_ids: set, still_undefined_ids: set) -> pd.DataFrame:
    """
    Builds the side-by-side distribution comparison for consequence type,
    t2_proxy, and position between the newly-classifiable set and the
    still-UNDEFINED set. Missing optional columns are skipped, not faked.
    """
    consequence_col = _resolve_column(post_df, CONSEQUENCE_CANDIDATES, "consequence type", required=False)
    t2proxy_col = _resolve_column(post_df, T2PROXY_CANDIDATES, "t2_proxy", required=False)
    position_col = _resolve_column(post_df, POSITION_CANDIDATES, "position", required=False)

    newly_df = post_df[post_df["_variant_id"].isin(newly_ids)]
    stuck_df = post_df[post_df["_variant_id"].isin(still_undefined_ids)]

    rows = []
    rows.append({"metric": "n_variants", "newly_classifiable": len(newly_df), "still_undefined": len(stuck_df)})

    if consequence_col:
        for group_name, group_df in [("newly_classifiable", newly_df), ("still_undefined", stuck_df)]:
            dist = group_df[consequence_col].value_counts(normalize=True).round(3).to_dict()
            for consequence, frac in dist.items():
                rows.append({"metric": f"consequence_frac[{consequence}]",
                             "newly_classifiable": frac if group_name == "newly_classifiable" else None,
                             "still_undefined": frac if group_name == "still_undefined" else None})
    else:
        print("[SKIPPED] No consequence-type column found -- add one to CONSEQUENCE_CANDIDATES if it exists under a different name.")

    if t2proxy_col:
        for group_name, group_df in [("newly_classifiable", newly_df), ("still_undefined", stuck_df)]:
            vals = pd.to_numeric(group_df[t2proxy_col], errors="coerce").dropna()
            rows.append({"metric": f"t2_proxy_mean[{group_name}]", "newly_classifiable": None, "still_undefined": None,
                         "value": vals.mean() if len(vals) else None})
            rows.append({"metric": f"t2_proxy_n_present[{group_name}]", "newly_classifiable": None, "still_undefined": None,
                         "value": len(vals)})
    else:
        print("[SKIPPED] No t2_proxy column found -- add one to T2PROXY_CANDIDATES if it exists under a different name.")

    if position_col:
        for group_name, group_df in [("newly_classifiable", newly_df), ("still_undefined", stuck_df)]:
            vals = pd.to_numeric(group_df[position_col], errors="coerce").dropna()
            rows.append({"metric": f"position_range[{group_name}]", "newly_classifiable": None, "still_undefined": None,
                         "value": f"{vals.min():.0f}-{vals.max():.0f}" if len(vals) else "N/A"})
    else:
        print("[SKIPPED] No position column found -- add one to POSITION_CANDIDATES if it exists under a different name.")

    return pd.DataFrame(rows)


def synthetic_self_test():
    """
    Known-ground-truth fixture:
      - 3 variants UNDEFINED pre-fix, scoreable post-fix -> newly classifiable
      - 2 variants UNDEFINED pre-fix, still UNDEFINED post-fix -> still stuck
      - 1 variant scoreable pre-fix, scoreable post-fix -> irrelevant, ignored
    """
    pre_rows = [
        {"variant_id": "V1", "status": "UNDEFINED"},
        {"variant_id": "V2", "status": "UNDEFINED"},
        {"variant_id": "V3", "status": "UNDEFINED"},
        {"variant_id": "V4", "status": "UNDEFINED"},
        {"variant_id": "V5", "status": "UNDEFINED"},
        {"variant_id": "V6", "status": "SCOREABLE"},
    ]
    post_rows = [
        {"variant_id": "V1", "status": "SCOREABLE", "consequence": "missense", "t2_proxy": "0.5", "position": "175"},
        {"variant_id": "V2", "status": "SCOREABLE", "consequence": "missense", "t2_proxy": "0.4", "position": "180"},
        {"variant_id": "V3", "status": "SCOREABLE", "consequence": "nonsense", "t2_proxy": "0.9", "position": "200"},
        {"variant_id": "V4", "status": "UNDEFINED", "consequence": "intronic", "t2_proxy": "", "position": "250"},
        {"variant_id": "V5", "status": "UNDEFINED", "consequence": "intronic", "t2_proxy": "", "position": "260"},
        {"variant_id": "V6", "status": "SCOREABLE", "consequence": "missense", "t2_proxy": "0.6", "position": "100"},
    ]
    pre_df = resolve_and_normalize(pd.DataFrame(pre_rows), "pre-fix")
    post_df = resolve_and_normalize(pd.DataFrame(post_rows), "post-fix")

    newly = find_newly_classifiable(pre_df, post_df)
    assert newly == {"V1", "V2", "V3"}, f"[SELF-TEST FAILED] Expected newly-classifiable {{V1,V2,V3}}, got {newly}"

    still_undefined = set(post_df.loc[post_df["_is_undefined"], "_variant_id"])
    assert still_undefined == {"V4", "V5"}, f"[SELF-TEST FAILED] Expected still-undefined {{V4,V5}}, got {still_undefined}"

    comparison = build_comparison_table(post_df, newly, still_undefined)
    n_row = comparison[comparison["metric"] == "n_variants"].iloc[0]
    assert n_row["newly_classifiable"] == 3 and n_row["still_undefined"] == 2, (
        f"[SELF-TEST FAILED] n_variants row wrong: {n_row.to_dict()}"
    )

    print("[SELF-TEST PASSED] find_newly_classifiable and build_comparison_table correct on synthetic fixture.")


def main():
    synthetic_self_test()

    pre_path = resolve_pre_fix_path()
    if not os.path.exists(POST_FIX_PATH):
        sys.exit(f"[FILE NOT FOUND] POST_FIX_PATH does not exist: {POST_FIX_PATH}")

    print(f"\nLoading pre-fix: {pre_path}")
    print(f"Loading post-fix: {POST_FIX_PATH}")

    pre_raw = pd.read_csv(pre_path, sep=None, engine="python", dtype=str)
    post_raw = pd.read_csv(POST_FIX_PATH, sep=None, engine="python", dtype=str)

    pre_df = resolve_and_normalize(pre_raw, "pre-fix")
    post_df = resolve_and_normalize(post_raw, "post-fix")

    n_pre_undefined = int(pre_df["_is_undefined"].sum())
    n_post_undefined = int(post_df["_is_undefined"].sum())
    print(f"\nPre-fix UNDEFINED count: {n_pre_undefined}")
    print(f"Post-fix UNDEFINED count: {n_post_undefined}")
    if n_pre_undefined != 324 or n_post_undefined != 284:
        print(f"[NOTE] Expected 324 -> 284 per MASTER_STATUS.md; got {n_pre_undefined} -> {n_post_undefined}. "
              f"Confirm PRE_FIX_PATH/POST_FIX_PATH point at the correct files before trusting the rest of this output.")

    newly_ids = find_newly_classifiable(pre_df, post_df)
    still_undefined_ids = set(post_df.loc[post_df["_is_undefined"], "_variant_id"])

    print(f"\nNewly classifiable: {len(newly_ids)} variants")
    print(f"Still UNDEFINED: {len(still_undefined_ids)} variants")
    if len(newly_ids) != 40:
        print(f"[NOTE] Expected exactly 40 newly-classifiable per Day 59 log; got {len(newly_ids)}. "
              f"Worth a second look before treating the comparison below as final.")

    pd.DataFrame({"variant_id": sorted(newly_ids)}).to_csv(OUT_IDS, index=False)
    print(f"\nWrote {OUT_IDS}")

    comparison = build_comparison_table(post_df, newly_ids, still_undefined_ids)
    comparison.to_csv(OUT_COMPARISON, index=False)
    print(f"Wrote {OUT_COMPARISON}")

    print("\n--- Comparison ---")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()