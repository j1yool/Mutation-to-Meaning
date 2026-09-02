"""
characterize_newly_classifiable_v2.py

SUPERSEDES v1. v1 assumed a status/verdict column marking UNDEFINED rows
inside the scored file. The real vus_dmu_rescored_v2.csv contains NO such
column and NO UNDEFINED rows at all -- it is exactly the 317 SCOREABLE rows
(confirmed: 317 rows, zero nulls in any column). "UNDEFINED" is therefore
defined by ABSENCE from this file relative to the full canonical TP53 VUS
universe, not by a value inside it.

This also means a "pre-fix scored file" in the same shape must exist
separately (it was NOT among the two files uploaded this round -- only
vus_dmu_rescored_v2.csv and compute_q2_v2.py were provided, and the latter
is Day 55's q_2-correction script, not the pre-coalesce-fix scored table).
This script auto-detects it from the local directory; if it can't find
exactly one candidate, it lists what IS present and asks for the path,
since guessing here would silently corrupt the whole comparison.

CONFIRMED REAL COLUMN NAMES (from vus_dmu_rescored_v2.csv and
compute_q2_v2.py -- not guessed):
  vus_dmu_rescored_v2.csv:  variant_id, q2_eff, q_3, q_4, dmu_v2
  master feature table:     gene, source_file, raw_score, q_2, q_2_v2,
                             function_class, is_canonical_source, variant_id
  Canonical TP53 VUS universe = gene=="TP53" & function_class=="VUS" &
                                 is_canonical_source==True
  (this exact filter is reused from compute_q2_v2.py lines 243-245,
  not re-derived independently)

Output:
  - Printed comparison table (newly-classifiable vs still-UNDEFINED)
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
# CONFIG
# ---------------------------------------------------------------------------
POST_FIX_PATH = "vus_dmu_rescored_v2.csv"          # confirmed schema, hardcoded
MASTER_FEATURES_PATH = None                         # auto-detected below if None
PRE_FIX_SCORED_PATH = None                          # auto-detected below if None

OUT_IDS = "newly_classifiable_variant_ids_v1.csv"
OUT_COMPARISON = "characterization_comparison_v1.csv"

# Confirmed exact names from compute_q2_v2.py -- not candidate-guessed
GENE_COL = "gene"
SOURCE_COL = "source_file"
FUNCTION_CLASS_COL = "function_class"
CANONICAL_COL = "is_canonical_source"
ID_COL = "variant_id"

# Not confirmed to exist in the master table -- resolved as optional
CONSEQUENCE_CANDIDATES = ["consequence", "molecular_consequence", "consequence_type", "mc"]
POSITION_CANDIDATES = ["position", "pos", "protein_position", "aa_position", "codon_position"]


def _require_columns(df: pd.DataFrame, required: list, label: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(
            f"[SCHEMA MISMATCH] {label} is missing expected column(s): {missing}\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"These names were confirmed against compute_q2_v2.py -- if they've "
            f"changed since Day 55, update the constants at the top of this script."
        )


def _resolve_optional_column(df: pd.DataFrame, candidates: list, label: str):
    for c in candidates:
        if c in df.columns:
            return c
    print(f"[SKIPPED] No {label} column found in master table (tried {candidates}). "
          f"That part of the comparison will be omitted, not fabricated.")
    return None


def resolve_path(configured_path, exclude, patterns, label):
    if configured_path is not None:
        if not os.path.exists(configured_path):
            sys.exit(f"[FILE NOT FOUND] {label} set explicitly but does not exist: {configured_path}")
        return configured_path

    candidates = set()
    for pattern in patterns:
        candidates.update(glob.glob(pattern))
    candidates = [c for c in candidates if os.path.isfile(c) and c not in exclude]

    if len(candidates) == 1:
        print(f"[AUTO-DETECTED] Using {candidates[0]} as {label}.")
        return candidates[0]
    if len(candidates) > 1:
        sys.exit(
            f"[AMBIGUOUS] Multiple candidates found for {label}: {sorted(candidates)}\n"
            f"Set the path explicitly at the top of this script."
        )
    sys.exit(
        f"[FILE NOT FOUND] No candidate found for {label} (tried patterns: {patterns}) "
        f"in {os.getcwd()}.\n"
        f"Files present: {sorted(f for f in glob.glob('*') if os.path.isfile(f))}\n"
        f"Set the path explicitly at the top of this script."
    )


def load_master_and_get_canonical_ids(path: str) -> pd.DataFrame:
    """Loads the master feature table and returns the 601-row canonical TP53 VUS slice."""
    df = pd.read_csv(path)
    _require_columns(df, [GENE_COL, SOURCE_COL, FUNCTION_CLASS_COL, CANONICAL_COL, ID_COL], "master feature table")
    canonical = df[
        (df[GENE_COL] == "TP53")
        & (df[FUNCTION_CLASS_COL] == "VUS")
        & (df[CANONICAL_COL].astype(str) == "True")
    ].copy()
    return canonical


def load_scored_ids(path: str) -> set:
    """A scored file's rows ARE the scoreable set -- presence = scoreable, per the
    confirmed vus_dmu_rescored_v2.csv structure (317 rows, zero nulls, no status col)."""
    df = pd.read_csv(path)
    _require_columns(df, [ID_COL], f"scored file {path}")
    return set(df[ID_COL].astype(str))


def compute_sets(canonical_ids: set, pre_fix_scoreable: set, post_fix_scoreable: set) -> dict:
    """
    Core set logic, factored out so synthetic_self_test can exercise it
    directly against known toy fixtures.
    """
    pre_undefined = canonical_ids - pre_fix_scoreable
    post_undefined = canonical_ids - post_fix_scoreable
    newly_classifiable = pre_undefined - post_undefined
    newly_but_dropped_from_canonical_check = newly_classifiable - post_fix_scoreable
    if newly_but_dropped_from_canonical_check:
        sys.exit(
            f"[LOGIC ERROR] {len(newly_but_dropped_from_canonical_check)} IDs computed as "
            f"newly-classifiable but are NOT present in the post-fix scoreable set. "
            f"This should be impossible given the set algebra -- stop and inspect."
        )
    return {
        "pre_undefined": pre_undefined,
        "post_undefined": post_undefined,
        "newly_classifiable": newly_classifiable,
    }


def build_comparison_table(master_canonical: pd.DataFrame, post_fix_df: pd.DataFrame,
                            newly_ids: set, still_undefined_ids: set) -> pd.DataFrame:
    consequence_col = _resolve_optional_column(master_canonical, CONSEQUENCE_CANDIDATES, "consequence type")
    position_col = _resolve_optional_column(master_canonical, POSITION_CANDIDATES, "position")

    rows = [{"metric": "n_variants", "newly_classifiable": len(newly_ids), "still_undefined": len(still_undefined_ids)}]

    master_by_id = master_canonical.set_index(ID_COL)

    for label, id_set in [("newly_classifiable", newly_ids), ("still_undefined", still_undefined_ids)]:
        sub = master_by_id.loc[master_by_id.index.intersection(id_set)]
        if consequence_col:
            dist = sub[consequence_col].value_counts(normalize=True).round(3)
            for cons, frac in dist.items():
                rows.append({"metric": f"consequence_frac[{cons}]",
                             "newly_classifiable": frac if label == "newly_classifiable" else None,
                             "still_undefined": frac if label == "still_undefined" else None})
        if position_col:
            vals = pd.to_numeric(sub[position_col], errors="coerce").dropna()
            rows.append({"metric": f"position_range[{label}]",
                         "newly_classifiable": f"{vals.min():.0f}-{vals.max():.0f}" if label == "newly_classifiable" and len(vals) else None,
                         "still_undefined": f"{vals.min():.0f}-{vals.max():.0f}" if label == "still_undefined" and len(vals) else None})

    # q2_eff distribution: available only for the scoreable (post-fix) rows,
    # so this is meaningful for newly_classifiable but structurally absent
    # for still_undefined (they aren't in the scored file at all).
    post_by_id = post_fix_df.set_index(ID_COL)
    newly_q2eff = pd.to_numeric(post_by_id.loc[post_by_id.index.intersection(newly_ids), "q2_eff"], errors="coerce").dropna()
    rows.append({"metric": "q2_eff_mean[newly_classifiable]",
                 "newly_classifiable": round(newly_q2eff.mean(), 4) if len(newly_q2eff) else None,
                 "still_undefined": None})
    rows.append({"metric": "q2_eff_n[newly_classifiable]",
                 "newly_classifiable": len(newly_q2eff), "still_undefined": None})
    rows.append({"metric": "q2_eff_n[still_undefined]",
                 "newly_classifiable": None,
                 "still_undefined": "N/A -- not present in scored file by definition"})

    return pd.DataFrame(rows)


def synthetic_self_test():
    """
    Known-ground-truth fixture, 6 canonical VUS ids total:
      V1, V2, V3: UNDEFINED pre-fix, scoreable post-fix -> newly classifiable
      V4, V5:     UNDEFINED pre-fix, UNDEFINED post-fix -> still stuck
      V6:         scoreable pre-fix AND post-fix -> irrelevant, must not appear in either set
    """
    canonical_ids = {"V1", "V2", "V3", "V4", "V5", "V6"}
    pre_fix_scoreable = {"V6"}
    post_fix_scoreable = {"V1", "V2", "V3", "V6"}

    result = compute_sets(canonical_ids, pre_fix_scoreable, post_fix_scoreable)

    assert result["newly_classifiable"] == {"V1", "V2", "V3"}, (
        f"[SELF-TEST FAILED] Expected newly-classifiable {{V1,V2,V3}}, got {result['newly_classifiable']}"
    )
    assert result["post_undefined"] == {"V4", "V5"}, (
        f"[SELF-TEST FAILED] Expected still-undefined {{V4,V5}}, got {result['post_undefined']}"
    )
    assert result["pre_undefined"] == {"V1", "V2", "V3", "V4", "V5"}, (
        f"[SELF-TEST FAILED] Expected pre-undefined {{V1..V5}}, got {result['pre_undefined']}"
    )

    master_canonical = pd.DataFrame({
        ID_COL: ["V1", "V2", "V3", "V4", "V5", "V6"],
        "consequence": ["missense", "missense", "nonsense", "intronic", "intronic", "missense"],
        "position": [175, 180, 200, 250, 260, 100],
    })
    post_fix_df = pd.DataFrame({
        ID_COL: ["V1", "V2", "V3", "V6"],
        "q2_eff": [0.5, 0.4, 0.9, 0.6],
        "q_3": [0.1, 0.1, 0.1, 0.1],
        "q_4": [0.2, 0.2, 0.2, 0.2],
        "dmu_v2": [1.0, 1.1, 1.2, 1.3],
    })

    comparison = build_comparison_table(master_canonical, post_fix_df,
                                         result["newly_classifiable"], result["post_undefined"])
    n_row = comparison[comparison["metric"] == "n_variants"].iloc[0]
    assert n_row["newly_classifiable"] == 3 and n_row["still_undefined"] == 2, (
        f"[SELF-TEST FAILED] n_variants row wrong: {n_row.to_dict()}"
    )
    q2_mean_row = comparison[comparison["metric"] == "q2_eff_mean[newly_classifiable]"].iloc[0]
    expected_mean = round((0.5 + 0.4 + 0.9) / 3, 4)
    assert abs(q2_mean_row["newly_classifiable"] - expected_mean) < 1e-9, (
        f"[SELF-TEST FAILED] q2_eff mean wrong: expected {expected_mean}, got {q2_mean_row['newly_classifiable']}"
    )

    print("[SELF-TEST PASSED] compute_sets and build_comparison_table correct on synthetic fixture.")


def main():
    synthetic_self_test()

    if not os.path.exists(POST_FIX_PATH):
        sys.exit(f"[FILE NOT FOUND] POST_FIX_PATH does not exist: {POST_FIX_PATH}")

    master_path = resolve_path(
        MASTER_FEATURES_PATH, exclude={POST_FIX_PATH},
        patterns=["*variant_layer_features*", "*variant_features*"],
        label="master feature table"
    )
    pre_fix_path = resolve_path(
        PRE_FIX_SCORED_PATH, exclude={POST_FIX_PATH, master_path},
        patterns=["*dmu_rescored*", "*dmu*scored*"],
        label="pre-fix scored file"
    )

    print(f"\nMaster feature table: {master_path}")
    print(f"Pre-fix scored file:  {pre_fix_path}")
    print(f"Post-fix scored file: {POST_FIX_PATH}")

    master_canonical = load_master_and_get_canonical_ids(master_path)
    canonical_ids = set(master_canonical[ID_COL].astype(str))
    print(f"\nCanonical TP53 VUS universe: {len(canonical_ids)} variants")
    if len(canonical_ids) != 601:
        print(f"[NOTE] Expected 601 per MASTER_STATUS.md; got {len(canonical_ids)}. "
              f"Confirm the canonical filter (gene==TP53, function_class==VUS, is_canonical_source==True) "
              f"still matches before trusting the rest of this output.")

    pre_fix_scoreable = load_scored_ids(pre_fix_path)
    post_fix_scoreable = load_scored_ids(POST_FIX_PATH)
    post_fix_df = pd.read_csv(POST_FIX_PATH)

    print(f"Pre-fix scoreable (in canonical set): {len(canonical_ids & pre_fix_scoreable)}")
    print(f"Post-fix scoreable (in canonical set): {len(canonical_ids & post_fix_scoreable)}")

    result = compute_sets(canonical_ids, pre_fix_scoreable & canonical_ids, post_fix_scoreable & canonical_ids)

    n_newly = len(result["newly_classifiable"])
    n_still_undefined = len(result["post_undefined"])
    n_pre_undefined = len(result["pre_undefined"])

    print(f"\nPre-fix UNDEFINED: {n_pre_undefined}")
    print(f"Post-fix UNDEFINED: {n_still_undefined}")
    print(f"Newly classifiable: {n_newly}")

    if n_pre_undefined != 324:
        print(f"[NOTE] Expected 324 pre-fix UNDEFINED per MASTER_STATUS.md; got {n_pre_undefined}.")
    if n_still_undefined != 284:
        print(f"[NOTE] Expected 284 post-fix UNDEFINED per MASTER_STATUS.md; got {n_still_undefined}.")
    if n_newly != 40:
        print(f"[NOTE] Expected exactly 40 newly-classifiable per Day 59 log; got {n_newly}.")

    pd.DataFrame({"variant_id": sorted(result["newly_classifiable"])}).to_csv(OUT_IDS, index=False)
    print(f"\nWrote {OUT_IDS}")

    comparison = build_comparison_table(master_canonical, post_fix_df, result["newly_classifiable"], result["post_undefined"])
    comparison.to_csv(OUT_COMPARISON, index=False)
    print(f"Wrote {OUT_COMPARISON}")

    print("\n--- Comparison ---")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()