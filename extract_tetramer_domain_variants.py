"""
extract_tetramer_domain_variants.py  (v2 -- rewritten against confirmed
run_pipeline.py schema, no placeholder columns remaining)

Day 41, Block 1. Mutation-to-Meaning Distance.

CONFIRMED SCHEMA (from run_pipeline.py, read directly, not inferred):
  variant_layer_features_v1.csv columns:
    variant_id, gene, condition, is_canonical_source, source_file,
    consequence, position, raw_score, q_1, q_2, q_3, q_4,
    function_class, n_missing_transitions
  - gene is "TP53" or "BRCA1" in one shared table -- must filter explicitly.
  - position is protein (aa) position, parsed from hgvs_pro for TP53 --
    exactly what's needed for the 319-360 tetramer-domain filter.
  - function_class is populated ONLY where is_canonical_source is True;
    all other rows are None by design (assign_function_class is only
    applied under canon_mask in extract_layer_features()).
  - There is no ref_aa/alt_aa column and no giacomelli_class column --
    both were placeholder names from before the real file was read.
    consequence (missense/nonsense/synonymous) + function_class are the
    real fields that carry that information.

  variant_distance_scores_v1.csv (Step 3 output, optional -- only exists
  if run_pipeline.py has been run through STEP 3 already) columns:
    variant_id, gene, distance_score, n_missing_transitions, policy_action,
    function_class
  - policy_action is the actual reweighting_protocol_v1.md policy verdict
    ("complete" / "renormalize" / "flag_undefined"), computed from ALL FOUR
    q columns via aggregate_distance(), not just q_3/q_4. This is the
    authoritative "currently hitting flag_undefined" signal referenced in
    the Day 41 schedule -- q_3/q_4-only status is a narrower, secondary
    view kept alongside it because Block 2/3 care specifically about the
    structural (q_3/q_4) transitions.

Usage:
    python extract_tetramer_domain_variants.py
        # Runs the synthetic test, then defaults --data-dir to the folder
        # this script itself is sitting in -- same convention as
        # run_pipeline.py. If variant_layer_features_v1.csv is in that
        # folder, it processes real data automatically.
    python extract_tetramer_domain_variants.py --data-dir <path> [--output <path>]
        # Explicit override if the CSV lives somewhere else.

--data-dir should be the SAME folder run_pipeline.py was run against --
this script reads its outputs, it does not recompute anything.
"""

import os
# Windows threading fix -- standing requirement, applied before numeric imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import sys
from pathlib import Path
import pandas as pd

TETRAMER_LOW = 319   # inclusive
TETRAMER_HIGH = 360  # inclusive

LAYER_FEATURES_FILE = "variant_layer_features_v1.csv"
DISTANCE_SCORES_FILE = "variant_distance_scores_v1.csv"


def filter_tetramer_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to TP53 variants with protein position in
    [TETRAMER_LOW, TETRAMER_HIGH], inclusive on both ends. Boundary
    inclusivity is asserted by the synthetic test below -- do not change
    the comparison operators without re-running that test."""
    mask = (
        (df["gene"] == "TP53")
        & df["position"].notna()
        & (df["position"] >= TETRAMER_LOW)
        & (df["position"] <= TETRAMER_HIGH)
    )
    return df.loc[mask].copy()


def flag_current_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add current_q3_status / current_q4_status: 'undefined' if the
    existing q_3/q_4 value is null, else 'resolved'. This is the
    narrower, structural-transition-only view (what Block 2/3 need)."""
    out = df.copy()
    out["current_q3_status"] = out["q_3"].isna().map({True: "undefined", False: "resolved"})
    out["current_q4_status"] = out["q_4"].isna().map({True: "undefined", False: "resolved"})
    return out


def merge_policy_action(df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """If variant_distance_scores_v1.csv exists (run_pipeline.py has been
    run through Step 3), merge in the authoritative policy_action verdict.
    If not present, add the column as NaN and note it -- do not fabricate
    a value."""
    path = data_dir / DISTANCE_SCORES_FILE
    out = df.copy()
    if path.exists():
        dist = pd.read_csv(path)
        out = out.merge(
            dist[["variant_id", "policy_action", "n_missing_transitions"]],
            on="variant_id", how="left", suffixes=("", "_from_distance_file"),
        )
    else:
        out["policy_action"] = pd.NA
        print(f"  [i] {DISTANCE_SCORES_FILE} not found in {data_dir} -- "
              f"policy_action left blank (run Step 3 of run_pipeline.py first "
              f"if you need it).")
    return out


def build_output_table(df: pd.DataFrame) -> pd.DataFrame:
    """Real-schema output columns: variant_id, position, consequence,
    q_1, q_2, q_3, q_4, current_q3_status, current_q4_status,
    n_missing_transitions, policy_action, function_class."""
    cols = [
        "variant_id", "position", "consequence",
        "q_1", "q_2", "q_3", "q_4",
        "current_q3_status", "current_q4_status",
        "n_missing_transitions", "policy_action", "function_class",
    ]
    present = [c for c in cols if c in df.columns]
    return df[present]


# =============================================================================
# SYNTHETIC TEST -- must pass before real data is touched
# =============================================================================
def run_synthetic_test() -> None:
    fake = pd.DataFrame({
        "variant_id": [f"v{i:02d}" for i in range(16)],
        "gene": (["TP53"] * 15) + ["BRCA1"],  # last row must be excluded by gene filter
        "position": [300, 305, 310, 315, 318, 319, 320, 330,
                     345, 359, 360, 361, 362, 365, 370, 330],
        "consequence": ["missense"] * 16,
        "q_1": [0.05] * 16,
        "q_2": [0.03] * 16,
        "q_3": [None, 0.4, None, 0.6, None, None, 0.5, None,
                0.7, None, 0.3, 0.2, None, 0.1, None, 0.9],
        "q_4": [None, 0.4, None, None, None, 0.5, None, 0.6,
                None, 0.8, 0.2, None, None, 0.1, None, 0.9],
        "function_class": ["benign", "deleterious"] * 7 + ["benign", "benign"],
        "n_missing_transitions": [0] * 16,
    })

    filtered = filter_tetramer_variants(fake)

    # gene filter check
    assert "BRCA1" not in set(filtered["gene"]), "BRCA1 row must be excluded"

    # boundary inclusivity checks
    kept_positions = set(filtered["position"])
    assert 319 in kept_positions, "319 (lower bound) must be INCLUDED"
    assert 360 in kept_positions, "360 (upper bound) must be INCLUDED"
    assert 318 not in kept_positions, "318 (just below lower bound) must be EXCLUDED"
    assert 361 not in kept_positions, "361 (just above upper bound) must be EXCLUDED"

    # expected: TP53 rows at 319,320,330,345,359,360 = 6 rows
    # (the BRCA1 row at 330 must NOT be counted even though position matches)
    assert len(filtered) == 6, f"expected 6 rows in range, got {len(filtered)}"

    flagged = flag_current_status(filtered)
    out = build_output_table(flagged)

    expected_cols = [
        "variant_id", "position", "consequence", "q_1", "q_2", "q_3", "q_4",
        "current_q3_status", "current_q4_status", "n_missing_transitions",
        "function_class",
    ]
    assert list(out.columns) == expected_cols, f"schema mismatch: {list(out.columns)}"

    # spot-check position 319: q_3=None, q_4=0.5
    row_319 = out.loc[out["position"] == 319].iloc[0]
    assert row_319["current_q3_status"] == "undefined"
    assert row_319["current_q4_status"] == "resolved"

    print("SYNTHETIC TEST PASSED")
    print("  Gene filter confirmed (BRCA1 row excluded despite matching position)")
    print("  Boundary inclusivity confirmed (319 and 360 included, 318 and 361 excluded)")
    print(f"  Filtered 15 TP53 candidate rows -> {len(filtered)} in tetramer domain")
    print(f"  Output schema (no policy_action, no distance-scores file in this test): {list(out.columns)}")
    print("\nFiltered synthetic subset:")
    print(out.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None,
                         help="Folder containing variant_layer_features_v1.csv "
                              "(same folder run_pipeline.py was run against)")
    parser.add_argument("--output", type=str,
                         default="tp53_tetramer_variant_subset.csv",
                         help="Output filename, written inside --data-dir")
    args = parser.parse_args()

    run_synthetic_test()

    # Default to the folder this script itself is sitting in -- same
    # convention as run_pipeline.py -- rather than requiring --data-dir
    # to be typed every time when the script and the CSV are already
    # in the same folder.
    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parent
    layer_path = data_dir / LAYER_FEATURES_FILE
    if not layer_path.exists():
        print(f"\n{LAYER_FEATURES_FILE} not found in {data_dir}. "
              f"Synthetic test passed above, but real data was not processed. "
              f"Either put this script in the same folder as "
              f"{LAYER_FEATURES_FILE}, or pass --data-dir <path> explicitly.")
        return

    df = pd.read_csv(layer_path)

    required_cols = ["variant_id", "gene", "position", "consequence",
                      "q_1", "q_2", "q_3", "q_4", "function_class",
                      "n_missing_transitions"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"ERROR: {LAYER_FEATURES_FILE} is missing expected columns "
              f"{missing_cols}. This means run_pipeline.py's output schema "
              f"has changed since this script was written -- re-confirm "
              f"before proceeding, do not guess. Aborting.")
        sys.exit(1)

    filtered = filter_tetramer_variants(df)
    flagged = flag_current_status(filtered)
    flagged = merge_policy_action(flagged, data_dir)
    out = build_output_table(flagged)

    out_path = data_dir / args.output
    out.to_csv(out_path, index=False)

    n_total = len(filtered)
    n_q34_undefined = int(((flagged["current_q3_status"] == "undefined") |
                            (flagged["current_q4_status"] == "undefined")).sum())
    n_q34_resolved = n_total - n_q34_undefined

    print(f"\nREAL DATA SUMMARY -- TP53 variants, tetramer domain "
          f"({TETRAMER_LOW}-{TETRAMER_HIGH})")
    print(f"  Total variants in range: {n_total}")
    print(f"  Currently q3/q4-undefined (structural transitions only): {n_q34_undefined}")
    print(f"  Already q3/q4-resolved: {n_q34_resolved}")
    if "policy_action" in out.columns and out["policy_action"].notna().any():
        n_flag_undefined = int((out["policy_action"] == "flag_undefined").sum())
        print(f"  Currently flag_undefined per full reweighting policy "
              f"(all 4 transitions): {n_flag_undefined}")
    print(f"  Written to: {out_path}")


if __name__ == "__main__":
    main()