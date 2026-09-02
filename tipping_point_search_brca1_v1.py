"""
tipping_point_search_brca1_v1.py

Day 53, Block 3 (Mutation-to-Meaning) — mutation-to-meaning-distance repo.

Purpose
-------
Day 52's tipping_point_search_v1.py found the pan-comparator (TP53-only)
crossover fill_value = 0.3315 -- the fill value at which the median gap
(VUS - benign) flips sign. This script re-runs the IDENTICAL sweep logic
restricted to BRCA1 rows only, so the two crossover values can be compared
directly:

  - BRCA1 crossover close to 0.3315   -> sign-flip generalizes across genes,
    D(mu) property is gene-general.
  - BRCA1 crossover far from 0.3315 (esp. near 1.0), or no crossover at all
    within BRCA1 -> Day 48's sign-flip is at least partly TP53-specific
    and/or Giacomelli-assay-specific, not a general D(mu) property. The
    CONFIRMED-status writeup needs qualification either way this lands.

Convention compliance
----------------------
- Threading env vars set before any numeric import.
- sweep_fill_values, find_crossover, synthetic_self_test, and
  load_pipeline_module are IMPORTED from tipping_point_search_v1.py via
  importlib.util.spec_from_file_location -- NOT reimplemented. The only
  new logic in this file is the gene restriction (TP53 -> BRCA1) applied
  to the same real-data loading path Day 52 used.
- synthetic_self_test() reused as-is: it validates the sweep/crossover
  math on synthetic data with an engineered known crossover, and that
  math is gene-agnostic -- there is nothing BRCA1-specific to re-test.
- Schema validated via the same load_and_validate/REQUIRED_COLS path as
  Day 52; sys.exit(1) with actual columns on drift (reused, not guessed).
- One diagnostic maximum: if BRCA1 complete-case n is too small for a
  meaningful sweep (n<5 either side), report that plainly and stop --
  do not fabricate a crossover on an underpowered group.

REQUIRED: tipping_point_search_v1.py must exist in the same directory
(REPO_ROOT), unedited, as the source of the reused functions above.
"""

import os

# --- Threading env vars: MUST be set before any numeric import ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import importlib.util
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================================
# CONFIG — EDIT ME (must match tipping_point_search_v1.py's REPO_ROOT)
# ============================================================

REPO_ROOT = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"

PARENT_SCRIPT_PATH = os.path.join(REPO_ROOT, "tipping_point_search_v1.py")
SWEEP_OUTPUT_CSV = os.path.join(REPO_ROOT, "tipping_point_sweep_brca1_v1.csv")

# Day 52's pan-comparator (TP53-only) crossover, for direct comparison.
PAN_GENE_CROSSOVER = 0.3315

TARGET_GENE = "BRCA1"


def load_parent_module():
    """Import tipping_point_search_v1.py as a module so its sweep,
    crossover-detection, self-test, and pipeline-loading functions can be
    reused verbatim -- per the no-reimplementation convention."""
    if not os.path.exists(PARENT_SCRIPT_PATH):
        sys.exit(f"[FATAL] PARENT_SCRIPT_PATH does not exist: {PARENT_SCRIPT_PATH}. "
                  f"tipping_point_search_v1.py must be present in REPO_ROOT unedited.")

    spec = importlib.util.spec_from_file_location("tipping_point_search_v1", PARENT_SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required_attrs = [
        "sweep_fill_values", "find_crossover", "synthetic_self_test",
        "load_pipeline_module", "FILL_STEP",
    ]
    missing_attrs = [a for a in required_attrs if not hasattr(module, a)]
    if missing_attrs:
        sys.exit(
            f"[FATAL] tipping_point_search_v1.py is missing expected "
            f"attributes: {missing_attrs}\n"
            f"Actually available: {[n for n in dir(module) if not n.startswith('_')]}\n"
            f"The parent script has changed since this file was written -- "
            f"re-diagnose before updating this script's assumptions."
        )
    return module


def main():
    print("=" * 70)
    print(f"tipping_point_search_brca1_v1.py — run at {datetime.now().isoformat()}")
    print("=" * 70)

    if not os.path.isdir(REPO_ROOT):
        sys.exit(f"[FATAL] REPO_ROOT does not exist: {REPO_ROOT}. Edit REPO_ROOT in CONFIG.")

    original_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        parent = load_parent_module()

        # --- Reused self-test: gene-agnostic sweep/crossover math, tested
        # once against synthetic data with a known engineered crossover.
        # Nothing BRCA1-specific to add here.
        pipeline_module = parent.load_pipeline_module()
        parent.synthetic_self_test(pipeline_module)

        df = pipeline_module.load_and_validate(
            pipeline_module.INPUT_PATH, pipeline_module.REQUIRED_COLS
        )
    finally:
        os.chdir(original_cwd)

    GENE_COL = pipeline_module.GENE_COL
    CANONICAL_COL = pipeline_module.CANONICAL_COL
    Q2_COL = pipeline_module.Q2_COL
    Q3_COL = pipeline_module.Q3_COL
    Q4_COL = pipeline_module.Q4_COL
    CLASS_COL = pipeline_module.CLASS_COL
    compute_dmu_reweighted = pipeline_module.compute_dmu_reweighted

    canonical = df[df[CANONICAL_COL].astype(str) == "True"].copy()

    # --- VUS: BRCA1 only, complete-case, untouched across the sweep. ---
    vus_rows = canonical[
        (canonical[GENE_COL] == TARGET_GENE) & (canonical[CLASS_COL] == "VUS")
    ].copy()
    vus_complete = vus_rows.dropna(subset=[Q2_COL, Q3_COL, Q4_COL]).copy()

    # --- Benign: BRCA1-only comparator (mirrors Day 52's TP53-only call). ---
    benign_rows, _del_rows = pipeline_module.select_comparator_groups(canonical, TARGET_GENE)

    if len(vus_complete) < 5 or len(benign_rows) < 5:
        sys.exit(
            f"[FATAL] BRCA1 group(s) too small for a meaningful sweep. "
            f"VUS complete-case={len(vus_complete)}, benign={len(benign_rows)}. "
            f"Report this n directly -- do not fabricate a crossover on an "
            f"underpowered group, and do not silently fall back to a "
            f"different threshold."
        )

    # --- Joint-missingness guard, identical to the parent script's check. ---
    xor_check = benign_rows[Q3_COL].isna() ^ benign_rows[Q4_COL].isna()
    if xor_check.sum() > 0:
        sys.exit(
            f"[FATAL] {int(xor_check.sum())} BRCA1 benign row(s) have exactly "
            f"one of q_3/q_4 missing, contradicting the joint-missingness "
            f"pattern the parent script assumes for TP53. Named-cause "
            f"investigation required before proceeding -- do not assume the "
            f"TP53 missingness pattern carries over to BRCA1."
        )

    benign_complete = benign_rows.dropna(subset=[Q2_COL, Q3_COL, Q4_COL]).copy()
    benign_missing = benign_rows[benign_rows[Q3_COL].isna()].copy()

    if len(benign_complete) + len(benign_missing) != len(benign_rows):
        sys.exit(
            f"[FATAL] Row accounting broken: complete ({len(benign_complete)}) + "
            f"missing ({len(benign_missing)}) != total benign ({len(benign_rows)}). "
            f"Not proceeding."
        )

    vus_complete["dmu"] = compute_dmu_reweighted(
        vus_complete[Q2_COL], vus_complete[Q3_COL], vus_complete[Q4_COL]
    )
    benign_complete["dmu"] = compute_dmu_reweighted(
        benign_complete[Q2_COL], benign_complete[Q3_COL], benign_complete[Q4_COL]
    )

    print(f"BRCA1 VUS complete-case n={len(vus_complete)}")
    print(f"BRCA1 benign complete-case n={len(benign_complete)}, "
          f"jointly-missing n={len(benign_missing)}, total n={len(benign_rows)}")

    if len(benign_missing) == 0:
        sys.exit(
            f"[FATAL] Zero BRCA1 benign rows have jointly-missing q_3/q_4 -- "
            f"there is nothing to fill-sweep for this gene. This is a real, "
            f"reportable outcome (BRCA1's missingness pattern differs from "
            f"TP53's), not a bug. Report n=0 directly rather than forcing a "
            f"sweep with no missing rows to sweep."
        )

    observed_min = float(min(benign_complete[Q3_COL].min(), benign_complete[Q4_COL].min()))
    observed_max = float(max(benign_complete[Q3_COL].max(), benign_complete[Q4_COL].max()))
    print(f"Observed q_3/q_4 range (BRCA1 benign, complete-case): "
          f"[{observed_min:.4f}, {observed_max:.4f}]")

    fill_step = parent.FILL_STEP
    fill_floor = np.floor(observed_min / fill_step) * fill_step
    fill_range = np.round(np.arange(fill_floor, 1.0 + fill_step / 2, fill_step), 10)

    # --- Reused sweep + crossover-detection logic, not reimplemented. ---
    sweep_result = parent.sweep_fill_values(
        vus_complete["dmu"].to_numpy(),
        benign_complete["dmu"].to_numpy(),
        benign_missing[[Q2_COL, Q3_COL, Q4_COL]],
        Q2_COL, Q3_COL, Q4_COL,
        fill_range, compute_dmu_reweighted,
    )

    sweep_result.to_csv(SWEEP_OUTPUT_CSV, index=False)
    print(f"\nWrote sweep results ({len(sweep_result)} fill values) to: {SWEEP_OUTPUT_CSV}")

    crossover, in_range = parent.find_crossover(sweep_result)

    print("\n" + "=" * 70)
    print("BRCA1 TIPPING-POINT SWEEP RESULTS")
    print("=" * 70)
    print(sweep_result.to_string(index=False))
    print("=" * 70)

    if in_range:
        pct_of_range = (crossover - observed_min) / (1.0 - observed_min) * 100
        print(f"\nBRCA1 CROSSOVER DETECTED at fill_value = {crossover:.4f}")
        print(f"Observed empirical range: [{observed_min:.4f}, {observed_max:.4f}]")
        print(f"Crossover position: {pct_of_range:.1f}% of the way from the "
              f"observed floor to the worst case (1.0)")
        within_observed = crossover <= observed_max
        print(f"Crossover {'FALLS WITHIN' if within_observed else 'FALLS OUTSIDE'} "
              f"the observed empirical range.")
    else:
        print(f"\nNO CROSSOVER for BRCA1 across the full swept range "
              f"[{fill_range.min():.4f}, {fill_range.max():.4f}] -- "
              f"gap sign is stable across the entire plausible-to-worst-case range.")

    print("\n" + "=" * 70)
    print("COMPARISON TO PAN-GENE (TP53-only) CROSSOVER")
    print("=" * 70)
    if in_range:
        delta = crossover - PAN_GENE_CROSSOVER
        print(f"Pan-gene (TP53-only) crossover:  {PAN_GENE_CROSSOVER:.4f}")
        print(f"BRCA1-only crossover:             {crossover:.4f}")
        print(f"Delta:                             {delta:+.4f}")
        if abs(delta) <= 0.10:
            print("Delta is small -- consistent with the sign-flip GENERALIZING "
                  "across genes rather than being TP53/Giacomelli-specific.")
        else:
            print("Delta is large, or BRCA1 crossover sits much closer to 1.0 -- "
                  "consistent with the sign-flip being AT LEAST PARTLY "
                  "TP53-specific or Giacomelli-assay-specific, not a general "
                  "D(mu) property.")
    else:
        print(f"Pan-gene (TP53-only) crossover:  {PAN_GENE_CROSSOVER:.4f}")
        print("BRCA1-only crossover:             NONE within the swept range.")
        print("No crossover for BRCA1 within the observed-to-worst-case range is "
              "itself evidence AGAINST generalization -- the same sign-flip "
              "vulnerability that threatens the TP53 CONFIRMED verdict does not "
              "reproduce here.")

    print(
        "\nTranscribe the verdict, unhedged, as line one of "
        "tipping_point_verdict_v2.md, citing both crossover fill_values "
        "(or 'none') directly against each other."
    )


if __name__ == "__main__":
    main()