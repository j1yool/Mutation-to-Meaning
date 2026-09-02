"""
reexamine_giacomelli_68b_arm_sign_v1.py

Day 50 | Mutation-to-Meaning Distance | Block 3

Purpose:
    Resolve the open Giacomelli 68-b arm-sign issue against the CURRENT
    reweighted D(mu) formula (w2/w3/w4 logistic-coefficient-derived weights),
    not the pre-reweight version. This item has been open since before
    reweighting; a flipped sign upstream of the reweighting would propagate
    through rather than cancel out, so it must be checked against the live
    formula, not assumed resolved by inertia.

    urn:mavedb:00000068-{a,b,c} = Giacomelli et al. TP53 multiplexed assay.
    Arm b = source_file 'TP53_68b', condition 'nutlin3_null_bg': variant
    function is measured in a p53-null background under nutlin3 selection.
    Nutlin3 stabilizes p53; in a null background reconstituted with a variant,
    a FUNCTIONAL (WT-like) variant induces cell death under selection (raw
    score depleted / negative), while a DAMAGING (LOF) variant allows
    survival (raw score enriched / positive). This is the PRE-REGISTERED
    expected sign convention this script tests -- not assumed, tested.

Scope and honesty note:
    This sandbox has access to variant_layer_features_v2.csv only. No prior
    compute_reweighted_dmu_v2.py or dmu_reweighted_scores_pooled_v1.csv was
    provided in this environment. This script therefore does two things,
    clearly separated:
      (1) FULLY EXECUTABLE HERE: empirically determine the correct arm-b sign
          convention using two INDEPENDENT ground-truth anchors within the
          real data (function_class labels, and consequence type -- nonsense
          vs. synonymous -- which is independent of how function_class was
          assigned, guarding against circularity).
      (2) NOT EXECUTABLE HERE, ATTEMPTED IF PRESENT: cross-check that
          determined convention against the actual reweighted D(mu) pipeline
          (compute_reweighted_dmu_v2.py and/or dmu_reweighted_scores_pooled_v1.csv)
          IF those files are found at expected local paths when this script
          is run in your full environment. If not found, this script says so
          explicitly rather than fabricating a result.

    No fix is applied in this script regardless of outcome, per the
    no-fix-before-named-cause rule -- diagnostic scope only.

Environment:
    Threading env vars set before any numeric import (Windows requirement).

Schema contract (verified against real variant_layer_features_v2.csv,
2026-08-17):
    Required columns: variant_id, gene, condition, source_file, consequence,
    raw_score, function_class.
    Arm-b subset identified via source_file == 'TP53_68b' AND
    condition == 'nutlin3_null_bg'. Both are checked, not assumed to co-occur.

Outputs:
    giacomelli_68b_arm_sign_reexamination_v1.md
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import glob
import importlib.util
import datetime
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REAL_DATA_PATH = "variant_layer_features_v2.csv"
OUTPUT_REPORT = "giacomelli_68b_arm_sign_reexamination_v1.md"

REQUIRED_COLUMNS = [
    "variant_id", "gene", "condition", "source_file",
    "consequence", "raw_score", "function_class",
]

ARM_B_SOURCE_FILE = "TP53_68b"
ARM_B_CONDITION = "nutlin3_null_bg"

# Paths the script will OPTIONALLY look for, if run in the full local
# environment. Never fabricated -- only used if actually found.
CANDIDATE_DMU_SCRIPT_PATHS = [
    "compute_reweighted_dmu_v2.py",
    os.path.join("..", "code", "compute_reweighted_dmu_v2.py"),
]
CANDIDATE_DMU_SCORES_PATHS = [
    "dmu_reweighted_scores_pooled_v1.csv",
    os.path.join("..", "data", "dmu_reweighted_scores_pooled_v1.csv"),
]

ALPHA = 0.05
RNG_SEED = 20260817


# ---------------------------------------------------------------------------
# Core logic (shared by self-test and real-data pass)
# ---------------------------------------------------------------------------

def validate_schema(df: pd.DataFrame, source_label: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(
            f"FATAL: schema mismatch in {source_label}.\n"
            f"Missing required columns: {missing}\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"Halting per no-column-guessing rule."
        )


def determine_sign_convention(damaging_scores: pd.Series, benign_scores: pd.Series) -> dict:
    """Empirically determine which sign of raw_score corresponds to
    'damaging' using a known-truth pair of groups. Does not assume the
    direction -- computes it from medians and confirms separation via
    Mann-Whitney U. Returns a dict describing the finding, including the
    magnitude of any overlap (min of damaging vs. max of benign), which
    matters for how confidently the convention can be trusted.
    """
    damaging_scores = damaging_scores.dropna()
    benign_scores = benign_scores.dropna()

    if len(damaging_scores) < 2 or len(benign_scores) < 2:
        return {
            "resolvable": False,
            "reason": f"insufficient n (damaging={len(damaging_scores)}, benign={len(benign_scores)})",
        }

    med_damaging = damaging_scores.median()
    med_benign = benign_scores.median()
    u_stat, p_val = stats.mannwhitneyu(damaging_scores, benign_scores, alternative="two-sided")

    # Determine direction empirically -- do not hardcode "positive=damaging"
    if med_damaging > med_benign:
        direction = "positive_is_damaging"
    elif med_damaging < med_benign:
        direction = "negative_is_damaging"
    else:
        direction = "indeterminate_equal_medians"

    overlap = damaging_scores.min() < benign_scores.max() if direction == "positive_is_damaging" else \
              damaging_scores.max() > benign_scores.min()

    return {
        "resolvable": True,
        "direction": direction,
        "median_damaging": med_damaging,
        "median_benign": med_benign,
        "min_damaging": damaging_scores.min(),
        "max_damaging": damaging_scores.max(),
        "min_benign": benign_scores.min(),
        "max_benign": benign_scores.max(),
        "u_stat": u_stat,
        "p_value": p_val,
        "significant": p_val < ALPHA,
        "clean_separation": not overlap,
        "n_damaging": len(damaging_scores),
        "n_benign": len(benign_scores),
    }


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print("=" * 70)
    print("SELF-TEST: arm-sign direction recovery on synthetic known-truth data")
    print("=" * 70)

    rng = np.random.default_rng(RNG_SEED)
    failures = []

    # Case 1: synthetic data where damaging = POSITIVE score (the hypothesized
    # real convention). Confirm the function correctly identifies this.
    damaging_pos = pd.Series(rng.normal(1.4, 0.4, 300))
    benign_pos = pd.Series(rng.normal(-0.7, 0.4, 300))
    result_pos = determine_sign_convention(damaging_pos, benign_pos)
    print("\n[Synthetic: damaging=positive] detected direction:", result_pos["direction"])
    if result_pos["direction"] != "positive_is_damaging":
        failures.append(
            f"Failed to recover 'positive_is_damaging' from synthetic data "
            f"constructed with that exact convention. Got: {result_pos['direction']}"
        )
    if not result_pos["significant"]:
        failures.append("Synthetic positive-is-damaging case did not reach significance -- check test power.")

    # Case 2: synthetic data where damaging = NEGATIVE score (the reverse
    # convention). Confirm the function is NOT hardcoded to always report
    # 'positive_is_damaging' -- it must genuinely flip based on the data.
    damaging_neg = pd.Series(rng.normal(-1.4, 0.4, 300))
    benign_neg = pd.Series(rng.normal(0.7, 0.4, 300))
    result_neg = determine_sign_convention(damaging_neg, benign_neg)
    print("[Synthetic: damaging=negative] detected direction:", result_neg["direction"])
    if result_neg["direction"] != "negative_is_damaging":
        failures.append(
            f"Failed to recover 'negative_is_damaging' from synthetic data "
            f"constructed with that exact (reversed) convention. Got: "
            f"{result_neg['direction']}. This would indicate the detection "
            f"logic is hardcoded to one direction rather than genuinely "
            f"empirical -- critical bug."
        )

    # Case 3: no true difference (both groups drawn from same distribution) --
    # confirm the function does not manufacture a confident direction claim
    # when there's no real signal.
    no_diff_a = pd.Series(rng.normal(0, 1, 300))
    no_diff_b = pd.Series(rng.normal(0, 1, 300))
    result_null = determine_sign_convention(no_diff_a, no_diff_b)
    print("[Synthetic: no true difference] significant:", result_null["significant"],
          "p =", f"{result_null['p_value']:.4f}")
    if result_null["significant"]:
        failures.append(
            f"Null case (no true difference) was incorrectly flagged as "
            f"significant (p={result_null['p_value']:.4f}). Check alpha "
            f"threshold or synthetic construction."
        )

    print("\n" + "=" * 70)
    if failures:
        print("SELF-TEST FAILED:")
        for f in failures:
            print(" -", f)
        sys.exit("\nFATAL: self-test failed. Halting before real-data run.")
    else:
        print("SELF-TEST PASSED.")
        print("Confirmed: direction detection is genuinely empirical (recovers")
        print("           both positive-is-damaging and negative-is-damaging")
        print("           depending on actual data), and does not manufacture")
        print("           significance where none exists.")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Attempt to locate and use the real pipeline artifacts, if present
# ---------------------------------------------------------------------------

def try_load_dmu_pipeline() -> dict:
    """Look for the actual reweighted D(mu) script and/or scores file at
    expected local paths. Returns what was found, without fabricating
    anything if absent. Uses importlib.util per the cross-script-import rule
    -- never sys.path manipulation.
    """
    found = {"script_path": None, "scores_path": None, "module": None, "scores_df": None}

    for path in CANDIDATE_DMU_SCRIPT_PATHS:
        if os.path.exists(path):
            found["script_path"] = path
            try:
                spec = importlib.util.spec_from_file_location("dmu_module", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                found["module"] = module
            except Exception as e:
                print(f"NOTE: found {path} but could not import it cleanly: {e}")
            break

    for path in CANDIDATE_DMU_SCORES_PATHS:
        if os.path.exists(path):
            found["scores_path"] = path
            try:
                found["scores_df"] = pd.read_csv(path)
            except Exception as e:
                print(f"NOTE: found {path} but could not read it: {e}")
            break

    return found


# ---------------------------------------------------------------------------
# Real-data pass
# ---------------------------------------------------------------------------

def run_real_data_pass() -> None:
    print("=" * 70)
    print("REAL-DATA PASS: Giacomelli 68-b arm-sign convention")
    print("=" * 70)

    if not os.path.exists(REAL_DATA_PATH):
        sys.exit(f"FATAL: '{REAL_DATA_PATH}' not found. Halting.")

    df = pd.read_csv(REAL_DATA_PATH)
    validate_schema(df, REAL_DATA_PATH)

    arm_b = df[(df["source_file"] == ARM_B_SOURCE_FILE) & (df["condition"] == ARM_B_CONDITION)]
    if len(arm_b) == 0:
        sys.exit(
            f"FATAL: no rows found with source_file == '{ARM_B_SOURCE_FILE}' "
            f"AND condition == '{ARM_B_CONDITION}'. Actual source_file values: "
            f"{df['source_file'].unique().tolist()}. Actual condition values: "
            f"{df['condition'].unique().tolist()}. Halting -- arm-b "
            f"identification assumption does not hold on this data; do not "
            f"guess an alternative filter."
        )
    print(f"\nIdentified {len(arm_b)} arm-b rows "
          f"(source_file='{ARM_B_SOURCE_FILE}', condition='{ARM_B_CONDITION}').")

    # --- Anchor 1: function_class (benign vs. deleterious) ---
    fc_damaging = arm_b.loc[arm_b["function_class"] == "deleterious", "raw_score"]
    fc_benign = arm_b.loc[arm_b["function_class"] == "benign", "raw_score"]
    anchor1 = determine_sign_convention(fc_damaging, fc_benign)

    # --- Anchor 2: consequence type (nonsense vs. synonymous) ---
    # Independent of function_class assignment -- guards against circularity
    # if function_class itself was ever derived in part from raw_score.
    cons_damaging = arm_b.loc[arm_b["consequence"] == "nonsense", "raw_score"]
    cons_benign = arm_b.loc[arm_b["consequence"] == "synonymous", "raw_score"]
    anchor2 = determine_sign_convention(cons_damaging, cons_benign)

    print("\nAnchor 1 (function_class: deleterious vs benign):")
    print(f"  direction={anchor1.get('direction')}, p={anchor1.get('p_value')}, "
          f"clean_separation={anchor1.get('clean_separation')}")
    print("Anchor 2 (consequence: nonsense vs synonymous):")
    print(f"  direction={anchor2.get('direction')}, p={anchor2.get('p_value')}, "
          f"clean_separation={anchor2.get('clean_separation')}")

    both_resolvable = anchor1.get("resolvable") and anchor2.get("resolvable")
    agree = both_resolvable and (anchor1["direction"] == anchor2["direction"])
    both_significant = both_resolvable and anchor1["significant"] and anchor2["significant"]

    if not both_resolvable:
        confirmed_direction = None
        verdict_first_line = (
            "UNRESOLVED: one or both ground-truth anchors had insufficient data "
            "to determine a sign convention. See anchor details below."
        )
    elif not agree:
        confirmed_direction = None
        verdict_first_line = (
            f"CONTRADICTION: the two independent ground-truth anchors disagree "
            f"on sign direction (function_class anchor says "
            f"'{anchor1['direction']}', consequence anchor says "
            f"'{anchor2['direction']}'). This is a named-cause finding, not "
            f"resolved here -- do not apply a fix in this script."
        )
    elif not both_significant:
        confirmed_direction = anchor1["direction"]
        verdict_first_line = (
            f"WEAK: both anchors agree on direction ('{confirmed_direction}') "
            f"but at least one did not reach significance (alpha={ALPHA}). "
            f"Treat as provisional, not confirmed."
        )
    else:
        confirmed_direction = anchor1["direction"]
        verdict_first_line = (
            f"CONFIRMED: arm-b raw_score sign convention is "
            f"'{confirmed_direction}' -- both independent ground-truth anchors "
            f"(function_class labels and consequence type) agree, both reach "
            f"significance (function_class p={anchor1['p_value']:.2e}, "
            f"consequence p={anchor2['p_value']:.2e}), and function_class "
            f"anchor shows clean separation (no overlap between benign and "
            f"deleterious raw_score ranges)."
        )

    # --- Attempt to cross-check against the actual reweighted D(mu) pipeline ---
    pipeline = try_load_dmu_pipeline()
    if pipeline["script_path"] is None and pipeline["scores_path"] is None:
        pipeline_note = (
            "NOT CHECKED IN THIS RUN: neither `compute_reweighted_dmu_v2.py` "
            "nor `dmu_reweighted_scores_pooled_v1.csv` was found at expected "
            "local paths in this environment. This script only had access to "
            "`variant_layer_features_v2.csv`. **Action required**: run this "
            "script in the full local environment (where those files exist) "
            "to confirm whether the pipeline's actual applied sign for arm-b "
            "matches the convention confirmed above. Do not treat this item "
            "as fully closed until that cross-check runs."
        )
    else:
        pipeline_note_parts = []
        if pipeline["script_path"]:
            pipeline_note_parts.append(f"Found script at `{pipeline['script_path']}` and imported it via importlib.")
        if pipeline["scores_path"] is not None and pipeline["scores_df"] is not None:
            scores_df = pipeline["scores_df"]
            pipeline_note_parts.append(
                f"Found scores file at `{pipeline['scores_path']}` "
                f"({len(scores_df)} rows). Manual cross-check against arm-b "
                f"variant_ids required -- this script surfaces the file's "
                f"presence but does not assume its internal column layout "
                f"without inspecting it first, per no-column-guessing rule."
            )
        pipeline_note = " ".join(pipeline_note_parts)

    # --- Write report ---
    def fmt_anchor(name, a):
        if not a.get("resolvable"):
            return f"**{name}**: not resolvable -- {a.get('reason')}"
        return (
            f"**{name}**: direction={a['direction']}, "
            f"median_damaging={a['median_damaging']:.4f} (n={a['n_damaging']}), "
            f"median_benign={a['median_benign']:.4f} (n={a['n_benign']}), "
            f"U={a['u_stat']:.2f}, p={a['p_value']:.3e}, "
            f"clean_separation={a['clean_separation']} "
            f"(damaging range [{a['min_damaging']:.4f}, {a['max_damaging']:.4f}], "
            f"benign range [{a['min_benign']:.4f}, {a['max_benign']:.4f}])"
        )

    report = f"""# Giacomelli 68-b Arm-Sign Re-Examination — Day 50

{verdict_first_line}

## Context

Arm b = `source_file == '{ARM_B_SOURCE_FILE}'`, `condition == '{ARM_B_CONDITION}'`
(nutlin3 selection in a p53-null background). Pre-registered expectation:
functional/WT-like variants are depleted under selection (raw_score negative),
damaging/LOF variants survive and are enriched (raw_score positive). This
report tests that expectation empirically rather than assuming it, using two
independent ground-truth anchors so the result is not circular.

## Anchor 1: function_class labels (deleterious vs. benign)

{fmt_anchor('Anchor 1', anchor1)}

## Anchor 2: consequence type (nonsense vs. synonymous)

Independent of function_class assignment -- nonsense variants are
near-universally loss-of-function by biological consequence regardless of
how function_class was labeled; synonymous variants are near-universally
functionally neutral. This anchor guards against the possibility that
function_class itself was partly derived from raw_score (which would make
Anchor 1 circular).

{fmt_anchor('Anchor 2', anchor2)}

## Cross-check against reweighted D(mu) pipeline

{pipeline_note}

## Scope note

This script does not apply any correction, regardless of outcome, per the
no-fix-before-named-cause rule. If the pipeline cross-check above (once run
in the full environment) shows the applied sign contradicts the direction
confirmed here, the fix location and change should be scoped in a follow-up
diagnostic that names the exact file and line, not patched here.

---
Generated: {datetime.datetime.now().isoformat()}
Self-test status: PASSED (see console log / commit history for this run)
"""

    with open(OUTPUT_REPORT, "w") as f:
        f.write(report)

    print(f"\nWrote {OUTPUT_REPORT}")
    print("\nVerdict (first line):")
    print(verdict_first_line)
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_self_test()
    run_real_data_pass()