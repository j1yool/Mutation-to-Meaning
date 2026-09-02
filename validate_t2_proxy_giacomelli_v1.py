"""
validate_t2_proxy_giacomelli_v1.py

Day 58 | Mutation-to-Meaning Distance

Purpose
-------
Held-out validation: does the t2 proxy (AlphaMissense am_pathogenicity)
separate deleterious vs. benign variants on canonical Giacomelli arm-b
(TP53_68b, nutlin3_null_bg) rows, against the threshold LOCKED in
t2_proxy_decision_v1.md (centroid separation >= 0.419, Mann-Whitney
p ~ 0)? That threshold was fixed before this data existed specifically
so it cannot move now that results are in hand -- this script compares
against it, never redefines it.

Ground truth source
--------------------
variant_layer_features_v3.csv already has a 'function_class' column
with real Giacomelli-assay labels (benign / intermediate / deleterious
/ VUS / NaN) -- confirmed directly against the real file on Day 58.
No separate labels file is needed. This script uses only 'benign' and
'deleterious' rows from arm-b (source_file == 'TP53_68b'); 'intermediate'
rows are excluded from this two-group comparison by design (matches the
original Giacomelli binary functional/non-functional framing), not
dropped as missing data.

Inputs
------
  data/variant_layer_features_v3.csv  (for function_class ground truth)
  data/t2_proxy_scores_v1.tsv         (for t2_proxy values, from
                                        compute_t2_proxy_v2.py)

Output
------
  writing/t2_proxy_validation_v1.md   -- unhedged verdict, first line,
                                          stating CONFIRMED or FAILED
                                          against the locked threshold

Discipline
----------
- Thresholds are read from LOCKED constants below, never recomputed
  or loosened based on the result.
- A floor on matched-row count is checked before running the stats --
  if too few rows have both a t2_proxy value and a clean benign/
  deleterious label, this exits rather than reporting a statistic
  computed on too few points to mean anything.
- One diagnostic maximum: if this fails, it reports the real column
  values and counts, not a stack trace.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("validate_t2_proxy_giacomelli_v1.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# LOCKED per t2_proxy_decision_v1.md -- fixed before this data existed.
# This script compares against these values. It does not redefine them,
# regardless of what the real result turns out to be.
# ----------------------------------------------------------------------
LOCKED_CENTROID_SEP_THRESHOLD = 0.419
LOCKED_P_THRESHOLD = 1e-6  # operationalizing the decision doc's "p ~ 0"

ARM_B_SOURCE_FILE = "TP53_68b"
MIN_MATCHED_ROWS_PER_GROUP = 20  # floor set before seeing the result

SEARCH_ROOT = Path(__file__).resolve().parent


def find_file(filename: str, search_root: Path) -> str:
    matches = list(search_root.rglob(filename))
    if not matches:
        sys.exit(f"FATAL: could not find '{filename}' under {search_root}.")
    if len(matches) > 1:
        sys.exit(
            f"FATAL: found {len(matches)} copies of '{filename}':\n"
            + "\n".join(f"  {m}" for m in matches)
            + "\nPass the correct path explicitly."
        )
    log.info(f"Auto-discovered {filename} -> {matches[0]}")
    return str(matches[0])


def _compute_stats(benign_scores, deleterious_scores):
    """Extracted core stats logic, shared by self-test and real validate()."""
    centroid_sep = abs(np.mean(deleterious_scores) - np.mean(benign_scores))
    stat, p_value = mannwhitneyu(deleterious_scores, benign_scores, alternative="greater")
    return centroid_sep, p_value


def run_self_test():
    """
    Hand-derivable synthetic fixture: 25 benign scores clustered low
    (mean ~0.10), 25 deleterious scores clustered high (mean ~0.90).
    Expected centroid separation ~0.80 (well above the locked 0.419
    threshold) and p-value at floating-point-zero precision for two
    cleanly separated groups of this size -- this tests that the
    statistics pipeline is wired correctly, not that AlphaMissense is a
    good predictor.
    """
    log.info("=" * 60)
    log.info("SELF-TEST: centroid separation + Mann-Whitney U pipeline")
    log.info("=" * 60)

    rng = np.random.RandomState(42)
    benign_scores = rng.normal(0.10, 0.03, 25)
    deleterious_scores = rng.normal(0.90, 0.03, 25)

    centroid_sep, p_value = _compute_stats(benign_scores, deleterious_scores)

    expected_centroid_sep_approx = 0.80
    if abs(centroid_sep - expected_centroid_sep_approx) > 0.05:
        sys.exit(
            f"[SELF-TEST FAIL] centroid separation {centroid_sep:.4f}, "
            f"expected approximately {expected_centroid_sep_approx} "
            f"(+/- 0.05) for this fixture's known cluster means."
        )
    if p_value > 1e-6:
        sys.exit(
            f"[SELF-TEST FAIL] p-value {p_value:.3e} not small enough for "
            f"two cleanly separated 25-point clusters -- statistics "
            f"pipeline is likely wired incorrectly."
        )
    if not (centroid_sep >= LOCKED_CENTROID_SEP_THRESHOLD and p_value <= LOCKED_P_THRESHOLD):
        sys.exit(
            "[SELF-TEST FAIL] fixture designed to CONFIRM against the "
            "locked threshold did not -- pass/fail logic is broken."
        )

    log.info(f"[SELF-TEST PASS] centroid_sep={centroid_sep:.4f} "
             f"(~{expected_centroid_sep_approx} expected), "
             f"p={p_value:.3e}, correctly evaluates as CONFIRMED against "
             f"locked threshold on this cleanly-separated fixture.")
    log.info("=" * 60)


def validate(v3_path: str, t2_scores_path: str) -> dict:
    v3 = pd.read_csv(v3_path)
    for col in ("source_file", "function_class", "variant_id"):
        if col not in v3.columns:
            sys.exit(
                f"FATAL: v3 missing expected column '{col}'.\n"
                f"REAL COLUMNS: {list(v3.columns)}"
            )

    t2 = pd.read_csv(t2_scores_path, sep="\t")
    if "t2_proxy" not in t2.columns or "variant_id" not in t2.columns:
        sys.exit(
            f"FATAL: t2 scores file missing expected column(s).\n"
            f"REAL COLUMNS: {list(t2.columns)}"
        )

    arm_b = v3[v3["source_file"] == ARM_B_SOURCE_FILE].copy()
    log.info(f"Arm-b (Giacomelli, {ARM_B_SOURCE_FILE}) rows: {len(arm_b)}")

    labeled = arm_b[arm_b["function_class"].isin(["benign", "deleterious"])].copy()
    log.info(f"Arm-b rows with binary benign/deleterious label "
             f"(intermediate excluded by design): {len(labeled)} "
             f"({(labeled['function_class']=='benign').sum()} benign, "
             f"{(labeled['function_class']=='deleterious').sum()} deleterious)")

    merged = labeled.merge(
        t2[["variant_id", "t2_proxy", "matched"]],
        on="variant_id", how="left",
    )

    scored = merged[merged["matched"] == True].dropna(subset=["t2_proxy"])
    n_benign = (scored["function_class"] == "benign").sum()
    n_deleterious = (scored["function_class"] == "deleterious").sum()
    log.info(f"Arm-b rows with a real t2_proxy value AND a binary label: "
             f"{len(scored)} ({n_benign} benign, {n_deleterious} deleterious)")

    if n_benign < MIN_MATCHED_ROWS_PER_GROUP or n_deleterious < MIN_MATCHED_ROWS_PER_GROUP:
        sys.exit(
            f"FATAL: insufficient matched rows for a meaningful "
            f"validation. benign={n_benign}, deleterious={n_deleterious}, "
            f"floor={MIN_MATCHED_ROWS_PER_GROUP} per group (set before "
            f"seeing this result). Aborting rather than reporting "
            f"statistics on too few points."
        )

    benign_scores = scored.loc[scored["function_class"] == "benign", "t2_proxy"].values
    deleterious_scores = scored.loc[scored["function_class"] == "deleterious", "t2_proxy"].values

    centroid_sep, p_value = _compute_stats(benign_scores, deleterious_scores)

    passes = (centroid_sep >= LOCKED_CENTROID_SEP_THRESHOLD) and (p_value <= LOCKED_P_THRESHOLD)

    return {
        "n_benign": int(n_benign),
        "n_deleterious": int(n_deleterious),
        "benign_mean": float(np.mean(benign_scores)),
        "deleterious_mean": float(np.mean(deleterious_scores)),
        "centroid_sep": float(centroid_sep),
        "p_value": float(p_value),
        "passes": bool(passes),
    }


def write_findings_doc(result: dict, output_path: str) -> None:
    verdict = "CONFIRMED" if result["passes"] else "FAILED"
    doc = f"""# T2 Proxy (AlphaMissense) — Held-Out Giacomelli Arm-B Validation

## Verdict
{verdict} against the locked threshold (centroid separation >= {LOCKED_CENTROID_SEP_THRESHOLD}, p <= {LOCKED_P_THRESHOLD}).

## Result
- Deleterious mean t2_proxy: {result['deleterious_mean']:.4f} (n={result['n_deleterious']})
- Benign mean t2_proxy: {result['benign_mean']:.4f} (n={result['n_benign']})
- Centroid separation: {result['centroid_sep']:.4f} (locked threshold: {LOCKED_CENTROID_SEP_THRESHOLD})
- Mann-Whitney U p-value (deleterious > benign): {result['p_value']:.3e} (locked threshold: {LOCKED_P_THRESHOLD})

## Scope
This validation uses canonical Giacomelli arm-b (TP53_68b, nutlin3_null_bg)
rows only, restricted to binary benign/deleterious function_class labels.
Intermediate-class rows are excluded from this comparison by design, not
as missing data. This does not establish the t2 proxy's performance on
VUS rows, on other MaveDB conditions (arm-a, arm-c), or on BRCA1.

## Threshold provenance
The threshold compared against here was locked in t2_proxy_decision_v1.md
before this validation was run. It was not adjusted after seeing this
result.
"""
    Path(output_path).write_text(doc)
    log.info(f"Findings doc written to {output_path}")
    log.info(f"VERDICT: {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-path", default=None)
    parser.add_argument("--t2-scores-path", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()

    run_self_test()
    if args.self_test_only:
        log.info("Self-test-only mode: exiting before real data.")
        return

    if args.v3_path is None:
        args.v3_path = find_file("variant_layer_features_v3.csv", SEARCH_ROOT)
    if args.t2_scores_path is None:
        args.t2_scores_path = find_file("t2_proxy_scores_v1.tsv", SEARCH_ROOT)
    if args.output is None:
        args.output = str(Path(args.v3_path).parent.parent / "writing" / "t2_proxy_validation_v1.md")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    result = validate(args.v3_path, args.t2_scores_path)
    write_findings_doc(result, args.output)


if __name__ == "__main__":
    main()