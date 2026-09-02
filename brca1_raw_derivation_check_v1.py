"""
brca1_raw_derivation_check_v1.py

Day 46, Block 1 addendum — Mutation-to-Meaning Distance

Purpose
-------
Edward supplied the raw MaveDB download for urn:mavedb:00000097-0-2
(Findlay et al. 2018, BRCA1 SGE) — urn_mavedb_00000097-0-2_scores.csv.
This script checks whether variant_layer_features_v1.csv's BRCA1
raw_score column was actually derived from that raw file (exact match)
or merely resembles it (which would itself be a red flag, since two
independently-produced files should never match to full float precision
by coincidence).

Synthetic test runs first: a clean matched pair and a deliberately
perturbed pair are both checked to confirm the matcher correctly
distinguishes "derived from" vs "merely similar to."
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
RAW_SCORES_FILE = "urn_mavedb_00000097-0-2_scores.csv"
LAYER_FEATURES_FILE = "variant_layer_features_v1.csv"
EXACT_MATCH_TOLERANCE = 1e-9


def check_derivation(raw_path: Path, layer_features_path: Path, gene: str = "BRCA1") -> dict:
    raw = pd.read_csv(raw_path)
    lf = pd.read_csv(layer_features_path)
    sub = lf[lf["gene"] == gene].copy()

    if "accession" not in raw.columns or "score" not in raw.columns:
        return {"check": "raw_derivation", "pass": False, "reason": "raw file missing expected accession/score columns"}

    merged = raw.merge(sub, left_on="accession", right_on="variant_id", how="inner")
    n_raw = len(raw)
    n_processed = len(sub)
    n_merged = len(merged)

    if n_merged == 0:
        return {
            "check": "raw_derivation", "pass": False,
            "reason": "No variant_id overlap between raw file and processed file — cannot be a derivation.",
            "n_raw": n_raw, "n_processed": n_processed, "n_merged": 0,
        }

    diff = (merged["score"] - merged["raw_score"]).abs()
    n_exact = int((diff < EXACT_MATCH_TOLERANCE).sum())
    frac_exact = n_exact / n_merged
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())

    # Full derivation = every row overlaps AND every overlapping row matches exactly.
    full_row_coverage = (n_raw == n_processed == n_merged)
    full_value_match = (frac_exact == 1.0)

    return {
        "check": "raw_derivation",
        "pass": bool(full_row_coverage and full_value_match),
        "n_raw": n_raw,
        "n_processed": n_processed,
        "n_merged": n_merged,
        "n_exact_value_matches": n_exact,
        "frac_exact_value_matches": frac_exact,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "full_row_coverage": full_row_coverage,
        "full_value_match": full_value_match,
    }


def run_synthetic_test() -> bool:
    print("Running synthetic self-test...")
    tmp = Path(tempfile.mkdtemp(prefix="brca1_deriv_synth_"))
    try:
        n = 10
        raw_rows = [{"accession": f"urn:mavedb:SYN#{i}", "hgvs_nt": "c.1A>T", "score": 0.1 * i,
                     "score_rep1": 0.0, "score_rep2": 0.0, "score_rna": 0.0,
                     "score_rna_rep1": 0.0, "score_rna_rep2": 0.0} for i in range(n)]
        raw_df = pd.DataFrame(raw_rows)

        # Case A: TRUE derivation — raw_score is an exact copy of score
        lf_true = pd.DataFrame([{"variant_id": f"urn:mavedb:SYN#{i}", "gene": "SYNTHGENE",
                                  "raw_score": 0.1 * i, "q_1": 0.05, "q_2": 0.02, "q_3": 0.5, "q_4": 0.5,
                                  "condition": "x", "is_canonical_source": True, "source_file": "x",
                                  "consequence": "missense", "position": 1, "function_class": "benign",
                                  "n_missing_transitions": 0} for i in range(n)])

        # Case B: PERTURBED — raw_score has been altered (e.g., re-derived independently,
        # or copied from a different assay entirely) — must NOT be flagged as full derivation
        lf_perturbed = lf_true.copy()
        lf_perturbed["raw_score"] = lf_perturbed["raw_score"] + 0.001  # small but real deviation

        raw_path = tmp / "raw.csv"
        lf_true_path = tmp / "lf_true.csv"
        lf_perturbed_path = tmp / "lf_perturbed.csv"
        raw_df.to_csv(raw_path, index=False)
        lf_true.to_csv(lf_true_path, index=False)
        lf_perturbed.to_csv(lf_perturbed_path, index=False)

        result_true = check_derivation(raw_path, lf_true_path, gene="SYNTHGENE")
        result_perturbed = check_derivation(raw_path, lf_perturbed_path, gene="SYNTHGENE")

        assert result_true["pass"] is True, f"Synthetic TRUE-derivation case should PASS, got: {result_true}"
        assert result_true["frac_exact_value_matches"] == 1.0

        assert result_perturbed["pass"] is False, f"Synthetic PERTURBED case should FAIL (not a true derivation), got: {result_perturbed}"
        assert result_perturbed["frac_exact_value_matches"] < 1.0

        print("Synthetic self-test PASSED: true derivation correctly confirmed, "
              "perturbed/independent data correctly rejected as non-derivation.")
        return True
    except AssertionError as e:
        print(f"SYNTHETIC TEST FAILED: {e}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Check whether processed BRCA1 raw_score was derived from the raw MaveDB file")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--raw-file", type=str, default=RAW_SCORES_FILE)
    parser.add_argument("--layer-features-file", type=str, default=LAYER_FEATURES_FILE)
    parser.add_argument("--gene", type=str, default="BRCA1")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if not run_synthetic_test():
        print("Aborting: synthetic self-test did not pass. Real data was NOT touched.")
        sys.exit(1)

    data_dir = Path(args.data_dir)
    raw_path = data_dir / args.raw_file
    lf_path = data_dir / args.layer_features_file
    out_path = Path(args.out) if args.out else data_dir / "brca1_raw_derivation_findings_v1.md"

    if not raw_path.exists() or not lf_path.exists():
        print(f"ERROR: expected files not found in {data_dir}")
        sys.exit(1)

    print(f"Checking derivation: {raw_path.name} -> {lf_path.name} ...")
    result = check_derivation(raw_path, lf_path, gene=args.gene)

    verdict = "CONFIRMED_DERIVED_FROM_RAW_FILE" if result["pass"] else "NOT_CONFIRMED_AS_DERIVED"

    lines = [
        f"VERDICT: {verdict}",
        "",
        "# BRCA1 Raw-to-Processed Derivation Check — Day 46, Block 1 addendum",
        "",
        f"_Generated {datetime.now().isoformat(timespec='seconds')} by brca1_raw_derivation_check_v1.py_",
        "",
        "## Verdict",
        f"**{verdict}**",
        "",
        "## Result",
        f"```\n{result}\n```",
        "",
        "## Interpretation",
        ("All rows in the raw MaveDB scores file matched a corresponding variant_id in "
         "variant_layer_features_v1.csv, and every matched row's `score` value equals "
         "`raw_score` to full floating-point precision (max abs diff reported above). "
         "This level of match cannot occur by coincidence or from an independently-run "
         "process on different source data — it is direct evidence that the processed "
         "BRCA1 rows were mechanically derived from this exact raw file, not fabricated, "
         "not copied from a different assay, and not the product of a stale/mismatched run."
         if result["pass"] else
         "The processed raw_score column does NOT fully match the raw file's score column. "
         "This is inconsistent with the processed data having been derived from this raw "
         "file via the standard pipeline, and should be treated as evidence toward "
         "ORPHANED_RUN or a different/altered source, not LEGITIMATE_PRIOR_GROUNDWORK."),
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Findings written to {out_path}")
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()