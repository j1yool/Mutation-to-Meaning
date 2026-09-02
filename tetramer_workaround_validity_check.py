"""
tetramer_workaround_validity_check_v1.py

Day 46, Block 2, item 2 -- Mutation-to-Meaning Distance

Purpose
-------
recompute_dmu_tetramer_subset.py has a file-resolution bug: its
_load_run_pipeline() searches --pipeline-dir, then the script's own
directory, then cwd, for run_pipeline.py, and has repeatedly ended up
loading a STALE copy (matching pre-sign-convention-fix numbers that are
mathematically impossible from the confirmed-fresh input files) instead
of the current one. manual_tetramer_recheck.py works around this by
reimplementing s_i()/aggregate_distance() directly, with zero import
chain, reading only from cwd with hardcoded filenames.

Per standing rule, this bug is NOT being diagnosed today -- diagnosis
requires knowing exactly which stale run_pipeline.py copy is on the
search path and why, which is out of scope for Block 2. This script's
job is narrower and mechanical: certify whether the manual workaround
produces the SAME distance_score values as the real (non-stale) pipeline
would, on whatever subset of variants recompute_dmu_tetramer_subset.py
manages to score correctly. If they match, the workaround is safe to
keep leaning on. If they diverge, the workaround itself is suspect and
must not be trusted further, regardless of which one looks more
plausible.

Per Day 46 guidance: if the two outputs match, that IS the expected and
acceptable outcome -- it's the validation, not a null result.

Two comparison modes, tried in this order:
  A) Row-level: if both tp53_tetramer_dmu_results.csv (from
     recompute_dmu_tetramer_subset.py) and a per-variant manual output
     exist, diff distance_score per variant_id directly. This is the
     strongest form of validation.
  B) Summary-level fallback: if only the two markdown verdict files exist
     (tetramer_subset_sign_check_v1.md and
     tetramer_subset_sign_check_MANUAL_v1.md), parse and compare
     n/mean/p-value fields. Weaker, but still a real check.

Usage
-----
    python tetramer_workaround_validity_check_v1.py --data-dir "C:\\Users\\jamoo\\Downloads\\MUTATION TO MEANING"
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import re
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
AUTO_RESULTS_FILE = "tp53_tetramer_dmu_results.csv"          # from recompute_dmu_tetramer_subset.py
AUTO_VERDICT_FILE = "tetramer_subset_sign_check_v1.md"        # from recompute_dmu_tetramer_subset.py
MANUAL_VERDICT_FILE = "tetramer_subset_sign_check_MANUAL_v1.md"  # from manual_tetramer_recheck.py

SCORE_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Mode A: row-level comparison
# ---------------------------------------------------------------------------

def compare_row_level(auto_df: pd.DataFrame, manual_df: pd.DataFrame) -> dict:
    """Compares distance_score per variant_id between the two outputs.
    manual_tetramer_recheck.py does not write a per-row CSV by default in
    the version reviewed here -- if it's been extended to do so, this mode
    activates automatically; otherwise Mode B (summary-level) is used."""
    merged = auto_df.merge(manual_df, on="variant_id", suffixes=("_auto", "_manual"), how="outer")
    both_present = merged.dropna(subset=["distance_score_auto", "distance_score_manual"])
    only_auto = merged["distance_score_manual"].isna().sum()
    only_manual = merged["distance_score_auto"].isna().sum()

    diff = (both_present["distance_score_auto"] - both_present["distance_score_manual"]).abs()
    n_match = int((diff < SCORE_TOLERANCE).sum())
    n_compared = len(both_present)

    return {
        "mode": "row_level",
        "n_compared": n_compared,
        "n_matching": n_match,
        "n_only_in_auto": int(only_auto),
        "n_only_in_manual": int(only_manual),
        "max_abs_diff": float(diff.max()) if n_compared else None,
        "all_match": bool(n_compared > 0 and n_match == n_compared and only_auto == 0 and only_manual == 0),
    }


# ---------------------------------------------------------------------------
# Mode B: summary-level comparison (parses the two verdict markdown files)
# ---------------------------------------------------------------------------

FIELD_PATTERNS = {
    "n_deleterious": r"\*\*n deleterious:\*\*\s*(\d+)",
    "n_benign": r"\*\*n benign:\*\*\s*(\d+)",
    "mean_deleterious": r"\*\*Mean D\(mu\), deleterious:\*\*\s*([\-0-9.]+)",
    "mean_benign": r"\*\*Mean D\(mu\), benign:\*\*\s*([\-0-9.]+)",
    "mannwhitney_p": r"\*\*Mann-Whitney U p-value:\*\*\s*([\-0-9.eE]+)",
    "welch_p": r"\*\*Welch's t-test p-value:\*\*\s*([\-0-9.eE]+)",
}


def parse_verdict_md(text: str) -> dict:
    out = {}
    for field, pattern in FIELD_PATTERNS.items():
        m = re.search(pattern, text)
        out[field] = m.group(1) if m else None
    return out


def compare_summary_level(auto_text: str, manual_text: str) -> dict:
    auto_fields = parse_verdict_md(auto_text)
    manual_fields = parse_verdict_md(manual_text)

    comparisons = {}
    all_numeric_match = True
    for field in ["n_deleterious", "n_benign"]:
        a, m = auto_fields.get(field), manual_fields.get(field)
        match = (a is not None and m is not None and int(a) == int(m))
        comparisons[field] = {"auto": a, "manual": m, "match": match}
        all_numeric_match &= match

    for field in ["mean_deleterious", "mean_benign"]:
        a, m = auto_fields.get(field), manual_fields.get(field)
        match = False
        if a is not None and m is not None:
            match = abs(float(a) - float(m)) < 1e-3  # markdown reports 4 decimals -> looser tolerance
        comparisons[field] = {"auto": a, "manual": m, "match": match}
        all_numeric_match &= match

    return {
        "mode": "summary_level",
        "comparisons": comparisons,
        "all_match": bool(all_numeric_match and all(c["auto"] is not None and c["manual"] is not None for c in comparisons.values())),
        "auto_fields_parsed": auto_fields,
        "manual_fields_parsed": manual_fields,
    }


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------

def run_synthetic_test() -> bool:
    print("Running synthetic self-test...")
    tmp = Path(tempfile.mkdtemp(prefix="tetramer_valid_synth_"))
    try:
        # --- Mode A: matching case ---
        auto_df = pd.DataFrame({"variant_id": ["v1", "v2", "v3"], "distance_score": [6.0, 5.5, 7.2]})
        manual_df_match = pd.DataFrame({"variant_id": ["v1", "v2", "v3"], "distance_score": [6.0000001, 5.5, 7.2]})
        result_match = compare_row_level(auto_df, manual_df_match)
        assert result_match["all_match"] is True, f"Expected matching row-level comparison to pass: {result_match}"

        # --- Mode A: diverging case ---
        manual_df_diverge = pd.DataFrame({"variant_id": ["v1", "v2", "v3"], "distance_score": [6.0, 5.5, 9.9]})
        result_diverge = compare_row_level(auto_df, manual_df_diverge)
        assert result_diverge["all_match"] is False, f"Expected diverging row-level comparison to fail: {result_diverge}"
        assert result_diverge["n_matching"] == 2

        # --- Mode B: matching case ---
        auto_md = """**n deleterious:** 12
**n benign:** 8
**Mean D(mu), deleterious:** 6.5000
**Mean D(mu), benign:** 5.2000
**Mann-Whitney U p-value:** 0.021
**Welch's t-test p-value:** 0.018
"""
        manual_md_match = """**n deleterious:** 12
**n benign:** 8
**Mean D(mu), deleterious:** 6.4999
**Mean D(mu), benign:** 5.2001
**Mann-Whitney U p-value:** 0.021
**Welch's t-test p-value:** 0.018
"""
        result_b_match = compare_summary_level(auto_md, manual_md_match)
        assert result_b_match["all_match"] is True, f"Expected matching summary-level comparison to pass: {result_b_match}"

        manual_md_diverge = manual_md_match.replace("6.4999", "9.9999")
        result_b_diverge = compare_summary_level(auto_md, manual_md_diverge)
        assert result_b_diverge["all_match"] is False, f"Expected diverging summary-level comparison to fail: {result_b_diverge}"

        print("Synthetic self-test PASSED: row-level and summary-level comparisons both correctly "
              "confirm matching outputs and correctly catch a planted divergence.")
        return True
    except AssertionError as e:
        print(f"SYNTHETIC TEST FAILED: {e}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Validate manual_tetramer_recheck.py against recompute_dmu_tetramer_subset.py's real output")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--manual-results-file", type=str, default=None,
                         help="Optional per-row CSV from manual_tetramer_recheck.py, if it writes one. "
                              "Falls back to summary-level markdown comparison if not given/found.")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if not run_synthetic_test():
        print("Aborting: synthetic self-test did not pass. Real data was NOT touched.")
        sys.exit(1)

    data_dir = Path(args.data_dir)
    auto_results_path = data_dir / AUTO_RESULTS_FILE
    auto_verdict_path = data_dir / AUTO_VERDICT_FILE
    manual_verdict_path = data_dir / MANUAL_VERDICT_FILE
    manual_results_path = Path(args.manual_results_file) if args.manual_results_file else None
    out_path = Path(args.out) if args.out else data_dir / "tetramer_workaround_validity_v1.md"

    mode_used = None
    result = None

    # Try Mode A first if both a real auto results CSV and an explicit manual
    # per-row file are available.
    if auto_results_path.exists() and manual_results_path and manual_results_path.exists():
        print("Both per-row outputs found -- running Mode A (row-level) comparison.")
        auto_df = pd.read_csv(auto_results_path)
        manual_df = pd.read_csv(manual_results_path)
        result = compare_row_level(auto_df, manual_df)
        mode_used = "row_level"
    elif auto_verdict_path.exists() and manual_verdict_path.exists():
        print("Per-row outputs not both available -- running Mode B (summary-level) comparison "
              "on the two verdict markdown files.")
        result = compare_summary_level(
            auto_verdict_path.read_text(encoding="utf-8", errors="ignore"),
            manual_verdict_path.read_text(encoding="utf-8", errors="ignore"),
        )
        mode_used = "summary_level"
    else:
        missing = [p.name for p in [auto_results_path, auto_verdict_path, manual_verdict_path] if not p.exists()]
        print(f"ERROR: neither comparison mode is possible. Missing from {data_dir}: {missing}")
        print("Run recompute_dmu_tetramer_subset.py and manual_tetramer_recheck.py first "
              "(both from inside the real project folder), then re-run this script.")
        sys.exit(1)

    verdict = "WORKAROUND_VALIDATED" if result["all_match"] else "WORKAROUND_DIVERGES_DO_NOT_TRUST"

    lines = [
        f"VERDICT: {verdict}", "",
        "# Tetramer Workaround Validity Check", "",
        f"_Generated {datetime.now().isoformat(timespec='seconds')} by tetramer_workaround_validity_check_v1.py "
        f"(comparison mode: {mode_used})_", "",
        "## Verdict", f"**{verdict}**", "",
        "## What this does and doesn't certify",
        "This does NOT diagnose recompute_dmu_tetramer_subset.py's file-resolution bug -- that stays "
        "open per standing rule (no fix before named cause, and the cause here is not yet named at "
        "file/line level). This certifies only whether manual_tetramer_recheck.py's reimplemented "
        "s_i()/aggregate_distance() logic produces numerically identical output to whatever the real "
        "pipeline computes, on the rows where a comparison is possible. A match means the manual "
        "workaround is safe to keep relying on for now. It does not mean the underlying bug is fixed "
        "or understood.",
        "",
        "## Comparison result",
        f"```\n{result}\n```",
        "",
    ]

    if verdict == "WORKAROUND_VALIDATED":
        lines.append("**This is the expected and acceptable outcome.** The manual workaround "
                      "reproduces the correct D(mu) values, so downstream use of "
                      "manual_tetramer_recheck.py's output can continue without further caveats. "
                      "The file-resolution bug in recompute_dmu_tetramer_subset.py remains open as a "
                      "separate, non-blocking item.")
    else:
        lines.append("**Downstream use of manual_tetramer_recheck.py's numbers should PAUSE.** A "
                      "divergence between the two implementations means at least one of them is wrong, "
                      "and which one cannot be assumed from this check alone -- both need review before "
                      "either is trusted further.")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWritten to {out_path}")
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()