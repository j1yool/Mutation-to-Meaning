"""
zero_fill_trace_final.py

Day 38 — Block 3: Close the zero-fill audit carried forward from Day 37.

Per zero_fill_audit_v1.md, the core transform (aggregate_metric_calculator.py /
run_pipeline.py) is already confirmed policy-compliant, and
tp53_dbd_restricted_signcheck.py's zero-fill branch (Comparison B) is a
disclosed diagnostic contrast, not a silent violation. What's still open:

  1. Which comparison's output — A (policy-correct, dropna) or B
     (zero-fill, explicitly disclaimed) — was actually carried forward
     into the reported Day 34 sign-convention FAIL?
  2. If B's number propagated downstream without its disclaimer attached,
     that's a transcription bug to trace and fix, not a script bug —
     the sign-check script itself does not need to be rerun.

This script does NOT rerun the sign-check. It re-executes both
Comparison A and Comparison B in isolation to get their exact numeric
outputs, then greps every downstream file that could have received a
copied number (RESEARCH_LOG.md, MASTER_STATUS.md, results_draft_v1.md,
any interpretation .md files) for a match to either value. This turns
"which one was reported" from a memory question into a string-match
question.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import glob
import numpy as np
import pandas as pd
from scipy import stats

SIGNCHECK_SCRIPT = "code/tp53_dbd_restricted_signcheck.py"  # adjust if located elsewhere
REPORT_PATH = "zero_fill_trace_final_report.txt"

report_lines = []

def log(line=""):
    print(line)
    report_lines.append(str(line))


# ----------------------------------------------------------------
# STEP 1 — Confirm the signcheck script exists and locate its two
# comparison blocks (do not modify it, just read it)
# ----------------------------------------------------------------
log("=" * 70)
log("STEP 1: Locate tp53_dbd_restricted_signcheck.py and confirm structure")
log("=" * 70)

candidates = glob.glob("**/tp53_dbd_restricted_signcheck.py", recursive=True)
if not candidates:
    log(f"ERROR: tp53_dbd_restricted_signcheck.py not found by recursive search.")
    log("Update SIGNCHECK_SCRIPT path manually and rerun.")
    script_path = None
else:
    script_path = candidates[0]
    log(f"Found: {script_path}")
    if len(candidates) > 1:
        log(f"WARNING: multiple matches found: {candidates}. Using first.")

if script_path:
    with open(script_path, "r", encoding="utf-8", errors="ignore") as f:
        src = f.read()
    has_a_label = "POLICY-CORRECT" in src
    has_b_label = "ZERO-FILL CONTRAST" in src
    log(f"Comparison A label ('POLICY-CORRECT') found in source: {has_a_label}")
    log(f"Comparison B label ('ZERO-FILL CONTRAST') found in source: {has_b_label}")
    if not (has_a_label and has_b_label):
        log("WARNING: expected labels from zero_fill_audit_v1.md not found verbatim. "
            "The script may have changed since Day 37's audit — re-read it manually "
            "before trusting the rest of this trace.")


# ----------------------------------------------------------------
# STEP 2 — Re-derive Comparison A and Comparison B outputs directly,
# independent of re-running the original script (belt and suspenders:
# confirms the audit's characterization is still accurate today)
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 2: Independently reconstruct Comparison A and B outputs")
log("=" * 70)

# NOTE: adjust this path/column set to match the actual TP53 D(mu) table
# feeding the sign-check. This mirrors the dropna/fillna(0.0) contrast
# described in zero_fill_audit_v1.md Finding 2.
DMU_TABLE = "tp53_dmu_scored.csv"  # adjust to actual filename

comparison_results = {}

if os.path.exists(DMU_TABLE):
    dmu = pd.read_csv(DMU_TABLE)
    if "function_class" not in dmu.columns or "d_mu" not in dmu.columns:
        log(f"WARNING: expected columns 'function_class'/'d_mu' not found. "
            f"Columns present: {list(dmu.columns)}. Adjust column names below.")
    else:
        delet = dmu.loc[dmu["function_class"] == "deleterious", "d_mu"]
        benign = dmu.loc[dmu["function_class"] == "benign", "d_mu"]

        # Comparison A: policy-correct (dropna)
        delet_a = delet.dropna()
        benign_a = benign.dropna()
        u_a, p_a = stats.mannwhitneyu(delet_a, benign_a, alternative="two-sided")
        comparison_results["A"] = {
            "delet_mean": delet_a.mean(),
            "benign_mean": benign_a.mean(),
            "u_stat": u_a,
            "p_value": p_a,
        }

        # Comparison B: zero-fill (explicitly disclaimed, diagnostic only)
        delet_b = delet.fillna(0.0)
        benign_b = benign.fillna(0.0)
        u_b, p_b = stats.mannwhitneyu(delet_b, benign_b, alternative="two-sided")
        comparison_results["B"] = {
            "delet_mean": delet_b.mean(),
            "benign_mean": benign_b.mean(),
            "u_stat": u_b,
            "p_value": p_b,
        }

        for label, res in comparison_results.items():
            log(f"\nComparison {label}:")
            for k, v in res.items():
                log(f"  {k}: {v}")
else:
    log(f"WARNING: {DMU_TABLE} not found. Cannot independently reconstruct A/B "
        "values today. Falling back to Step 3's text-search approach only — "
        "the propagation trace will be weaker without exact numbers to match.")


# ----------------------------------------------------------------
# STEP 3 — Search downstream files for a match to either comparison's
# numbers, to determine which one was actually reported/propagated
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 3: Search downstream docs for A-value vs B-value propagation")
log("=" * 70)

downstream_files = (
    glob.glob("**/RESEARCH_LOG.md", recursive=True)
    + glob.glob("**/MASTER_STATUS.md", recursive=True)
    + glob.glob("**/results_draft_v1.md", recursive=True)
    + glob.glob("**/*interpretation*.md", recursive=True)
    + glob.glob("**/*sign_convention*.md", recursive=True)
)
downstream_files = sorted(set(downstream_files))
log(f"Downstream files to search: {downstream_files}")

def find_numeric_mentions(text, target_value, tolerance=1e-3):
    """Find any number in text within `tolerance` of target_value."""
    hits = []
    for match in re.finditer(r"-?\d+\.\d+", text):
        try:
            val = float(match.group())
            if abs(val - target_value) < tolerance:
                hits.append((match.start(), match.group()))
        except ValueError:
            continue
    return hits

if comparison_results:
    for fpath in downstream_files:
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception as e:
            log(f"  Could not read {fpath}: {e}")
            continue

        log(f"\n--- {fpath} ---")
        for label, res in comparison_results.items():
            for metric_name in ["delet_mean", "benign_mean", "p_value"]:
                target = res[metric_name]
                hits = find_numeric_mentions(text, target)
                if hits:
                    log(f"  MATCH to Comparison {label}.{metric_name} "
                        f"({target:.4f}): {len(hits)} occurrence(s) at char offsets "
                        f"{[h[0] for h in hits]}")
else:
    log("Skipped — no reconstructed comparison values from Step 2 to search for.")


# ----------------------------------------------------------------
# STEP 4 — Verdict scaffold
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 4: Verdict scaffold — complete by hand, append to zero_fill_audit_v1.md")
log("=" * 70)
log("[ ] Downstream files match Comparison A values only -> FAIL stands as "
    "computed correctly; zero-fill fully closed as root cause, no action needed.")
log("[ ] Downstream files match Comparison B values anywhere -> transcription "
    "bug confirmed; locate exact file/line, correct to Comparison A's number, "
    "do NOT rerun the sign-check script itself.")
log("[ ] No clear match either way -> reported number's provenance still "
    "unconfirmed; state this honestly rather than guessing, carries forward.")
log("")
log("Per Day 37 framing, this closes the zero-fill carry-forward item either "
    "way — the outcome is a definite verdict (compliant / transcription bug "
    "located and fixed / genuinely unresolved), not a rerun of the check.")


# ----------------------------------------------------------------
# Write report
# ----------------------------------------------------------------
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nReport written to {REPORT_PATH}")