"""
diagnose_t1_stub.py

Day 38 — Block 1: Locate why q_1 (DNA->RNA transition) returns a
constant 0.05 across all 24,822 TP53 rows.

Design principle: don't assume which file/function computes q_1.
Search for it, inspect it, and report findings to a file rather than
crashing on a wrong import path. This is a diagnosis script — it must
run cleanly and produce a report even if the target function isn't
where you expect.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import glob
import inspect
import importlib.util
import pandas as pd

REPORT_PATH = "t1_stub_diagnosis.txt"
CODE_DIR = "code"  # adjust if your script lives elsewhere in the repo
RESULTS_CSV = "tp53_transition_decomposition_results.csv"

report_lines = []

def log(line=""):
    print(line)
    report_lines.append(str(line))


# ----------------------------------------------------------------
# STEP 1 — Confirm the constant in the actual results file
# ----------------------------------------------------------------
log("=" * 70)
log("STEP 1: Confirm q_1 constant in results CSV")
log("=" * 70)

if not os.path.exists(RESULTS_CSV):
    log(f"ERROR: {RESULTS_CSV} not found in current directory ({os.getcwd()}).")
    log("Update RESULTS_CSV path at top of script and rerun.")
else:
    df = pd.read_csv(RESULTS_CSV)
    if "q_1" not in df.columns:
        log(f"ERROR: 'q_1' column not found. Columns present: {list(df.columns)}")
    else:
        log(f"Rows: {len(df)}")
        log(f"q_1 unique values: {df['q_1'].nunique()}")
        log(f"q_1 value counts (top 10):\n{df['q_1'].value_counts().head(10)}")
        log(f"q_1 describe:\n{df['q_1'].describe()}")


# ----------------------------------------------------------------
# STEP 2 — Search the codebase for candidate functions
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 2: Search for candidate q_1 / T1 computation functions")
log("=" * 70)

search_terms = ["q_1", "q1", "transition_1", "t1_", "dna_rna", "compute_q1"]
py_files = glob.glob(os.path.join(CODE_DIR, "**", "*.py"), recursive=True)
if not py_files:
    py_files = glob.glob("*.py")  # fallback: current directory

log(f"Scanned {len(py_files)} .py files under '{CODE_DIR}' (or cwd fallback).")

candidate_files = []
for fpath in py_files:
    try:
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if any(term in content.lower() for term in search_terms):
            candidate_files.append(fpath)
    except Exception as e:
        log(f"  Could not read {fpath}: {e}")

log(f"Candidate files matching search terms: {candidate_files}")


# ----------------------------------------------------------------
# STEP 3 — Extract and print source of any matching function defs
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 3: Extract function definitions from candidate files")
log("=" * 70)

for fpath in candidate_files:
    log(f"\n--- {fpath} ---")
    try:
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        # Find function defs whose name matches search terms, print with
        # line numbers so today's finding can cite an exact location.
        for i, line in enumerate(lines):
            stripped = line.strip().lower()
            if stripped.startswith("def ") and any(t in stripped for t in search_terms):
                start = i
                # walk forward to end of function (next top-level def/class
                # or EOF) — simple heuristic, fine for diagnosis purposes
                end = start + 1
                while end < len(lines) and (
                    lines[end].startswith((" ", "\t")) or lines[end].strip() == ""
                ):
                    end += 1
                snippet = "".join(lines[start:end])
                log(f"[Lines {start + 1}-{end}]")
                log(snippet)

                # Flag suspicious patterns directly
                if "0.05" in snippet:
                    log(f">>> FLAG: literal 0.05 found in this function (line range above). "
                        f"Likely a hardcoded default/fallback.")
                if "except" in snippet and "0.05" in snippet:
                    log(">>> FLAG: 0.05 appears inside an except/fallback branch — "
                        "strong candidate for the stub source.")
    except Exception as e:
        log(f"  Could not process {fpath}: {e}")


# ----------------------------------------------------------------
# STEP 4 — Check whether upstream input data for q_1 actually exists
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 4: Check TP53 feature table for q_1's upstream inputs")
log("=" * 70)

feature_candidates = glob.glob("tp53_*features*.csv") + glob.glob("*tp53*.csv")
feature_candidates = sorted(set(feature_candidates))
log(f"Candidate TP53 feature files found: {feature_candidates}")

rna_splice_keywords = ["splic", "rna", "nmd", "transcript"]

for fpath in feature_candidates:
    try:
        fdf = pd.read_csv(fpath, nrows=5)
        matching_cols = [c for c in fdf.columns if any(k in c.lower() for k in rna_splice_keywords)]
        log(f"\n{fpath}: columns matching RNA/splice keywords: {matching_cols}")
        if matching_cols:
            full_df = pd.read_csv(fpath, usecols=matching_cols)
            for col in matching_cols:
                n_null = full_df[col].isna().sum()
                log(f"  {col}: {n_null}/{len(full_df)} null")
    except Exception as e:
        log(f"  Could not inspect {fpath}: {e}")


# ----------------------------------------------------------------
# STEP 5 — Verdict
# ----------------------------------------------------------------
log("\n" + "=" * 70)
log("STEP 5: Preliminary verdict (fill in manually after reading above)")
log("=" * 70)
log("[ ] Hardcoded default/fallback literal (0.05) found — cite file + line")
log("[ ] Upstream RNA/splice feature column missing or all-null for TP53")
log("[ ] Function called on wrong dataframe (e.g. BRCA1 features passed in)")
log("[ ] Other — describe")
log("")
log("Do NOT fix in this script. Write the confirmed mechanism into")
log("t1_stub_diagnosis.txt by hand after reviewing the output above,")
log("then carry it forward as the Day 39 fix ticket.")


# ----------------------------------------------------------------
# Write report
# ----------------------------------------------------------------
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nReport written to {REPORT_PATH}")