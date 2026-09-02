"""
locate_tp53_variant_data_and_producer_scripts.py

Two jobs:
1. Broad scan (no filename keyword filter) for a per-variant-level TP53
   scored file -- something with >50 rows and column names suggesting
   per-variant D(mu)/s_i values plus a label, needed for Block 5.
2. Find whichever .py script writes tp53_dbd_restriction_signcheck.csv --
   that script's missing-data handling logic is the direct answer to
   Block 6's zero-fill audit question, and reading it may also reveal
   where the per-variant data lives before it gets aggregated down to
   the 4-row summary.
"""

import os
import glob
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO_DIR = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"
OUTPUT_FILE = os.path.join(REPO_DIR, "tp53_variant_data_and_producer_locate_v1.txt")

MIN_ROWS_FOR_PER_VARIANT = 50
COLUMN_KEYWORDS = [
    "s_1", "s1", "s_2", "s2", "s_3", "s3", "s_4", "s4",
    "d_mu", "dmu", "d(mu)", "pathogenic", "deleterious", "benign",
    "label", "class", "variant", "hgvs", "protein_change",
]


def scan_all_tabular_files(repo_dir):
    lines = ["--- Broad scan: all CSV/TSV files, no filename filter ---\n"]
    all_files = glob.glob(os.path.join(repo_dir, "**", "*.csv"), recursive=True) + \
                glob.glob(os.path.join(repo_dir, "**", "*.tsv"), recursive=True)

    lines.append(f"Total tabular files found: {len(all_files)}\n")

    candidates = []
    for f in all_files:
        sep = "\t" if f.endswith(".tsv") else ","
        try:
            df = pd.read_csv(f, sep=sep)
        except Exception as e:
            lines.append(f"{f}\n  __READ_ERROR__: {e}\n")
            continue

        col_hits = [c for c in df.columns if any(kw in c.lower() for kw in COLUMN_KEYWORDS)]
        is_candidate = df.shape[0] >= MIN_ROWS_FOR_PER_VARIANT and len(col_hits) >= 2

        lines.append(f"{f}")
        lines.append(f"  Shape: {df.shape}")
        lines.append(f"  Columns: {list(df.columns)}")
        lines.append(f"  Column keyword hits: {col_hits}")
        lines.append(f"  CANDIDATE (>= {MIN_ROWS_FOR_PER_VARIANT} rows, >=2 keyword col hits): {is_candidate}")
        lines.append("")

        if is_candidate:
            candidates.append(f)

    return lines, candidates


def find_producer_script(repo_dir, target_filename):
    lines = [f"--- Scripts referencing '{target_filename}' ---\n"]
    py_files = glob.glob(os.path.join(repo_dir, "**", "*.py"), recursive=True)
    found_any = False
    for filepath in py_files:
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                file_lines = f.readlines()
        except Exception as e:
            continue
        hits = [f"L{i+1}: {l.strip()}" for i, l in enumerate(file_lines) if target_filename in l]
        if hits:
            found_any = True
            lines.append(f"File: {filepath}")
            for h in hits:
                lines.append(f"  {h}")
            lines.append("")
    if not found_any:
        lines.append(f"NO SCRIPT FOUND referencing '{target_filename}' by exact filename string.")
        lines.append("It may construct the filename dynamically (f-string/variable) -- if so,")
        lines.append("manual inspection of scripts with 'signcheck', 'dbd_restriction', or")
        lines.append("'sign_convention' in their own filename may be required.")
    return lines


def main():
    report = ["=== TP53 Variant Data + Producer Script Locator ===\n"]

    scan_lines, candidates = scan_all_tabular_files(REPO_DIR)
    report.extend(scan_lines)

    report.append("\n=== Candidate summary ===")
    if candidates:
        report.append(f"{len(candidates)} candidate per-variant file(s) found:")
        for c in candidates:
            report.append(f"  {c}")
    else:
        report.append(
            "NO per-variant-level candidate found among on-disk CSV/TSV files. "
            "This suggests the per-variant scored dataframe may only exist "
            "IN MEMORY inside whichever script produces the aggregated "
            "tp53_dbd_restriction_signcheck.csv output, and is never saved "
            "to disk on its own. If so, Block 5's decomposition needs to be "
            "added as new output logic inside that script, not built against "
            "a separate saved file."
        )
    report.append("")

    producer_lines = find_producer_script(REPO_DIR, "tp53_dbd_restriction_signcheck.csv")
    report.extend(producer_lines)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"Report written to: {OUTPUT_FILE}")
    print(f"Per-variant candidates found: {len(candidates)}")


if __name__ == "__main__":
    main()