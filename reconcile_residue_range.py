"""
reconcile_residue_range.py

Day 36, Block 1 -- Mutation-to-Meaning Distance project.

Purpose
-------
Day 35's tp53_sign_convention_diagnosis_v1.md reported an "empirical" DBD
range of 94-289, computed by tp53_coverage_breakdown.py directly from
variant position min/max where q_3 and q_4 are non-null. Prior project
memory (structural feature build) recorded the DBD range as 194-289,
PDB 1TUP chain A, zero gaps, UniProt-confirmed.

These two numbers disagree by exactly 100 residues at the lower bound.
This script does not guess which is right. It searches every relevant
source file for literal occurrences of the candidate boundary values,
captures surrounding context, and reports what each number is actually
doing in the code -- hardcoded constant, computed min/max, or something
else entirely.

Inputs (read-only, no modification):
    compute_structural_features_tp53.py
    compute_structural_features.py
    tp53_coverage_breakdown.py
    tp53_structural_features.csv  (ground truth: actual data, not code)

Output:
    residue_range_sources.txt

No debugging cycle: this is a search-and-report script only. It draws no
conclusion in-code; the conclusion is written by hand in
residue_range_reconciliation_v1.md, Block 1, against this file's output
plus the direct CSV inspection below.
"""

import os
import re
import pandas as pd

FILES_TO_SEARCH = [
    "compute_structural_features_tp53.py",
    "compute_structural_features.py",
    "tp53_coverage_breakdown.py",
]

CANDIDATE_NUMBERS = ["94", "194", "289", "312"]

OUTPUT_PATH = "residue_range_sources.txt"
CSV_PATH = "tp53_structural_features.csv"


def search_file_for_numbers(filepath, numbers):
    """Return list of (line_no, line_text, context, matched_numbers) for
    every line containing any candidate number as a standalone token
    (not as a substring of a larger number, e.g. '289' should not match
    inside '1289')."""
    hits = []
    with open(filepath, "r") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        matched = []
        for num in numbers:
            # word-boundary match so "94" doesn't match inside "1940" etc.
            if re.search(rf"(?<!\d){num}(?!\d)", line):
                matched.append(num)
        if matched:
            start = max(0, i - 1)
            end = min(len(lines), i + 2)
            context = "".join(lines[start:end])
            hits.append((i + 1, line.rstrip("\n"), context, matched))
    return hits


def inspect_csv(csv_path):
    """Ground truth from the actual data file: what canonical_position
    range does the structural feature CSV actually cover, and how many
    unique residues, independent of anything any script claims."""
    df = pd.read_csv(csv_path)
    lo = df["canonical_position"].min()
    hi = df["canonical_position"].max()
    n_unique = df["canonical_position"].nunique()
    n_rows = len(df)
    gap_count = (hi - lo + 1) - n_unique
    return {
        "lo": lo,
        "hi": hi,
        "n_unique": n_unique,
        "n_rows": n_rows,
        "expected_if_no_gaps": hi - lo + 1,
        "gap_count": gap_count,
    }


def main():
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("RESIDUE RANGE SOURCE RECONCILIATION -- Day 36 Block 1")
    report_lines.append("=" * 70)
    report_lines.append("")

    # --- Part 1: literal search across source files ---
    for filepath in FILES_TO_SEARCH:
        report_lines.append(f"--- {filepath} ---")
        if not os.path.exists(filepath):
            report_lines.append(f"  FILE NOT FOUND at {filepath}")
            report_lines.append("")
            continue
        hits = search_file_for_numbers(filepath, CANDIDATE_NUMBERS)
        if not hits:
            report_lines.append("  No literal occurrences of 94/194/289/312 found.")
        for line_no, line_text, context, matched in hits:
            report_lines.append(f"  Line {line_no} (matched: {', '.join(matched)}):")
            report_lines.append(f"    {line_text.strip()}")
            report_lines.append(f"  --- context ---")
            for ctx_line in context.rstrip("\n").split("\n"):
                report_lines.append(f"    | {ctx_line}")
            report_lines.append("")
        report_lines.append("")

    # --- Part 2: ground truth from the actual CSV data ---
    report_lines.append("--- Ground truth: tp53_structural_features.csv (actual data) ---")
    if os.path.exists(CSV_PATH):
        stats = inspect_csv(CSV_PATH)
        report_lines.append(f"  canonical_position min: {stats['lo']}")
        report_lines.append(f"  canonical_position max: {stats['hi']}")
        report_lines.append(f"  unique positions: {stats['n_unique']}")
        report_lines.append(f"  total rows: {stats['n_rows']}")
        report_lines.append(f"  expected count if zero gaps ({stats['lo']}-{stats['hi']}): {stats['expected_if_no_gaps']}")
        report_lines.append(f"  gap count (expected - actual unique): {stats['gap_count']}")
        report_lines.append("")
        report_lines.append(
            "  NOTE: this is what the structural feature build ACTUALLY produced, "
            "independent of what any docstring or comment claims. This is the "
            "range downstream code should treat as authoritative for q_3/q_4 "
            "coverage, since it's the range that data physically exists for."
        )
    else:
        report_lines.append(f"  FILE NOT FOUND at {CSV_PATH}")
    report_lines.append("")

    report_lines.append("=" * 70)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 70)

    output_text = "\n".join(report_lines)
    with open(OUTPUT_PATH, "w") as f:
        f.write(output_text)

    print(output_text)
    print(f"\n\nWrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()