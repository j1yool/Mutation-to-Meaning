"""
find_day34_sign_convention_script.py

Locates the original Day 34 TP53 sign-convention check script, so its
missing-value handling (zero-fill vs. flag/drop) can be audited directly
-- not inferred from a docstring, per the lesson from Day 36's structural
feature script failure.
"""

import os
import glob

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO_DIR = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"
OUTPUT_FILE = os.path.join(REPO_DIR, "day34_sign_convention_script_candidates.txt")

# Signal 1: filename hints
NAME_KEYWORDS = ["sign_convention", "tp53", "day34", "day_34", "day 34"]

# Signal 2: content hints -- things that would appear in the actual
# aggregation/test logic, not just an import
CONTENT_KEYWORDS = [
    "sign_convention", "mann-whitney", "mannwhitneyu", "ttest_ind",
    "d_mu", "d(mu)", "pathogenic", "deleterious", "np.log", "ln(1",
    "O_max", "o_max",
]


def search_files(repo_dir, name_keywords, content_keywords):
    matches = []
    py_files = glob.glob(os.path.join(repo_dir, "**", "*.py"), recursive=True)
    for filepath in py_files:
        basename_lower = os.path.basename(filepath).lower()
        name_hit = any(kw in basename_lower for kw in name_keywords)

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception as e:
            matches.append((filepath, False, [], f"__READ_ERROR__: {e}"))
            continue

        content_lower = content.lower()
        content_hits = [kw for kw in content_keywords if kw.lower() in content_lower]

        if name_hit or content_hits:
            matches.append((filepath, name_hit, content_hits, None))

    return matches


def extract_missing_value_handling_lines(filepath):
    """Pull lines near NaN handling, fillna, or the s_i formula for manual review."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return []

    flagged = []
    trigger_terms = ["nan", "fillna", "isna", "isnull", "dropna", "np.log", "ln(1", "o_max", "q_i", "s_i"]
    for i, line in enumerate(lines):
        if any(term in line.lower() for term in trigger_terms):
            context_start = max(0, i - 1)
            context_end = min(len(lines), i + 2)
            snippet = "".join(lines[context_start:context_end])
            flagged.append(f"  [L{i+1}]\n{snippet}")
    return flagged


def main():
    report = ["=== Day 34 Sign-Convention Script Locator ===\n"]

    matches = search_files(REPO_DIR, NAME_KEYWORDS, CONTENT_KEYWORDS)

    if not matches:
        report.append(f"NO MATCHES FOUND under {REPO_DIR}. Widen keyword list or confirm repo path.")
    else:
        report.append(f"Found {len(matches)} candidate file(s):\n")
        for filepath, name_hit, content_hits, error in matches:
            report.append(f"File: {filepath}")
            report.append(f"  Filename keyword hit: {name_hit}")
            report.append(f"  Content keyword hits: {content_hits}")
            if error:
                report.append(f"  {error}")
            else:
                report.append("  --- Missing-value / formula-adjacent lines (manual review required) ---")
                snippets = extract_missing_value_handling_lines(filepath)
                if not snippets:
                    report.append("    (no NaN-handling or s_i-formula lines detected -- may not be the right file)")
                else:
                    for s in snippets:
                        report.append(s)
            report.append("")

    report.append(
        "=== NEXT STEP (manual, do not automate the verdict) ===\n"
        "For the most likely candidate above, open the file directly and read the\n"
        "exact line(s) computing s_i = ln(1 + (O_max-1)*q_i). Confirm whether q_i is\n"
        "read directly from a column that could contain NaN (-> propagates to s_i as\n"
        "NaN, correct per reweighting_protocol_v1.md's flag/renormalize rule), or\n"
        "whether it passes through a .fillna(0) / np.nan_to_num() / default-argument\n"
        "step BEFORE the ln() call (-> silent zero-fill, a violation).\n"
        "Write the verdict to zero_fill_audit_v1.md once confirmed by eye -- this\n"
        "script surfaces candidates and context lines, it does not replace reading\n"
        "the actual logic."
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"Candidates + context written to: {OUTPUT_FILE}")
    print("Review the flagged lines manually before writing zero_fill_audit_v1.md.")


if __name__ == "__main__":
    main()