"""
find_tp53_scored_variant_file.py

Locates the variant-level TP53 file with s1-s4 / D(mu) scores and a
pathogenic-benign label, used in the Day 36 sign-convention check.
Prints schema of any candidate found -- confirm before Block 5 proceeds.
"""

import os
import glob
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO_DIR = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"
OUTPUT_FILE = os.path.join(REPO_DIR, "tp53_scored_variant_file_candidates.txt")

# Keywords likely to appear in the filename of the scored variant file
NAME_KEYWORDS = ["tp53", "sign_convention", "scored", "d_mu", "dmu", "s1", "s_1", "transition"]

# Column-name keywords that would confirm this is the right file
COLUMN_KEYWORDS = ["s_1", "s1", "s_2", "s2", "s_3", "s3", "s_4", "s4",
                    "d_mu", "dmu", "pathogenic", "benign", "label",
                    "canonical_position", "functional"]


def main():
    lines = ["=== TP53 Scored Variant File Locator ===\n"]

    all_files = []
    for ext in ("*.csv", "*.tsv"):
        all_files.extend(glob.glob(os.path.join(REPO_DIR, "**", ext), recursive=True))

    name_matches = [f for f in all_files if any(kw in os.path.basename(f).lower() for kw in NAME_KEYWORDS)]

    lines.append(f"Searched {len(all_files)} CSV/TSV files under {REPO_DIR}")
    lines.append(f"Filename keyword matches ({len(name_matches)}):")
    for f in name_matches:
        lines.append(f"  {f}")
    lines.append("")

    lines.append("--- Schema of each filename match ---")
    for f in name_matches:
        sep = "\t" if f.endswith(".tsv") else ","
        lines.append(f"\nFile: {f}")
        try:
            df = pd.read_csv(f, sep=sep, nrows=5)
            full_df = pd.read_csv(f, sep=sep)
            lines.append(f"  Shape: {full_df.shape}")
            lines.append(f"  Columns: {list(full_df.columns)}")
            col_hits = [c for c in full_df.columns if any(kw in c.lower() for kw in COLUMN_KEYWORDS)]
            lines.append(f"  Column keyword matches: {col_hits}")
            lines.append(f"  First 3 rows:\n{df.head(3).to_string()}")
        except Exception as e:
            lines.append(f"  __READ_ERROR__: {e}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Candidates + schema written to: {OUTPUT_FILE}")
    print("Paste the contents back before Block 5's decomposition script is written.")


if __name__ == "__main__":
    main()