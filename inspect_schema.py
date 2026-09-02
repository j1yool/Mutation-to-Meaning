"""
inspect_variant_layer_features_schema.py

Deep schema check on variant_layer_features_v1.csv before Block 5's
per-transition decomposition script is written. Confirms TP53 subset
size, function_class categories, and missing-data extent per column --
all required to know before applying s_i = ln(1 + (O_max-1)*q_i) per
transition and comparing deleterious vs. benign.
"""

import os
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO_DIR = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"
TARGET_FILE = os.path.join(REPO_DIR, "variant_layer_features_v1.csv")
OUTPUT_FILE = os.path.join(REPO_DIR, "variant_layer_features_schema_deep_check.txt")


def main():
    lines = ["=== variant_layer_features_v1.csv Deep Schema Check ===\n"]

    df = pd.read_csv(TARGET_FILE)
    lines.append(f"Full shape: {df.shape}\n")

    lines.append("--- gene value counts ---")
    lines.append(df["gene"].value_counts(dropna=False).to_string())
    lines.append("")

    lines.append("--- function_class value counts (full dataset) ---")
    lines.append(df["function_class"].value_counts(dropna=False).to_string())
    lines.append("")

    # TP53 subset
    tp53_mask = df["gene"].astype(str).str.upper() == "TP53"
    tp53_df = df[tp53_mask].copy()
    lines.append(f"--- TP53 subset ---")
    lines.append(f"TP53 row count: {tp53_df.shape[0]}")
    lines.append("TP53 function_class value counts:")
    lines.append(tp53_df["function_class"].value_counts(dropna=False).to_string())
    lines.append("")

    lines.append("--- condition / is_canonical_source / source_file (context columns) ---")
    for col in ["condition", "is_canonical_source", "source_file", "consequence"]:
        if col in tp53_df.columns:
            lines.append(f"\n{col} value counts (TP53 subset):")
            lines.append(tp53_df[col].value_counts(dropna=False).to_string())
    lines.append("")

    lines.append("--- q_1, q_2, q_3, q_4 missingness (TP53 subset) ---")
    for col in ["q_1", "q_2", "q_3", "q_4"]:
        n_missing = tp53_df[col].isna().sum()
        n_total = tp53_df.shape[0]
        lines.append(f"{col}: {n_missing} / {n_total} missing ({100*n_missing/n_total:.1f}%)")
        lines.append(f"  range (non-null): [{tp53_df[col].min()}, {tp53_df[col].max()}]")
    lines.append("")

    lines.append("--- n_missing_transitions value counts (TP53 subset) ---")
    lines.append(tp53_df["n_missing_transitions"].value_counts(dropna=False).sort_index().to_string())
    lines.append("")

    lines.append("--- raw_score / position sample (TP53, first 5 rows, all columns) ---")
    lines.append(tp53_df.head(5).to_string())
    lines.append("")

    lines.append("--- variant_id format sample (TP53, first 10) ---")
    lines.append(tp53_df["variant_id"].head(10).to_string())

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Deep schema check written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()