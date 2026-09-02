import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import numpy as np
import pandas as pd
from pathlib import Path

# Mirrors parse_hgvs_pro() and assign_function_class() exactly as they
# exist in layer_feature_extraction.py v6 -- no new logic invented here.

DATA_DIR = Path(r"C:\Users\jamoo\Downloads\MUTATION TO MEANING")  # matches layer_feature_extraction.py

DELETERIOUS_Z = -1.0  # PLACEHOLDER, unchanged, per pipeline
BENIGN_Z = 0.0         # PLACEHOLDER, unchanged, per pipeline


def parse_hgvs_pro(hgvs):
    if pd.isna(hgvs):
        return None, None
    m = re.match(r"p\.[A-Za-z]{3}(\d+)(=|Ter|[A-Za-z]{3})", str(hgvs))
    if not m:
        return None, None
    pos = int(m.group(1))
    suffix = m.group(2)
    if suffix == "=":
        return "synonymous", pos
    if suffix == "Ter":
        return "nonsense", pos
    return "missense", pos


def assign_function_class(raw_score):
    if pd.isna(raw_score):
        return None
    if raw_score <= DELETERIOUS_Z:
        return "deleterious"
    if raw_score >= BENIGN_Z:
        return "benign"
    return "intermediate"


def load_and_classify(path, label):
    df = pd.read_csv(path)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")  # "NA" strings -> NaN
    parsed = df["hgvs_pro"].apply(parse_hgvs_pro)
    df["consequence"] = parsed.apply(lambda t: t[0])
    df["position"] = parsed.apply(lambda t: t[1])
    df["function_class"] = df["score"].apply(assign_function_class)

    print(f"\n{'='*70}\n{label}\n{'='*70}")
    print(f"Total rows: {len(df)}")
    print(f"Rows with NA/missing score: {df['score'].isna().sum()}")
    print(f"Score summary (non-NaN): n={df['score'].notna().sum()}, "
          f"mean={df['score'].mean():.4f}, std={df['score'].std():.4f}, "
          f"min={df['score'].min():.4f}, max={df['score'].max():.4f}")
    print("\nfunction_class counts (ALL variant types, using placeholder "
          f"DELETERIOUS_Z={DELETERIOUS_Z}, BENIGN_Z={BENIGN_Z}):")
    print(df["function_class"].value_counts(dropna=False))
    print("\nfunction_class counts (missense only):")
    print(df[df["consequence"] == "missense"]["function_class"].value_counts(dropna=False))
    print("\nconsequence counts:")
    print(df["consequence"].value_counts(dropna=False))
    return df


df_a = load_and_classify(DATA_DIR / "urn_mavedb_00000068-a-1_scores.csv", "68-a (nutlin-3 + WT-p53 co-expression) -- OLD ground truth")
df_b = load_and_classify(DATA_DIR / "urn_mavedb_00000068-b-1_scores.csv", "68-b (nutlin-3, null background) -- NEW ground truth")

print(f"\n{'='*70}\nDIRECT COMPARISON: deleterious vs. benign, ALL variants\n{'='*70}")
a_counts = df_a["function_class"].value_counts()
b_counts = df_b["function_class"].value_counts()
print(f"68-a: deleterious={a_counts.get('deleterious',0)}  benign={a_counts.get('benign',0)}  "
      f"intermediate={a_counts.get('intermediate',0)}  missing={df_a['function_class'].isna().sum()}")
print(f"68-b: deleterious={b_counts.get('deleterious',0)}  benign={b_counts.get('benign',0)}  "
      f"intermediate={b_counts.get('intermediate',0)}  missing={df_b['function_class'].isna().sum()}")