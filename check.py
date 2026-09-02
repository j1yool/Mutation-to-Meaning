import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import importlib.util
spec = importlib.util.spec_from_file_location(
    "pipeline_module",
    r"C:\Users\jamoo\Downloads\MUTATION TO MEANING\compute_reweighted_dmu_v2.py"
)
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

df = pm.load_and_validate(pm.INPUT_PATH, pm.REQUIRED_COLS)
canonical = df[df[pm.CANONICAL_COL].astype(str) == "True"].copy()
brca1 = canonical[canonical[pm.GENE_COL] == "BRCA1"]

print("BRCA1 rows, total:", len(brca1))
print("BRCA1 CLASS_COL value counts:\n", brca1[pm.CLASS_COL].value_counts(dropna=False))
brca1_vus_raw = brca1[brca1[pm.CLASS_COL] == "VUS"]
print("\nBRCA1 raw VUS rows (before dropna):", len(brca1_vus_raw))
print("Of those, missing q_2/q_3/q_4:\n", brca1_vus_raw[[pm.Q2_COL, pm.Q3_COL, pm.Q4_COL]].isna().sum())