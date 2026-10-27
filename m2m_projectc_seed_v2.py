"""
m2m_projectc_seed_v2.py - Day 93. EXPLORATORY (R6: no pre-registration, no self-test). Supersedes m2m_projectc_seed_v1.py.
Plan item: Project C case collection (Day 180 deliverable), pulled forward. No plan pivot.

Why v2: v1 joined the reclassification table to the key tables and kept 32 of 101 BRCA1 and 5 of 21 TP53 rows (pool 37).
v2 reuses the pre-registered VUS pipeline: vus_frame, prep and DMU_LOGO are imported from m2m_vus_dmu_v1.py,
m2m_dmu_fourth_row_v1.py and m2m_benchmark_auc_v1.py, not rewritten. Hard stops before anything is written:
reference AUC reproduces 0.7051 (BRCA1) and 0.7309 (TP53) within 1e-4; covered VUS counts equal 355 and 334.

Seed rule (fixed before any seed table is written):
  Pool, per gene: covered VUS from vus_frame with SIFT, CADD phred max and AlphaMissense all present, duplicates on
  (position, amino_acids) collapsed, first kept after sorting by VariationID.
  Ranks: within-gene percentile rank inside the pool; SIFT negated (lower score = more damaging).
  Disagreement = max - min of the three ranks. Seeds: top 15 per gene by disagreement (ties: VariationID ascending).
  D percentile is reported, not used for selection. Higher D = more pathogenic-like (logistic decision function, label 1 = pathogenic).
Anchors: per gene, the 3 concordant pathogenic reference variants with the highest D and the 3 concordant benign reference
  variants with the lowest D (ties: file order). Anchor columns are those present in the reference frame.
Outputs: m2m_projectc_seed_v2.tsv, m2m_projectc_seed_v2_gates.json
"""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_vus_dmu_v1 import vus_frame, TOOLCOLS, SOURCES, EXPECTED_AUC
    from m2m_benchmark_auc_v1 import auc, sha256
    from m2m_dmu_fourth_row_v1 import prep
except ImportError as e:
    print("HARD STOP: run from the folder containing the three m2m scripts:", e)
    sys.exit(1)
from sklearn.linear_model import LogisticRegression

LAYER = "data/variant_layer_features_v3_q2corrected.csv"
EXPECT_COVERED = {"BRCA1": 355, "TP53": 334}
TOP_N = 15
SEED_COLS = ["VariationID", "amino_acids", "pos", "clinvar_tier", "sift_score", "sift_pred",
             "cadd_phred_max", "am_pathogenicity", "am_class", "D", "d_pctile",
             "r_sift", "r_cadd", "r_am", "disagreement"]
ANCHOR_COLS = ["VariationID", "substitution", "amino_acids", "protein_start", "function_class", "label", "D"] + TOOLCOLS


def stop(msg):
    print("HARD STOP:", msg)
    sys.exit(1)


def main():
    if not os.path.exists(LAYER):
        stop("missing " + LAYER)
    layer = pd.read_csv(LAYER)
    layer.columns = [c.strip() for c in layer.columns]
    canon = layer[layer["is_canonical_source"].astype(str) == "True"]
    keys = {g: os.path.join(".", f"{g.lower()}_variant_key_sift_cadd_am_v1.tsv") for g in SOURCES}
    for g, p in keys.items():
        if not os.path.exists(p):
            stop("missing " + p)
    ref_fit = {g: prep(g, keys[g], canon, SOURCES[g], False, None) for g in SOURCES}
    gates, out = {}, []
    for g, other in (("BRCA1", "TP53"), ("TP53", "BRCA1")):
        o = ref_fit[other]
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        r = ref_fit[g].dropna(subset=TOOLCOLS).copy()
        r["D"] = clf.decision_function(r[["s3", "s4"]])
        got = auc(r["label"].astype(int).to_numpy(), r["D"].to_numpy())
        if abs(got - EXPECTED_AUC[g]) > 1e-4:
            stop(f"{g}: reference AUC {got:.4f} != {EXPECTED_AUC[g]:.4f}")
        print(f"REPRODUCTION {g}: AUC {got:.4f} PASS (n={len(r)})")
        v, c = vus_frame(g, keys[g], canon)
        if len(v) != EXPECT_COVERED[g]:
            stop(f"{g}: covered VUS {len(v)} != {EXPECT_COVERED[g]}")
        v = v.copy()
        v["D"] = clf.decision_function(v[["s3", "s4"]])
        for col in TOOLCOLS:
            v[col] = pd.to_numeric(v[col], errors="coerce")
        pool = v.dropna(subset=TOOLCOLS).copy()
        n_tools = len(pool)
        pool = pool.sort_values(["VariationID"]).drop_duplicates(["pos", "amino_acids"], keep="first")
        gates[g] = {"covered_vus": int(len(v)), "all_three_tools": int(n_tools),
                    "pool_after_dedup": int(len(pool)), "reference_auc": float(got)}
        print(g, json.dumps(gates[g]))
        pool["r_sift"] = (-pool["sift_score"]).rank(pct=True)
        pool["r_cadd"] = pool["cadd_phred_max"].rank(pct=True)
        pool["r_am"] = pool["am_pathogenicity"].rank(pct=True)
        pool["d_pctile"] = pool["D"].rank(pct=True)
        rr = pool[["r_sift", "r_cadd", "r_am"]]
        pool["disagreement"] = rr.max(axis=1) - rr.min(axis=1)
        pool = pool.sort_values(["disagreement", "VariationID"], ascending=[False, True])
        seeds = pool.head(TOP_N)[[c for c in SEED_COLS if c in pool.columns]].copy()
        seeds.insert(0, "role", "seed")
        seeds.insert(0, "gene", g)
        seeds["rank_in_gene"] = range(1, len(seeds) + 1)
        seeds["pool_n"] = len(pool)
        out.append(seeds)
        have = [c for c in ANCHOR_COLS if c in r.columns]
        print(g, "anchor columns:", have)
        lab = r["label"].astype(int)
        for role, sub, asc in (("anchor_pathogenic", r[lab == 1], False), ("anchor_benign", r[lab == 0], True)):
            a = sub.sort_values("D", ascending=asc, kind="stable").head(3)[have].copy()
            a.insert(0, "role", role)
            a.insert(0, "gene", g)
            out.append(a)
    res = pd.concat(out, ignore_index=True)
    res.to_csv("m2m_projectc_seed_v2.tsv", sep="\t", index=False, float_format="%.4f")
    inputs = {"layer": sha256(LAYER), **{g + "_key": sha256(p) for g, p in keys.items()}}
    with open("m2m_projectc_seed_v2_gates.json", "w") as f:
        json.dump({"gates": gates, "input_sha256": inputs, "top_n": TOP_N, "rows_written": int(len(res))}, f, indent=2)
    show = res[res["role"] == "seed"][["gene", "rank_in_gene", "amino_acids", "pos", "D", "disagreement"]]
    print(show.to_string(index=False))
    print(res[res["role"] != "seed"][["gene", "role", "D"]].to_string(index=False))
    print("ROWS WRITTEN:", len(res), "-> m2m_projectc_seed_v2.tsv")


if __name__ == "__main__":
    main()