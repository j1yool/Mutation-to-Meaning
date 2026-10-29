"""
m2m_projectc_nonident_build_v1.py  --  builds m2m_projectc_nonident_input_v1.tsv for m2m_projectc_nonident_v1.py

Run from the MUTATION TO MEANING folder:   python m2m_projectc_nonident_build_v1.py

WHAT IT DOES
Reuses prep() from m2m_dmu_fourth_row_v1.py (same labels, scope, structure coverage and position join) and
repeats its DMU_LOGO fit (leave-one-gene-out logistic regression on s(q3), s(q4), C=1e6). The feature "D" in the
output is DMU_LOGO, the same D(mu) used in the VUS analysis and in m2m_projectc_cases_v2.tsv.
Sample = labelled missense covered by D(mu) AND scored by SIFT, CADD and AlphaMissense (the locked "primary
common covered" set).

HARD STOPS (nothing is written on any stop)
 1. zero rows after any join
 2. counts must equal the locked fourth-row results (m2m_dmu_fourth_row_v1_results.json, Day 79):
    BRCA1 n=286 (198 pos / 88 neg), TP53 n=211 (195 pos / 16 neg)
 3. AUC of D must reproduce the locked DMU_LOGO values: BRCA1 0.7051, TP53 0.7309 (to 4 decimals)
 4. rows sharing an amino-acid substitution must have identical features (max - min <= 1e-9)
 5. each class needs at least 10 rows per gene after de-duplication

DE-DUPLICATION (decided here, before any statistic is computed)
Unit = distinct amino-acid substitution. Rows that share a substitution share tool scores and D, so they would be
zero-distance same-label neighbours and deflate the 1-NN error. Rows are collapsed to one per (substitution, label).
A substitution carrying both labels keeps one row per label: identical features with opposite labels are kept
because they are exactly the case the test is about.
Counts before and after de-duplication are printed.

OUTPUTS
m2m_projectc_nonident_input_v1.tsv                columns gene, vkey, residue, label, D, sift_score,
                                                   cadd_phred_max, am_pathogenicity
m2m_projectc_nonident_input_v1_provenance.json     counts, gates, sha256 of the script and every source file
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_benchmark_auc_v1 import auc, substitution_id, sha256
    from m2m_dmu_fourth_row_v1 import prep, TOOLCOLS
except ImportError:
    print("HARD STOP: run from the folder containing m2m_benchmark_auc_v1.py and m2m_dmu_fourth_row_v1.py")
    sys.exit(1)
from sklearn.linear_model import LogisticRegression

GENES = ("BRCA1", "TP53")
SOURCES = {"BRCA1": "BRCA1_97", "TP53": "TP53_68b"}
EXPECT = {"BRCA1": {"n": 286, "pos": 198, "neg": 88, "auc": 0.7051},
          "TP53": {"n": 211, "pos": 195, "neg": 16, "auc": 0.7309}}
AUC_TOL = 6e-5
MIN_CLASS = 10
OUT_TSV = "m2m_projectc_nonident_input_v1.tsv"
OUT_JSON = "m2m_projectc_nonident_input_v1_provenance.json"
COLS = ["gene", "vkey", "residue", "label", "D", "sift_score", "cadd_phred_max", "am_pathogenicity"]
FEAT = ["D", "sift_score", "cadd_phred_max", "am_pathogenicity"]
SPREAD_TOL = 1e-9


def stop(msg):
    print("\nHARD STOP: %s. Nothing written." % msg)
    sys.exit(1)


def build(indir, layer_path, expect):
    if not os.path.exists(layer_path):
        stop("missing %s" % layer_path)
    keys = {g: os.path.join(indir, "%s_variant_key_sift_cadd_am_v1.tsv" % g.lower()) for g in GENES}
    for g, p in keys.items():
        if not os.path.exists(p):
            stop("missing %s" % p)
    layer = pd.read_csv(layer_path)
    layer.columns = [c.strip() for c in layer.columns]
    layer["is_canon"] = layer["is_canonical_source"].astype(str) == "True"
    canon = layer[layer["is_canon"]]
    rng = np.random.default_rng(1)
    data = {g: prep(g, keys[g], canon, SOURCES[g], False, rng) for g in GENES}

    frames, report = [], {}
    for gene, other in (("BRCA1", "TP53"), ("TP53", "BRCA1")):
        d, o = data[gene], data[other]
        if len(d) == 0 or len(o) == 0:
            stop("zero matched rows for %s or %s" % (gene, other))
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        d["D"] = clf.decision_function(d[["s3", "s4"]])
        common = d.dropna(subset=[c for c, _ in TOOLCOLS.values()]).copy()
        if len(common) == 0:
            stop("zero matched rows for %s after requiring SIFT, CADD and AlphaMissense" % gene)
        y = common["label"].astype(int).to_numpy()
        n, npos = len(y), int(y.sum())
        nneg = n - npos
        a = float(auc(y, common["D"].to_numpy(float)))
        print("%s: common covered n=%d (pos %d / neg %d), AUC of D = %.4f" % (gene, n, npos, nneg, a))
        if expect is not None:
            e = expect[gene]
            if (n, npos, nneg) != (e["n"], e["pos"], e["neg"]):
                stop("%s counts %s differ from the locked %s" % (gene, (n, npos, nneg), (e["n"], e["pos"], e["neg"])))
            if abs(a - e["auc"]) > AUC_TOL:
                stop("%s AUC of D %.5f does not reproduce the locked %.4f" % (gene, a, e["auc"]))

        common["subst"] = substitution_id(common)
        n_nosub = int(common["subst"].isna().sum())
        if n_nosub:
            stop("%s: %d rows have no substitution id (amino_acids missing; note pandas reads the text N/A, "
                 "Asn to Ala, as missing)" % (gene, n_nosub))
        common["residue"] = common["pos"].astype(int)
        grp = common.groupby("subst")[FEAT]
        spread = float((grp.max() - grp.min()).abs().max().max())
        if spread > SPREAD_TOL:
            stop("%s: rows sharing a substitution differ in features by %.3g" % (gene, spread))
        lab_n = common.groupby("subst")["label"].nunique()
        n_conflict = int((lab_n > 1).sum())
        dedup = common.drop_duplicates(subset=["subst", "label"]).copy()
        dedup["label"] = dedup["label"].astype(int)
        dedup["vkey"] = dedup["subst"] + ":" + dedup["label"].astype(str)
        d0, d1 = int((dedup["label"] == 0).sum()), int((dedup["label"] == 1).sum())
        if min(d0, d1) < MIN_CLASS:
            stop("%s has %d benign and %d deleterious after de-duplication" % (gene, d0, d1))
        dedup["gene"] = gene
        print("%s: rows %d -> %d after de-duplication; distinct substitutions %d; substitutions with both labels %d; "
              "benign %d / deleterious %d; distinct residues %d"
              % (gene, n, len(dedup), common["subst"].nunique(), n_conflict, d0, d1, dedup["residue"].nunique()))
        frames.append(dedup[COLS])
        report[gene] = {"rows_before": n, "pos_before": npos, "neg_before": nneg, "auc_D": a,
                        "rows_after": int(len(dedup)), "distinct_substitutions": int(common["subst"].nunique()),
                        "substitutions_with_both_labels": n_conflict, "benign_after": d0, "deleterious_after": d1,
                        "distinct_residues": int(dedup["residue"].nunique())}
    out = pd.concat(frames, ignore_index=True)
    if len(out) == 0 or out[COLS].isna().any().any():
        stop("output empty or contains missing values")
    sources = {"layer": layer_path, **{g: p for g, p in keys.items()}}
    return out, report, sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=".")
    ap.add_argument("--layer", default="data/variant_layer_features_v3_q2corrected.csv")
    a = ap.parse_args()
    out, report, sources = build(a.indir, a.layer, EXPECT)
    out.to_csv(OUT_TSV, sep="\t", index=False)
    prov = {"script_sha256": sha256(os.path.abspath(__file__)), "output": OUT_TSV, "output_sha256": sha256(OUT_TSV),
            "D_definition": "DMU_LOGO from m2m_dmu_fourth_row_v1.py logic", "expected_locked": EXPECT,
            "report": report, "sources": {k: {"path": v, "sha256": sha256(v)} for k, v in sources.items()}}
    with open(OUT_JSON, "w") as f:
        json.dump(prov, f, indent=2)
    print("script_sha256:", prov["script_sha256"])
    print("output_sha256:", prov["output_sha256"])
    print("FILES_WRITTEN:", OUT_TSV, OUT_JSON)


if __name__ == "__main__":
    main()