"""m2m_roc_curves_v1.py -- plots ONLY the already-registered rows: primary_common (SIFT, CADD, AlphaMissense) from m2m_benchmark_auc_v1_results.json and primary_common_covered (SIFT, CADD, AlphaMissense, DMU_LOGO) from m2m_dmu_fourth_row_v1_results.json; no new inference (R6).

Run from the folder holding the two key tables, both results JSONs, m2m_benchmark_auc_v1.py
and m2m_dmu_fourth_row_v1.py:
    python m2m_roc_curves_v1.py --layer data/variant_layer_features_v3_q2corrected.csv

Panels: A/B = BRCA1/TP53 on the D(mu)-covered common set (all four scores, same variants).
        C/D = BRCA1/TP53 on the full common set (SIFT, CADD, AlphaMissense; D(mu) not defined there).
D(mu) curve = DMU_LOGO (primary, out-of-sample by gene). DMU_LOCKED (in-sample) is not drawn.
HARD STOP if any recomputed AUC, n, n_pos or n_neg differs from the registered JSON rows.
Outputs: m2m_roc_curves_v1.png, m2m_roc_curves_v1.pdf, m2m_roc_curves_v1_auc_check.tsv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_benchmark_auc_v1 import make_labels, auc, IN_SCOPE, TOOLS
    from m2m_dmu_fourth_row_v1 import prep
except ImportError as e:
    print(f"HARD STOP: run from the folder with m2m_benchmark_auc_v1.py and "
          f"m2m_dmu_fourth_row_v1.py ({e})")
    sys.exit(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

GENES = ("BRCA1", "TP53")
SOURCES = {"BRCA1": "BRCA1_97", "TP53": "TP53_68b"}
TOL = 1e-9
COLORS = {"SIFT": "#E69F00", "CADD": "#56B4E9", "AlphaMissense": "#009E73", "D(mu)": "#CC79A7"}


def stop(msg):
    print("\nHARD STOP: " + msg)
    sys.exit(1)


def registered(rows, gene, analysis, tool):
    m = [r for r in rows if r["gene"] == gene and r["analysis"] == analysis and r["tool"] == tool]
    if len(m) != 1:
        stop(f"expected exactly 1 registered row for {gene}/{analysis}/{tool}, found {len(m)}")
    return m[0]


def full_common(gene, key_path):
    k = pd.read_csv(key_path, sep="\t")
    k = k[k["join_status"].isin(IN_SCOPE)].copy()
    k["label"] = make_labels(k, gene)
    k = k[k["label"].notna()].copy()
    return k.dropna(subset=[c for c, _ in TOOLS.values()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=".")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--layer", default="data/variant_layer_features_v3_q2corrected.csv")
    ap.add_argument("--bench-json", default="m2m_benchmark_auc_v1_results.json")
    ap.add_argument("--dmu-json", default="m2m_dmu_fourth_row_v1_results.json")
    a = ap.parse_args()
    for p in (a.layer, a.bench_json, a.dmu_json):
        if not os.path.exists(p):
            stop(f"missing {p}")
    bench = json.load(open(a.bench_json))["rows"]
    dmu = json.load(open(a.dmu_json))["rows"]

    layer = pd.read_csv(a.layer)
    layer.columns = [c.strip() for c in layer.columns]
    layer["is_canon"] = layer["is_canonical_source"].astype(str) == "True"
    layer = layer[layer["is_canon"]]
    rng = np.random.default_rng(1)  # unused unless selftest; kept for prep() signature
    keys = {g: os.path.join(a.indir, f"{g.lower()}_variant_key_sift_cadd_am_v1.tsv") for g in GENES}
    cov = {g: prep(g, keys[g], layer, SOURCES[g], False, rng) for g in GENES}

    panels, checks = {}, []

    def add(panel, gene, sub, score_name, scores, reg):
        y = sub["label"].to_numpy().astype(int)
        s = np.asarray(scores, dtype=float)
        v = auc(y, s)
        n, npos = len(y), int(y.sum())
        diff = abs(v - reg["value"])
        checks.append(dict(panel=panel, gene=gene, score=score_name, n=n, n_positive=npos,
                           n_negative=n - npos, auc_recomputed=v, auc_registered=reg["value"],
                           abs_diff=diff))
        if (n, npos, n - npos) != (reg["n"], reg["n_pos"], reg["n_neg"]):
            stop(f"{panel} {gene} {score_name}: n/pos/neg {(n, npos, n - npos)} != registered "
                 f"{(reg['n'], reg['n_pos'], reg['n_neg'])}")
        if diff > TOL:
            stop(f"{panel} {gene} {score_name}: AUC {v:.12f} != registered {reg['value']:.12f}")
        fpr, tpr, _ = roc_curve(y, s)
        panels.setdefault((panel, gene), []).append((score_name, fpr, tpr, v, n, npos))

    for gene, other, pc, pf in (("BRCA1", "TP53", "A", "C"), ("TP53", "BRCA1", "B", "D")):
        d, o = cov[gene], cov[other]
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        d = d.copy()
        d["DMU_LOGO"] = clf.decision_function(d[["s3", "s4"]])
        common = d.dropna(subset=[c for c, _ in TOOLS.values()])
        for t, (col, sg) in TOOLS.items():
            add(pc, gene, common, t, sg * common[col].to_numpy(float),
                registered(dmu, gene, "primary_common_covered", t))
        add(pc, gene, common, "D(mu)", common["DMU_LOGO"].to_numpy(float),
            registered(dmu, gene, "primary_common_covered", "DMU_LOGO"))
        fc = full_common(gene, keys[gene])
        for t, (col, sg) in TOOLS.items():
            add(pf, gene, fc, t, sg * fc[col].to_numpy(float),
                registered(bench, gene, "primary_common", t))

    fig, axes = plt.subplots(2, 2, figsize=(10, 9.5))
    layout = {"A": axes[0, 0], "B": axes[0, 1], "C": axes[1, 0], "D": axes[1, 1]}
    titles = {"A": "covered set (4 scores, same variants)", "B": "covered set (4 scores, same variants)",
              "C": "full common set (3 tools)", "D": "full common set (3 tools)"}
    for (panel, gene), curves in sorted(panels.items()):
        ax = layout[panel]
        for name, fpr, tpr, v, n, npos in curves:
            ax.plot(fpr, tpr, color=COLORS[name], lw=2,
                    label=f"{name}  AUC {v:.4f}  (n={n}, pos={npos}, neg={n - npos})")
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"{panel}. {gene}: {titles[panel]}", fontsize=10)
        ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.tight_layout()
    png = os.path.join(a.outdir, "m2m_roc_curves_v1.png")
    pdf = os.path.join(a.outdir, "m2m_roc_curves_v1.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    tsv = os.path.join(a.outdir, "m2m_roc_curves_v1_auc_check.tsv")
    pd.DataFrame(checks).to_csv(tsv, sep="\t", index=False)

    chk = pd.DataFrame(checks)
    print(chk.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"rows checked: {len(chk)}   max abs diff: {chk.abs_diff.max():.3e}   mismatches: 0")
    print(f"wrote {png}\nwrote {pdf}\nwrote {tsv}")


if __name__ == "__main__":
    main()