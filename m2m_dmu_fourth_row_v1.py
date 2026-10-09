"""
m2m_dmu_fourth_row_v1.py  --  PRE-REGISTRATION (written Day 78, before any D(mu) score is joined)

COMMIT THIS FILE BEFORE ITS FIRST REAL RUN. Real runs need --prereg-committed.
Run from the folder holding the joined key tables and m2m_benchmark_auc_v1.py:
    python m2m_dmu_fourth_row_v1.py --prereg-committed
(--selftest replaces D(mu) inputs with noise; code-path check only.)

WHAT THIS ADDS: D(mu) as a fourth row beside SIFT, CADD, AlphaMissense, using the same
labels, scope, common-set rule, bootstrap (B=2000, seed=78) and sign rules as
m2m_benchmark_auc_v1.py (imported, not copied).

SCORE (higher = more deleterious; no sign flipping, SIGN WARNING only)
  s(q) = ln(1 + 49*q).  Locked weights (compute_reweighted_dmu_v1.py): w2=0.5767,
  w3=0.3760, w4=0.0473. Original q_2 only (missense q_2 is the constant 0.03, so it cannot
  change ranks and is omitted). q_2_v2 is EXCLUDED: it is the within-source rank of raw_score,
  the readout that defines function_class (label leakage).
  q_3 = burial percentile (structure), q_4 = proximity to bound partner (structure), both
  per residue (layer_feature_extraction2.py). Neither is label- or predictor-derived.
  Per-variant score is joined on (gene, protein position) from canonical-source missense rows
  of variant_layer_features_v3_q2corrected.csv; the script hard-stops if q_3/q_4 differ within
  a position.

COVERAGE: D(mu) exists only where q_3 and q_4 exist (BRCA1 structure covers residues 4-97 and
  1649-1859 only; TP53 per its structure file). Every analysis is on the covered subset and
  n is printed. This is a different, smaller denominator than the tool benchmark.

TWO D(mu) VARIANTS
  DMU_LOGO (PRIMARY): logistic regression on [s(q3), s(q4)] fitted on the OTHER gene's labelled
    covered variants (leave-one-gene-out: BRCA1 scored with a TP53 fit and TP53 with a BRCA1
    fit), labels = the benchmark concordant labels. Out-of-sample by gene.
  DMU_LOCKED (SECONDARY, in-sample): the locked Day 47 weights, which were fitted on
    pooled TP53+BRCA1 benign/deleterious labels that overlap the benchmark variants. Report it
    as optimistic and labelled in-sample.

PRIMARY DENOMINATOR: labelled missense variants covered by D(mu) AND scored by all of SIFT,
  CADD, AlphaMissense (same set for every row). Secondary: D(mu) on all its covered labelled
  variants. Genes never pooled or compared with each other. No pass/fail criterion.

LIMITATION TO STATE: weights fitted on assay-derived labels; the LOGO fit uses the same
  benchmark labels from the other gene; class balance and small n widen intervals.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_benchmark_auc_v1 import (make_labels, auc, boot_indices, ci, IN_SCOPE, B, SEED,
                                      sha256)
except ImportError:
    print("HARD STOP: run from the folder containing m2m_benchmark_auc_v1.py")
    sys.exit(1)
from sklearn.linear_model import LogisticRegression

W3, W4 = 0.3760, 0.0473
TOOLCOLS = {"SIFT": ("sift_score", -1.0), "CADD": ("cadd_phred_max", 1.0),
            "AlphaMissense": ("am_pathogenicity", 1.0)}


def stop(msg):
    print("\nHARD STOP: " + msg)
    sys.exit(1)


def s(q):
    return np.log1p(49.0 * np.asarray(q, dtype=float))


def per_position_q(layer, gene, source):
    d = layer[(layer["gene"] == gene) & (layer["source_file"] == source)
              & layer["consequence"].astype(str).str.contains("missense")
              & layer["q_3"].notna() & layer["q_4"].notna()].copy()
    if d.empty:
        stop(f"no covered canonical missense rows for {gene}/{source}")
    d["pos"] = d["position"].round().astype(int)
    g = d.groupby("pos")[["q_3", "q_4"]].agg(["min", "max"])
    bad = ((g[("q_3", "max")] - g[("q_3", "min")]).abs() > 1e-9) | \
          ((g[("q_4", "max")] - g[("q_4", "min")]).abs() > 1e-9)
    if bad.any():
        stop(f"{gene}: q_3/q_4 differ within {int(bad.sum())} positions; join by position invalid")
    return d.groupby("pos")[["q_3", "q_4"]].first()


def prep(gene, key_path, layer, source, selftest, rng):
    k = pd.read_csv(key_path, sep="\t")
    k = k[k["join_status"].isin(IN_SCOPE)].copy()
    k["label"] = make_labels(k, gene)
    k = k[k["label"].notna()].copy()
    k["pos"] = k["protein_start"].round().astype(int)
    q = per_position_q(layer, gene, source)
    k = k.join(q, on="pos")
    k = k[k["q_3"].notna() & k["q_4"].notna()].copy()
    if selftest:
        k["q_3"] = rng.uniform(0, 1, len(k))
        k["q_4"] = rng.uniform(0, 1, len(k))
    k["s3"], k["s4"] = s(k["q_3"]), s(k["q_4"])
    k["DMU_LOCKED"] = W3 * k["s3"] + W4 * k["s4"]
    print(f"{gene}: labelled missense covered by D(mu): {len(k)} "
          f"(pos={int((k.label == 1).sum())}, neg={int((k.label == 0).sum())})")
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=".")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--layer", default="data/variant_layer_features_v3_q2corrected.csv")
    ap.add_argument("--prereg-committed", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not a.selftest and not a.prereg_committed:
        stop("commit this script's header first, then re-run with --prereg-committed")
    if not os.path.exists(a.layer):
        stop(f"missing {a.layer}")
    layer = pd.read_csv(a.layer)
    layer.columns = [c.strip() for c in layer.columns]
    layer["is_canon"] = layer["is_canonical_source"].astype(str) == "True"
    rng = np.random.default_rng(1)
    sources = {"BRCA1": "BRCA1_97", "TP53": "TP53_68b"}
    data = {g: prep(g, os.path.join(a.indir, f"{g.lower()}_variant_key_sift_cadd_am_v1.tsv"),
                    layer[layer["is_canon"]], sources[g], a.selftest, rng)
            for g in ("BRCA1", "TP53")}

    rows = []
    for gene, other in (("BRCA1", "TP53"), ("TP53", "BRCA1")):
        d, o = data[gene], data[other]
        if o["label"].nunique() < 2 or d["label"].nunique() < 2:
            stop(f"{gene}/{other}: a class is missing")
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        d["DMU_LOGO"] = clf.decision_function(d[["s3", "s4"]])
        print(f"{gene}: LOGO fit on {other} n={len(o)} coef s3={clf.coef_[0][0]:.4f} "
              f"s4={clf.coef_[0][1]:.4f}")
        cols = {**{t: c for t, (c, _) in TOOLCOLS.items()}, "DMU_LOGO": "DMU_LOGO",
                "DMU_LOCKED": "DMU_LOCKED"}
        sign = {t: sg for t, (c, sg) in TOOLCOLS.items()}
        sign.update({"DMU_LOGO": 1.0, "DMU_LOCKED": 1.0})
        common = d.dropna(subset=[c for t, c in cols.items() if t in TOOLCOLS])
        for name, sub in (("primary_common_covered", common), ("secondary_dmu_covered", d)):
            y = sub["label"].to_numpy().astype(int)
            if y.sum() < 2 or (len(y) - y.sum()) < 2:
                print(f"  [{name}] skipped (n_pos={int(y.sum())}, n_neg={len(y) - int(y.sum())})")
                continue
            idx = boot_indices(y, np.random.default_rng(SEED))
            pt, bs = {}, {}
            tools = list(cols) if name.startswith("primary") else ["DMU_LOGO", "DMU_LOCKED"]
            for t in tools:
                sc = sign[t] * sub[cols[t]].to_numpy().astype(float)
                pt[t] = auc(y, sc)
                bs[t] = np.array([auc(y[i], sc[i]) for i in idx])
                lo, hi = ci(bs[t])
                warn = "SIGN WARNING" if pt[t] < 0.5 else ""
                print(f"  [{name}] {gene} {t:14s} n={len(y)} pos={int(y.sum())} "
                      f"AUC={pt[t]:.4f} [{lo:.4f}, {hi:.4f}] {warn}")
                rows.append(dict(gene=gene, analysis=name, tool=t, n=len(y), n_pos=int(y.sum()),
                                 n_neg=len(y) - int(y.sum()), value=pt[t], ci_lo=lo, ci_hi=hi,
                                 sign_warning=warn))
            if name.startswith("primary"):
                for t in TOOLCOLS:
                    dd = bs["DMU_LOGO"] - bs[t]
                    lo, hi = ci(dd)
                    print(f"  [{name}] diff DMU_LOGO-{t}: {pt['DMU_LOGO'] - pt[t]:+.4f} "
                          f"[{lo:+.4f}, {hi:+.4f}]")
                    rows.append(dict(gene=gene, analysis=name, tool=f"DMU_LOGO-{t}", n=len(y),
                                     n_pos=int(y.sum()), n_neg=len(y) - int(y.sum()),
                                     value=pt["DMU_LOGO"] - pt[t], ci_lo=lo, ci_hi=hi,
                                     sign_warning=""))

    suf = "_selftest" if a.selftest else ""
    tp = os.path.join(a.outdir, f"m2m_dmu_fourth_row_v1_table{suf}.tsv")
    pd.DataFrame(rows).to_csv(tp, sep="\t", index=False)
    jp = os.path.join(a.outdir, f"m2m_dmu_fourth_row_v1_results{suf}.json")
    with open(jp, "w") as f:
        json.dump({"selftest": a.selftest, "seed": SEED, "B": B,
                   "script_sha256": sha256(os.path.abspath(__file__)), "rows": rows}, f, indent=2)
    print(f"wrote {tp}\nwrote {jp}")


if __name__ == "__main__":
    main()