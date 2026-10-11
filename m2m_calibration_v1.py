"""
m2m_calibration_v1.py  --  PRE-REGISTRATION (written Day 79, before any calibration output was produced)

COMMIT THIS FILE BEFORE ITS FIRST REAL RUN. Real runs need --prereg-committed.
Run from the folder holding the joined key tables and m2m_benchmark_auc_v1.py:
    python m2m_calibration_v1.py --prereg-committed
(--selftest replaces the score with uniform noise; code-path check only, writes *_selftest files.)

WHAT THIS ADDS: the calibration plot the plan requires for the best-performing score.

SELECTION RULE (fixed before running)
  Best-performing score, per gene = the score with the highest AUC in the primary common-set
  table of m2m_benchmark_auc_v1 (SIFT, CADD, AlphaMissense). This header was written after that
  table was known: AlphaMissense is highest in both genes (BRCA1 0.9621, TP53 0.9936). D(mu)
  (m2m_dmu_fourth_row_v1) is below AlphaMissense in both genes on the covered subset, so the
  cross-validated-mapping branch for D(mu) is NOT used. No recalibration is fitted: the RAW
  am_pathogenicity value is evaluated as a probability of the deleterious label.

DATA (same labels, scope and common-set rule as m2m_benchmark_auc_v1.py; imported, not copied)
  Common set = labelled missense variants with a score from SIFT, CADD and AlphaMissense.
  Locked counts checked at run time (hard stop on mismatch):
    BRCA1 n=307 (198 deleterious / 109 benign);  TP53 n=295 (205 / 90).
  Positive class = deleterious (label 1). Genes are never pooled.

PLOT AND METRICS
  Reliability diagram, 5 quantile bins of the raw score per gene. Bin edges are the 0/20/40/60/
  80/100% quantiles of the observed scores and are held FIXED across bootstrap resamples; bin
  i = (edge_i, edge_i+1], first bin includes the minimum. HARD STOP if tied scores collapse the
  5 bins. x = mean predicted score in the bin, y = observed fraction deleterious, 95% interval
  per bin. n and n_pos per bin are printed and written.
  Brier score = mean((score - label)^2). ECE = sum over bins of (n_bin/n) * |observed - mean
  predicted|. Both with stratified bootstrap 95% CI (positives and negatives resampled
  separately), B = 2000, seed = 78, percentile CI; the resampling unit is the variant row.
  NO PASS/FAIL CRITERION. Descriptive.

LIMITATIONS TO STATE IN THE PAPER
  (1) The label sets are 64.5% (BRCA1) and 69.5% (TP53) deleterious by construction, not a
      clinical prevalence; the plot shows calibration to THIS label set only.
  (2) AlphaMissense is not trained to this label set's prevalence, so miscalibration here is
      not a defect of the tool.
  (3) Rows sharing an amino-acid substitution share a score, so effective n is lower than n.
  (4) Labels combine ClinVar tiers with assay classes; predictor training data may overlap with
      ClinVar (circularity types 1 and 2, Grimm 2015). Not corrected here.

OUTPUTS
  m2m_calibration_v1_table.tsv    per-bin rows and summary rows (Brier, ECE)
  m2m_calibration_v1_results.json provenance + all numbers
  m2m_calibration_v1.png / .pdf   figure
"""
import argparse
import datetime
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_benchmark_auc_v1 import (make_labels, IN_SCOPE, TOOLS, SEED, B, sha256,
                                      boot_indices, ci)
except ImportError:
    print("HARD STOP: run from the folder containing m2m_benchmark_auc_v1.py")
    sys.exit(1)

K_BINS = 5
SCORE_COL = TOOLS["AlphaMissense"][0]  # am_pathogenicity
LOCKED = {"BRCA1": (307, 198, 109), "TP53": (295, 205, 90)}


def stop(msg):
    print("\nHARD STOP: " + msg)
    sys.exit(1)


def common_set(gene, path, selftest, rng_noise):
    if not os.path.exists(path):
        stop(f"missing {path}")
    k = pd.read_csv(path, sep="\t")
    k = k[k["join_status"].isin(IN_SCOPE)].copy()
    k["label"] = make_labels(k, gene)
    k = k[k["label"].notna()].copy()
    need = [c for c, _ in TOOLS.values()]
    k = k.dropna(subset=need).copy()
    n, npos = len(k), int((k["label"] == 1).sum())
    got = (n, npos, n - npos)
    print(f"{gene}: common set n={n} pos={npos} neg={n - npos}  locked={LOCKED[gene]}")
    if got != LOCKED[gene]:
        stop(f"{gene} counts {got} do not match locked {LOCKED[gene]}")
    if selftest:
        k[SCORE_COL] = rng_noise.uniform(0, 1, len(k))
    return k


def bin_index(p, edges):
    return np.digitize(p, edges[1:-1], right=True)


def stats(y, p, bidx):
    n = len(y)
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    obs = np.full(K_BINS, np.nan)
    for b in range(K_BINS):
        m = bidx == b
        if m.sum() == 0:
            continue
        obs[b] = y[m].mean()
        ece += m.sum() / n * abs(obs[b] - p[m].mean())
    return brier, float(ece), obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=".")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--prereg-committed", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not a.selftest and not a.prereg_committed:
        stop("commit this script's header first, then re-run with --prereg-committed")

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"m2m_calibration_v1  {stamp}  selftest={a.selftest}")
    if a.selftest:
        print("SELFTEST: score replaced by noise. Results are meaningless.")
    rng_noise = np.random.default_rng(1)
    rows, panels = [], {}
    for gene in ("BRCA1", "TP53"):
        d = common_set(gene, os.path.join(a.indir, f"{gene.lower()}_variant_key_sift_cadd_am_v1.tsv"),
                       a.selftest, rng_noise)
        y = d["label"].to_numpy().astype(int)
        p = d[SCORE_COL].to_numpy().astype(float)
        if p.min() < 0 or p.max() > 1:
            stop(f"{gene}: score outside [0,1]; not usable as a probability")
        edges = np.quantile(p, np.linspace(0, 1, K_BINS + 1))
        if len(np.unique(edges)) != K_BINS + 1:
            stop(f"{gene}: tied scores collapse the {K_BINS} quantile bins; edges={edges.tolist()}")
        bidx = bin_index(p, edges)
        brier, ece, obs = stats(y, p, bidx)
        idx = boot_indices(y, np.random.default_rng(SEED))
        bb, be, bo = [], [], []
        for i in idx:
            b_, e_, o_ = stats(y[i], p[i], bidx[i])
            bb.append(b_)
            be.append(e_)
            bo.append(o_)
        bo = np.array(bo)
        b_lo, b_hi = ci(np.array(bb))
        e_lo, e_hi = ci(np.array(be))
        print(f"  {gene} AlphaMissense  Brier={brier:.4f} [{b_lo:.4f}, {b_hi:.4f}]  "
              f"ECE={ece:.4f} [{e_lo:.4f}, {e_hi:.4f}]  prevalence={y.mean():.4f}")
        pts = []
        for b in range(K_BINS):
            m = bidx == b
            lo = float(np.nanpercentile(bo[:, b], 2.5))
            hi = float(np.nanpercentile(bo[:, b], 97.5))
            mp = float(p[m].mean())
            print(f"    bin {b + 1}: ({edges[b]:.4f}, {edges[b + 1]:.4f}]  n={int(m.sum())} "
                  f"n_pos={int(y[m].sum())}  mean_pred={mp:.4f}  observed={obs[b]:.4f} "
                  f"[{lo:.4f}, {hi:.4f}]")
            rows.append(dict(gene=gene, row="bin", bin=b + 1, edge_lo=float(edges[b]),
                             edge_hi=float(edges[b + 1]), n=int(m.sum()), n_pos=int(y[m].sum()),
                             mean_pred=mp, observed=float(obs[b]), obs_ci_lo=lo, obs_ci_hi=hi))
            pts.append((mp, float(obs[b]), lo, hi))
        rows.append(dict(gene=gene, row="Brier", n=len(y), n_pos=int(y.sum()), value=brier,
                         ci_lo=b_lo, ci_hi=b_hi))
        rows.append(dict(gene=gene, row="ECE", n=len(y), n_pos=int(y.sum()), value=ece,
                         ci_lo=e_lo, ci_hi=e_hi))
        panels[gene] = dict(pts=pts, brier=brier, ece=ece, n=len(y), prev=float(y.mean()),
                            b_ci=(b_lo, b_hi), e_ci=(e_lo, e_hi))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for ax, gene in zip(axes, ("BRCA1", "TP53")):
        P = panels[gene]
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
        x = np.array([t[0] for t in P["pts"]])
        yv = np.array([t[1] for t in P["pts"]])
        lo = np.array([t[2] for t in P["pts"]])
        hi = np.array([t[3] for t in P["pts"]])
        ax.errorbar(x, yv, yerr=[yv - lo, hi - yv], fmt="o-", color="tab:blue", capsize=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Mean AlphaMissense score in bin")
        ax.set_ylabel("Observed fraction deleterious")
        ax.set_title(f"{gene} (n = {P['n']}, {P['prev'] * 100:.1f}% deleterious)",
                     loc="left", fontsize=11, fontweight="bold")
        ax.text(0.04, 0.95, f"Brier {P['brier']:.3f} [{P['b_ci'][0]:.3f}, {P['b_ci'][1]:.3f}]\n"
                f"ECE {P['ece']:.3f} [{P['e_ci'][0]:.3f}, {P['e_ci'][1]:.3f}]",
                transform=ax.transAxes, va="top", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Calibration of the raw AlphaMissense score against the benchmark label set "
                 "(5 quantile bins)", x=0.01, ha="left", fontsize=11)

    suf = "_selftest" if a.selftest else ""
    tp = os.path.join(a.outdir, f"m2m_calibration_v1_table{suf}.tsv")
    pd.DataFrame(rows).to_csv(tp, sep="\t", index=False)
    jp = os.path.join(a.outdir, f"m2m_calibration_v1_results{suf}.json")
    with open(jp, "w") as f:
        json.dump({"timestamp": stamp, "selftest": a.selftest, "seed": SEED, "B": B,
                   "k_bins": K_BINS, "script_sha256": sha256(os.path.abspath(__file__)),
                   "rows": rows}, f, indent=2)
    png = os.path.join(a.outdir, f"m2m_calibration_v1{suf}.png")
    pdf = os.path.join(a.outdir, f"m2m_calibration_v1{suf}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"wrote {tp}\nwrote {jp}\nwrote {png}\nwrote {pdf}")


if __name__ == "__main__":
    main()