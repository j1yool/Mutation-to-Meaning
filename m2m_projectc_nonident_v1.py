#!/usr/bin/env python
"""
m2m_projectc_nonident_v1.py  --  Project C: non-identifiability of variant labels given the feature set

PRE-REGISTRATION (this header is committed before any labelled feature table is read)
Plan-impact (R7, approved Day 95): Project C is reframed from "undecidable" to "non-identifiable given the
feature set". The plan deliverable (perspective piece with case evidence) is unchanged.

QUESTION
Among variants with a functional label, do the features used in the M2M benchmark leave a class overlap that
no function of those features can remove (a floor on classification error), after allowing for label error?

UNIT AND INPUT
Missense variants, one gene at a time (BRCA1, TP53). Input is m2m_projectc_nonident_input_v1.tsv with columns
gene, vkey, residue, label (1 deleterious, 0 benign), D, sift_score, cadd_phred_max, am_pathogenicity.

FEATURES
F4 (primary): D, SIFT, CADD, AlphaMissense.  F3 (secondary, reported only): SIFT, CADD, AlphaMissense.
Each feature becomes a within-gene average-rank percentile (rank / n), oriented so higher = more pathogenic
(SIFT is negated). Distance is Euclidean in rank space, all features equally weighted.

STATISTIC
e_b = class-balanced leave-one-out 1-NN error: the mean of the two per-class mean errors. All points tied at the
minimum distance share the vote, so a variant's error is the fraction of its tied nearest neighbours with the
opposite label (identical feature vectors with opposite labels therefore count as errors).
B_lb = (1 - sqrt(1 - 2 e_b)) / 2, with e_b capped at 0.5 (Cover and Hart 1967; two classes, equal priors).
This is an estimate of a lower bound on the balanced Bayes error. It is asymptotic: with finite n the 1-NN
error is biased upward, so B_lb is not a rigorous bound (see finite-n gate).
Label error: if labels are flipped independently with probability eps, B_noisy = eps + (1 - 2 eps) B_clean, so
B_clean = (B_noisy - eps) / (1 - 2 eps). Weile and Roth (2018) give no per-assay error rate, so eps is a
sensitivity parameter, not an estimate. Grid: 0, 0.05, 0.10, 0.20. Reference level: 0.10.
CI: cluster bootstrap over residues (variants at one residue share D), 2000 resamples, seed 95, resampling the
per-variant LOO errors (neighbour sets are not resampled). Resamples missing a class are skipped; more than 5%
skipped stops the run.
eps_star = the 2.5th percentile of B_lb. B_clean(eps) has a lower CI above 0 exactly when eps < eps_star, so
eps_star is the largest label-flip rate under which a nonzero floor is still supported.

FINITE-N GATE
e_half = mean balanced LOO-1NN error over 500 random half-subsamples of residues (neighbours searched inside
the subsample). If e_half - e_full >= 0.02 the 1-NN error is still falling with n, and the gene is
INCONCLUSIVE_FINITE_N. The 0.02 value is a chosen convention with no empirical basis.

VERDICT (F4, per gene)
INCONCLUSIVE_FINITE_N if the gate trips; else SUPPORTED_AT_0.10 if eps_star > 0.10; else NOT_SUPPORTED_AT_0.10.
Overall: BOTH_SUPPORTED, ONE_SUPPORTED, or NEITHER_SUPPORTED (inconclusive genes count as not supported).
Each gene needs at least 10 variants per class or the run stops. Nothing is written on any stop.

LIMITS TO STATE IN THE PAPER
Labels are MAVE-derived classes (BRCA1_97, TP53_68b), not clinical truth. A floor here is a floor for this
feature set and this label set. It says nothing about features not included. Feature-ties and position-level D
reduce effective n.

RUN
python m2m_projectc_nonident_v1.py --selftest
python m2m_projectc_nonident_v1.py --prereg-committed
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 95
N_BOOT = 2000
N_HALF = 500
EPS_REF = 0.10
EPS_GRID = (0.0, 0.05, 0.10, 0.20)
HALF_GATE = 0.02
MIN_CLASS = 10
MAX_SKIP_FRAC = 0.05
TIE_TOL = 1e-9
INPUT_DEFAULT = "m2m_projectc_nonident_input_v1.tsv"
OUT_PREFIX = "m2m_projectc_nonident_v1"
GENES = ("BRCA1", "TP53")
REQUIRED = ["gene", "vkey", "residue", "label", "D", "sift_score", "cadd_phred_max", "am_pathogenicity"]
FEATSETS = {
    "F4": ["D", "sift_score", "cadd_phred_max", "am_pathogenicity"],
    "F3": ["sift_score", "cadd_phred_max", "am_pathogenicity"],
}
SIGN = {"D": 1.0, "sift_score": -1.0, "cadd_phred_max": 1.0, "am_pathogenicity": 1.0}


class Stop(Exception):
    pass


def rank_features(df, cols):
    n = len(df)
    return np.column_stack([rankdata(SIGN[c] * df[c].to_numpy(float), method="average") / n for c in cols])


def loo_1nn_errors(X, y):
    sq = (X ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, np.inf)
    dmin = d2.min(axis=1)
    tie = d2 <= (dmin[:, None] + TIE_TOL)
    opp = y[None, :] != y[:, None]
    return (tie & opp).sum(axis=1) / tie.sum(axis=1)


def balanced(err, y):
    return 0.5 * (err[y == 0].mean() + err[y == 1].mean())


def cover_hart(e):
    e = min(float(e), 0.5)
    return (1.0 - math.sqrt(1.0 - 2.0 * e)) / 2.0


def noise_corrected(b_noisy, eps):
    return max(0.0, (b_noisy - eps) / (1.0 - 2.0 * eps))


def cluster_arrays(residue):
    res = np.asarray(residue)
    return [np.flatnonzero(res == r) for r in np.unique(res)]


def cluster_bootstrap(err, y, arrays, rng):
    e_vals, b_vals, skipped = [], [], 0
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(arrays), len(arrays))
        idx = np.concatenate([arrays[j] for j in pick])
        yy = y[idx]
        if (yy == 0).sum() == 0 or (yy == 1).sum() == 0:
            skipped += 1
            continue
        e = balanced(err[idx], yy)
        e_vals.append(e)
        b_vals.append(cover_hart(e))
    if skipped > MAX_SKIP_FRAC * N_BOOT:
        raise Stop("more than 5% of bootstrap resamples lacked a class (%d of %d)" % (skipped, N_BOOT))
    return np.array(e_vals), np.array(b_vals), skipped


def half_error(X, y, arrays, rng):
    m = len(arrays) // 2
    vals = []
    for _ in range(N_HALF):
        pick = rng.choice(len(arrays), m, replace=False)
        idx = np.concatenate([arrays[j] for j in pick])
        yy = y[idx]
        if min((yy == 0).sum(), (yy == 1).sum()) < 3:
            continue
        vals.append(balanced(loo_1nn_errors(X[idx], yy), yy))
    if len(vals) < 0.5 * N_HALF:
        raise Stop("fewer than half of the half-subsamples had 3 variants per class")
    return float(np.mean(vals)), len(vals)


def analyse(df, cols, seed_parts):
    rng = np.random.default_rng(seed_parts)
    y = df["label"].to_numpy(int)
    X = rank_features(df, cols)
    err = loo_1nn_errors(X, y)
    e_full = float(balanced(err, y))
    b_point = cover_hart(e_full)
    arrays = cluster_arrays(df["residue"].to_numpy())
    e_boot, b_boot, skipped = cluster_bootstrap(err, y, arrays, rng)
    e_half, n_half_used = half_error(X, y, arrays, rng)
    eps_star = float(np.percentile(b_boot, 2.5))
    sens = {}
    for eps in EPS_GRID:
        sens[str(eps)] = {
            "B_clean_point": noise_corrected(b_point, eps),
            "B_clean_lo95": noise_corrected(float(np.percentile(b_boot, 2.5)), eps),
            "B_clean_hi95": noise_corrected(float(np.percentile(b_boot, 97.5)), eps),
            "supported": bool(eps_star > eps),
        }
    gate_tripped = bool((e_half - e_full) >= HALF_GATE)
    if gate_tripped:
        verdict = "INCONCLUSIVE_FINITE_N"
    elif eps_star > EPS_REF:
        verdict = "SUPPORTED_AT_0.10"
    else:
        verdict = "NOT_SUPPORTED_AT_0.10"
    out = {
        "n": int(len(df)), "n_benign": int((y == 0).sum()), "n_deleterious": int((y == 1).sum()),
        "n_residues": int(len(arrays)),
        "e_balanced_1nn": e_full,
        "e_per_class": {"benign": float(err[y == 0].mean()), "deleterious": float(err[y == 1].mean())},
        "e_lo95": float(np.percentile(e_boot, 2.5)), "e_hi95": float(np.percentile(e_boot, 97.5)),
        "B_lb_point": b_point,
        "B_lb_lo95": eps_star, "B_lb_hi95": float(np.percentile(b_boot, 97.5)),
        "eps_star": eps_star,
        "boot_skipped": int(skipped),
        "e_half_mean": e_half, "e_half_n_used": int(n_half_used),
        "e_half_minus_full": float(e_half - e_full), "finite_n_gate_tripped": gate_tripped,
        "eps_sensitivity": sens,
        "verdict": verdict,
    }
    return out, err


def validate(df):
    if df is None or len(df) == 0:
        raise Stop("input has zero rows")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise Stop("input is missing columns: %s" % missing)
    df = df[REQUIRED].copy()
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise Stop("NaN or empty values in columns: %s" % bad)
    for c in ["residue", "label", "D", "sift_score", "cadd_phred_max", "am_pathogenicity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().any():
            raise Stop("non-numeric values in column %s" % c)
    df["label"] = df["label"].astype(int)
    if not set(df["label"].unique()) <= {0, 1}:
        raise Stop("label must be 0 or 1")
    df["gene"] = df["gene"].astype(str)
    unknown = sorted(set(df["gene"]) - set(GENES))
    if unknown:
        raise Stop("unexpected genes: %s" % unknown)
    for g in GENES:
        sub = df[df["gene"] == g]
        if len(sub) == 0:
            raise Stop("no rows for gene %s" % g)
        if sub["vkey"].duplicated().any():
            raise Stop("duplicate vkey within %s" % g)
        n0, n1 = int((sub["label"] == 0).sum()), int((sub["label"] == 1).sum())
        if min(n0, n1) < MIN_CLASS:
            raise Stop("%s has %d benign and %d deleterious; need at least %d per class" % (g, n0, n1, MIN_CLASS))
    return df.reset_index(drop=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_guard(script_path):
    d = os.path.dirname(os.path.abspath(script_path))
    name = os.path.basename(script_path)

    def g(args):
        return subprocess.run(["git"] + args, cwd=d, capture_output=True, text=True)

    if g(["ls-files", "--error-unmatch", name]).returncode != 0:
        raise Stop("script is not tracked by git; commit the header first")
    if g(["status", "--porcelain", "--", name]).stdout.strip():
        raise Stop("script has uncommitted changes; commit before the real run")
    return g(["log", "-1", "--format=%h %ci", "--", name]).stdout.strip()


def run_all(df):
    results, per_var = {}, []
    for gi, g in enumerate(GENES):
        sub = df[df["gene"] == g].reset_index(drop=True)
        results[g] = {}
        errs = {}
        for fi, (fs, cols) in enumerate(FEATSETS.items()):
            res, err = analyse(sub, cols, [SEED, gi, fi])
            results[g][fs] = res
            errs[fs] = err
        tab = sub[["gene", "vkey", "residue", "label"]].copy()
        tab["err_F4"] = errs["F4"]
        tab["err_F3"] = errs["F3"]
        per_var.append(tab)
    verdicts = [results[g]["F4"]["verdict"] for g in GENES]
    n_sup = sum(v == "SUPPORTED_AT_0.10" for v in verdicts)
    overall = {2: "BOTH_SUPPORTED", 1: "ONE_SUPPORTED", 0: "NEITHER_SUPPORTED"}[n_sup]
    return results, pd.concat(per_var, ignore_index=True), overall


def fixture(rng, n0, n1, mode, d=2.563):
    if mode == "separable":
        a = rng.uniform(0, 1, (n0, 4))
        b = rng.uniform(10, 11, (n1, 4))
        X = np.vstack([a, b])
    elif mode == "random":
        X = rng.uniform(0, 1, (n0 + n1, 4))
    elif mode == "gauss1d":
        z = np.concatenate([rng.normal(-d / 2, 1, n0), rng.normal(d / 2, 1, n1)])
        X = np.column_stack([z, z, z, z])
    else:
        raise ValueError(mode)
    y = np.array([0] * n0 + [1] * n1)
    if mode == "random":
        y = rng.permutation(y)
    df = pd.DataFrame({
        "gene": "BRCA1", "vkey": ["v%d" % i for i in range(len(y))],
        "residue": np.arange(len(y)), "label": y,
        "D": X[:, 0], "sift_score": -X[:, 1], "cadd_phred_max": X[:, 2], "am_pathogenicity": X[:, 3],
    })
    return df


def selftest():
    ok = []

    def check(name, cond, detail=""):
        if not cond:
            raise AssertionError("SELFTEST FAIL: %s %s" % (name, detail))
        ok.append(name)
        print("  pass: %s %s" % (name, detail))

    # T1 tie handling
    X = np.array([[0, 0], [0, 0], [0, 0], [5, 5]], float)
    y = np.array([0, 0, 1, 1])
    e = loo_1nn_errors(X, y)
    check("tie_vote", np.allclose(e, [0.5, 0.5, 1.0, 2.0 / 3.0]), str(np.round(e, 4)))
    # T2 duplicates with opposite labels give error 1
    Xd = np.repeat(np.arange(10, dtype=float), 2)[:, None] * np.ones((1, 2))
    yd = np.tile([0, 1], 10)
    check("duplicate_opposite", np.allclose(loo_1nn_errors(Xd, yd), 1.0))
    # T3 separable
    rng = np.random.default_rng(1)
    df = fixture(rng, 150, 150, "separable")
    res, _ = analyse(df, FEATSETS["F4"], [SEED, 0, 0])
    check("separable_zero_error", res["e_balanced_1nn"] == 0.0 and res["verdict"] == "NOT_SUPPORTED_AT_0.10",
          "e=%.3f eps_star=%.3f" % (res["e_balanced_1nn"], res["eps_star"]))
    # T4 random labels
    df = fixture(rng, 150, 150, "random")
    res, _ = analyse(df, FEATSETS["F4"], [SEED, 0, 0])
    check("random_labels_near_half", 0.40 < res["e_balanced_1nn"] < 0.60 and res["verdict"] == "SUPPORTED_AT_0.10",
          "e=%.3f eps_star=%.3f" % (res["e_balanced_1nn"], res["eps_star"]))
    # T5 known Bayes error 0.10: bound must be positive and must not exceed the truth by more than 0.02
    df = fixture(rng, 1000, 1000, "gauss1d")
    res, _ = analyse(df, FEATSETS["F4"], [SEED, 0, 0])
    check("gauss_bound_below_truth", 0.03 < res["B_lb_point"] <= 0.12,
          "B_lb=%.3f (true Bayes 0.10) e=%.3f" % (res["B_lb_point"], res["e_balanced_1nn"]))
    check("ci_contains_point", res["B_lb_lo95"] <= res["B_lb_point"] <= res["B_lb_hi95"])
    # T6 label flips raise the error
    df2 = df.copy()
    flip = rng.random(len(df2)) < 0.10
    df2.loc[flip, "label"] = 1 - df2.loc[flip, "label"]
    res2, _ = analyse(df2, FEATSETS["F4"], [SEED, 0, 0])
    check("flips_raise_error", res2["e_balanced_1nn"] > res["e_balanced_1nn"],
          "%.3f -> %.3f" % (res["e_balanced_1nn"], res2["e_balanced_1nn"]))
    # T7 noise algebra
    check("noise_algebra", abs(noise_corrected(0.28, 0.10) - 0.225) < 1e-12 and noise_corrected(0.05, 0.10) == 0.0)
    # T8 validation hard stops
    good = fixture(rng, 20, 20, "random")
    good2 = good.copy()
    good2["gene"] = "TP53"
    both = pd.concat([good, good2.assign(vkey=good2["vkey"] + "_t")], ignore_index=True)
    validate(both)
    bad_cases = {
        "zero_rows": both.iloc[0:0],
        "missing_col": both.drop(columns=["D"]),
        "nan": both.assign(D=np.where(np.arange(len(both)) == 3, np.nan, both["D"])),
        "bad_label": both.assign(label=np.where(np.arange(len(both)) == 3, 2, both["label"])),
        "unknown_gene": both.assign(gene="KRAS"),
        "dup_vkey": pd.concat([both, both.iloc[[0]]], ignore_index=True),
        "one_class": both.assign(label=np.where(both["gene"] == "TP53", 1, both["label"])),
    }
    for nm, frame in bad_cases.items():
        try:
            validate(frame)
        except Stop:
            check("stop_" + nm, True)
        else:
            check("stop_" + nm, False, "validate accepted a bad frame")
    # T9 full pipeline on planted data, nothing written
    before = set(os.listdir("."))
    results, per_var, overall = run_all(both)
    check("pipeline_runs", set(results) == set(GENES) and len(per_var) == len(both))
    check("selftest_writes_nothing", set(os.listdir(".")) == before)
    print("SELFTEST PASSED (%d checks)" % len(ok))


def real_run(args):
    script = os.path.abspath(__file__)
    commit = git_guard(script)
    if not os.path.exists(args.input):
        raise Stop("input file not found: %s" % args.input)
    df = validate(pd.read_csv(args.input, sep="\t", dtype={"vkey": str}))
    t0 = time.time()
    results, per_var, overall = run_all(df)
    meta = {
        "script": os.path.basename(script), "script_sha256": sha256_file(script), "script_commit": commit,
        "input": os.path.basename(args.input), "input_sha256": sha256_file(args.input),
        "input_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(args.input))),
        "seed": SEED, "n_boot": N_BOOT, "n_half": N_HALF, "eps_ref": EPS_REF, "eps_grid": list(EPS_GRID),
        "half_gate": HALF_GATE, "min_class": MIN_CLASS, "runtime_s": round(time.time() - t0, 1),
    }
    out_json = OUT_PREFIX + "_results.json"
    out_tsv = OUT_PREFIX + "_per_variant.tsv"
    with open(out_json, "w") as f:
        json.dump({"meta": meta, "overall_F4": overall, "results": results}, f, indent=2)
    per_var.to_csv(out_tsv, sep="\t", index=False)
    print("script_commit:", commit)
    print("script_sha256:", meta["script_sha256"])
    print("input_sha256:", meta["input_sha256"], "mtime:", meta["input_mtime"])
    for g in GENES:
        for fs in FEATSETS:
            r = results[g][fs]
            print("%-5s %s n=%d (benign %d / deleterious %d) e_b=%.4f [%.4f, %.4f] B_lb=%.4f eps_star=%.4f "
                  "e_half-e_full=%+.4f -> %s" % (g, fs, r["n"], r["n_benign"], r["n_deleterious"],
                                                 r["e_balanced_1nn"], r["e_lo95"], r["e_hi95"], r["B_lb_point"],
                                                 r["eps_star"], r["e_half_minus_full"], r["verdict"]))
    print("OVERALL_F4:", overall)
    print("FILES_WRITTEN:", out_json, out_tsv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prereg-committed", action="store_true")
    ap.add_argument("--input", default=INPUT_DEFAULT)
    args = ap.parse_args()
    try:
        if args.selftest:
            selftest()
        elif args.prereg_committed:
            real_run(args)
        else:
            raise Stop("pass --selftest or --prereg-committed")
    except Stop as e:
        print("STOP: %s. Nothing written." % e)
        sys.exit(2)


if __name__ == "__main__":
    main()