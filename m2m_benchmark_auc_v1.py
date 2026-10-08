"""
m2m_benchmark_auc_v1.py  --  PRE-REGISTRATION (written Day 78, before scores opened)

COMMIT THIS FILE BEFORE ITS FIRST REAL RUN. The script refuses to run on real scores
unless you pass --prereg-committed. Edit decisions A/B/C below first, then commit.

PRIMARY METRIC
  ROC AUC, computed separately for BRCA1 and TP53 (never pooled; AUCs are not compared
  across genes because the TP53 function classes are tertile-based and BRCA1's are not).
  POSITIVE CLASS: deleterious.  NEGATIVE CLASS: benign.

LABELS  [DECISION A -- set to recommendation; edit before commit]
  Concordance sets are derived from the columns of the joined key tables:
    BRCA1: label 1 = function_class == 'deleterious' AND clinvar_tier in
                     {Pathogenic, Likely pathogenic, Pathogenic/Likely pathogenic}
           label 0 = function_class == 'benign' AND clinvar_tier in
                     {Benign, Likely benign, Benign/Likely benign}
    TP53:  label 1 = function_class == 'deleterious_like' AND tier_group == 'pathogenic_like'
           label 0 = function_class == 'benign_like'     AND tier_group == 'benign_like'
  Everything else (intermediate function, VUS, conflicting, no ClinVar, discordant) is
  excluded. If these counts do not match your locked concordance files, STOP and tell me:
  the locked files take precedence and the labels here must be replaced before the
  header is committed.

SCOPE
  Missense only: single-residue missense rows (join_status in {joined,
  single_aa_not_in_AM}). Multi-residue missense and non-missense rows are excluded.

TOOLS AND ORIENTATION (higher score = more deleterious after orientation)
  SIFT           = -sift_score                     (SIFT is lower-is-worse, so negated)
  CADD           = cadd_phred_max                  [DECISION B: PHRED, max per substitution]
  AlphaMissense  = am_pathogenicity
  Sensitivity: CADD with cadd_phred_mean in place of cadd_phred_max (common set only).
  No sign flipping: if any AUC < 0.5 the script prints SIGN WARNING and does nothing else.

DENOMINATOR  [DECISION C]
  PRIMARY: common set = labelled missense variants with a score from ALL three tools.
  SECONDARY: each tool on its own full coverage (labelled missense with a non-null score
  from that tool).  n, n_pos, n_neg and n distinct substitutions reported for every row.

UNCERTAINTY
  Stratified bootstrap (positives and negatives resampled separately), B = 2000,
  seed = 78, percentile 95% CI. AUC differences (AM-CADD, AM-SIFT, CADD-SIFT) use the
  same resamples for each tool (paired) on the common set.
  Resampling unit is the variant row. Rows that share an amino-acid substitution share
  tool scores, so effective n is lower than n; n distinct substitutions is printed.

NO PASS/FAIL CRITERION. Descriptive benchmark.

LIMITATION TO STATE IN THE PAPER
  Labels combine ClinVar tiers with assay classes; some predictors' training data overlap
  with ClinVar (circularity types 1 and 2, Grimm 2015). Not corrected here.

OUTPUTS
  m2m_benchmark_auc_v1_results.json   provenance + all numbers
  m2m_benchmark_auc_v1_table.tsv      one row per gene x analysis x tool / difference
  (self-test writes *_selftest files and uses random noise in place of scores)
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 78
B = 2000

BRCA1_PATH = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BRCA1_BEN = {"Benign", "Likely benign", "Benign/Likely benign"}

TOOLS = {  # name: (column, orientation sign)
    "SIFT": ("sift_score", -1.0),
    "CADD": ("cadd_phred_max", 1.0),
    "AlphaMissense": ("am_pathogenicity", 1.0),
}
SENS_COL = "cadd_phred_mean"
IN_SCOPE = {"joined", "single_aa_not_in_AM"}
DIFFS = [("AlphaMissense", "CADD"), ("AlphaMissense", "SIFT"), ("CADD", "SIFT")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def make_labels(df, gene):
    lab = pd.Series(np.nan, index=df.index)
    if gene == "BRCA1":
        lab[(df["function_class"] == "deleterious") & df["clinvar_tier"].isin(BRCA1_PATH)] = 1
        lab[(df["function_class"] == "benign") & df["clinvar_tier"].isin(BRCA1_BEN)] = 0
    else:
        lab[(df["function_class"] == "deleterious_like") & (df["tier_group"] == "pathogenic_like")] = 1
        lab[(df["function_class"] == "benign_like") & (df["tier_group"] == "benign_like")] = 0
    return lab


def substitution_id(df):
    return df["amino_acids"].str.split("/").str[0] + df["protein_start"].astype(int).astype(str) \
        + df["amino_acids"].str.split("/").str[1]


def boot_indices(y, rng):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            for _ in range(B)]


def ci(vals):
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_gene(gene, df, selftest, rng_noise):
    rows = []
    d = df[df["join_status"].isin(IN_SCOPE)].copy()
    d["label"] = make_labels(d, gene)
    d = d[d["label"].notna()].copy()
    d["substitution"] = substitution_id(d)
    print("-" * 72)
    print(f"{gene}: labelled missense (concordant) rows = {len(d)}  "
          f"pos={int((d.label == 1).sum())}  neg={int((d.label == 0).sum())}  "
          f"distinct substitutions={d.substitution.nunique()}")

    cols = {t: c for t, (c, _) in TOOLS.items()}
    if selftest:
        for c in list(cols.values()) + [SENS_COL]:  # noise replaces values, missingness kept
            d[c] = np.where(d[c].notna(), rng_noise.normal(size=len(d)).round(3), np.nan)
    for t, c in cols.items():
        print(f"  non-null {t:14s}: {int(d[c].notna().sum())}")

    rng = np.random.default_rng(SEED)
    out_rows = []

    def analysis(name, sub, tool_cols, diff_pairs=True):
        y = sub["label"].to_numpy().astype(int)
        n, npos = len(sub), int(y.sum())
        nneg = n - npos
        if npos < 2 or nneg < 2:
            print(f"  [{name}] skipped: n_pos={npos}, n_neg={nneg}")
            return
        idx = boot_indices(y, rng)
        nd = int(sub["substitution"].nunique())
        point, boots = {}, {}
        for tname, (col, sign) in tool_cols.items():
            s = sign * sub[col].to_numpy().astype(float)
            point[tname] = auc(y, s)
            boots[tname] = np.array([auc(y[i], s[i]) for i in idx])
            lo, hi = ci(boots[tname])
            warn = "SIGN WARNING" if point[tname] < 0.5 else ""
            print(f"  [{name}] {tname:22s} n={n} pos={npos} neg={nneg} "
                  f"AUC={point[tname]:.4f} [{lo:.4f}, {hi:.4f}] {warn}")
            out_rows.append(dict(gene=gene, analysis=name, tool=tname, n=n, n_pos=npos,
                                 n_neg=nneg, n_distinct_substitutions=nd,
                                 value=point[tname], ci_lo=lo, ci_hi=hi, sign_warning=warn))
        if diff_pairs:
            for a, b in DIFFS:
                if a in point and b in point:
                    dp = point[a] - point[b]
                    db = boots[a] - boots[b]
                    lo, hi = ci(db)
                    print(f"  [{name}] diff {a}-{b}: {dp:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                    out_rows.append(dict(gene=gene, analysis=name, tool=f"{a}-{b}", n=n,
                                         n_pos=npos, n_neg=nneg, n_distinct_substitutions=nd,
                                         value=dp, ci_lo=lo, ci_hi=hi, sign_warning=""))

    # PRIMARY: common set
    common = d.dropna(subset=list(cols.values()))
    analysis("primary_common", common, TOOLS)
    # SENSITIVITY: CADD mean on common set (AUC only)
    sens_tools = {"CADD_phred_mean": (SENS_COL, 1.0)}
    analysis("sensitivity_cadd_mean_common", common.dropna(subset=[SENS_COL]), sens_tools,
             diff_pairs=False)
    # SECONDARY: each tool on own coverage
    for tname, (col, sign) in TOOLS.items():
        analysis(f"secondary_full_{tname}", d.dropna(subset=[col]), {tname: (col, sign)},
                 diff_pairs=False)
    return out_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indir", default=".")
    p.add_argument("--outdir", default=".")
    p.add_argument("--prereg-committed", action="store_true",
                   help="confirm the header of this script was committed before this run")
    p.add_argument("--selftest", action="store_true",
                   help="replace all tool scores with random noise to test the code path")
    a = p.parse_args()
    if not a.selftest and not a.prereg_committed:
        print("REFUSING TO RUN on real scores: commit this script's header first, then "
              "re-run with --prereg-committed.")
        sys.exit(1)

    inputs = {g: os.path.join(a.indir, f"{g.lower()}_variant_key_sift_cadd_am_v1.tsv")
              for g in ("BRCA1", "TP53")}
    for g, pth in inputs.items():
        if not os.path.exists(pth):
            print(f"HARD STOP: missing {pth}")
            sys.exit(1)

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"m2m_benchmark_auc_v1  {stamp}  selftest={a.selftest}")
    if a.selftest:
        print("SELFTEST: scores replaced by random noise. Results are meaningless.")
    rng_noise = np.random.default_rng(1)
    all_rows = []
    for g, pth in inputs.items():
        df = pd.read_csv(pth, sep="\t")
        all_rows += run_gene(g, df, a.selftest, rng_noise)

    suffix = "_selftest" if a.selftest else ""
    table = pd.DataFrame(all_rows)
    tpath = os.path.join(a.outdir, f"m2m_benchmark_auc_v1_table{suffix}.tsv")
    table.to_csv(tpath, sep="\t", index=False)
    prov = {
        "timestamp": stamp, "selftest": a.selftest, "seed": SEED, "bootstrap_B": B,
        "script": os.path.abspath(__file__), "script_sha256": sha256(os.path.abspath(__file__)),
        "inputs": {g: {"path": os.path.abspath(pth), "sha256": sha256(pth)}
                   for g, pth in inputs.items()},
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    jpath = os.path.join(a.outdir, f"m2m_benchmark_auc_v1_results{suffix}.json")
    with open(jpath, "w") as f:
        json.dump({"provenance": prov, "rows": all_rows}, f, indent=2)
    print("-" * 72)
    print(f"wrote {tpath}")
    print(f"wrote {jpath}")
    print(f"script_sha256 {prov['script_sha256']}")


if __name__ == "__main__":
    main()