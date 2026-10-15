"""
m2m_vus_dmu_v1.py  --  PRE-REGISTRATION HEADER ONLY (written Day 84, before any VUS score is computed)

COMMIT THIS FILE (git diff --cached --stat must show it non-empty) BEFORE the analysis code is added.
PLAN-IMPACT (Rule 7): plan deliverable "apply the metric to the full ClinVar dataset" is narrowed to BRCA1 and TP53 only,
because D(mu) exists only for these genes (m2m_dmu_coverage_facts_v1.json). Approved by Edward, Day 84.
This analysis is headed to the manuscript, so it is pre-registered (R6).

QUESTION
  Where do ClinVar VUS in BRCA1 and TP53 fall on D(mu) relative to the concordant pathogenic and benign reference
  variants of the same gene, inside the covered window? Descriptive. This is not a classification of any VUS, and no
  individual VUS is called pathogenic or benign. Genes are never pooled. No reclassification-history analysis here (later file).

D(mu) DEFINITION (unchanged from the fourth-row analysis)
  DMU_LOGO: logistic regression on [s(q3), s(q4)], s(q) = ln(1 + 49q), fitted to the concordant benchmark labels of the OTHER gene's
  covered variants (BRCA1 scored with a TP53 fit, TP53 with a BRCA1 fit). Coverage: BRCA1 residues 4-97 and 1649-1855;
  TP53 residues 94-289. q3 and q4 come from data/variant_layer_features_v3_q2corrected.csv exactly as in
  m2m_dmu_fourth_row_v1.py: canonical-source missense rows (BRCA1_97, TP53_68b), one (q_3, q_4) per residue, joined to the
  key table on protein_start (per_position_q and prep are imported from that script, not rewritten).
  dmu_reweighted_scores_pooled_v1.csv and variant_layer_features_v2.csv are NOT used (no variant identifier in the former;
  different q2 version in the latter).

SETS
  VUS, BRCA1:  rows of brca1_variant_key_sift_cadd_am_v1.tsv with clinvar_tier == 'Uncertain significance' (428 rows,
               Day 84 value_counts, including non-missense), join_status in {joined, single_aa_not_in_AM}.
               'Conflicting classifications of pathogenicity' and 'not provided' are NOT VUS and are excluded.
               The key table's function_class (272 benign, 73 deleterious, 83 intermediate among these 428) is NOT used to place VUS.
  VUS, TP53:   rows of tp53_variant_key_sift_cadd_am_v1.tsv with clinvar_tier == 'Uncertain significance' (623 rows, Day 84
               value_counts; tier_group is 'ambiguous' for these and is not used), join_status in {joined, single_aa_not_in_AM}.
               Cross-check only: the layer table has 601 canonical TP53 rows with function_class == 'VUS'.
               [Pinned Day 84 after reading the TP53 key's tier strings; no VUS score had been computed.]
  Scope:       single-residue missense, inside the D(mu) coverage window, q_3 and q_4 non-null.
  Reference:   the concordant labelled covered variants of the fourth-row primary analysis (BRCA1 198 positive, 88 negative;
               TP53 195 positive, 16 negative), scored with the same DMU_LOGO.

STEP 0 (COUNTS ONLY, no score opened; run as: python m2m_vus_dmu_v1.py --step0): per gene print VUS total, single-residue missense, inside the window, q_3 and q_4 non-null.
  The 601 TP53 VUS versus the 324 VUS rows in dmu_reweighted_scores_pooled_v1.csv is an unresolved gap; STEP 0 must account for it.
  REPRODUCTION CHECK: recompute DMU_LOGO on the reference sets and confirm AUC 0.7051 (BRCA1) and 0.7309 (TP53) within 1e-4
  (source: m2m_dmu_fourth_row_v1_results.json). Hard stop if not reproduced; VUS are scored only after this passes.

STATISTIC (per gene)
  A_path = P(D_VUS > D_pathogenic) + 0.5 P(tie)    A_ben = P(D_VUS > D_benign) + 0.5 P(tie)    (Mann-Whitney AUC form)
  95% percentile CI from a CLUSTER bootstrap: residue positions resampled with replacement within each of the three groups
  (VUS, pathogenic, benign) separately, carrying every variant at a sampled position (D(mu) is per residue, so variants at
  one position share a score). B = 2000, seed 84. Sensitivity: the same with variant rows as the unit.

RESULT RULE (fixed here, per gene, applied once)
  NEAR_PATHOGENIC : CI(A_path) contains 0.5 AND CI(A_ben) lower bound > 0.5
  NEAR_BENIGN     : CI(A_ben) contains 0.5 AND CI(A_path) upper bound < 0.5
  INTERMEDIATE    : CI(A_ben) lower bound > 0.5 AND CI(A_path) upper bound < 0.5
  UNPLACED        : both CIs contain 0.5
  OTHER           : any other pattern; reported as it falls, with both CIs
  No multiple-testing correction; two genes, descriptive. D(mu) discriminated only modestly on the labelled variants
  (AUC 0.7051 BRCA1, 0.7309 TP53; m2m_dmu_fourth_row_v1_results.json), so a placement is a statement about distance profile,
  not about pathogenicity. TP53 has 16 reference benign variants, so a TP53 UNPLACED result is reported as underpowered
  and is not read as evidence about the VUS.

NOT DONE HERE: any comparison with SIFT, CADD or AlphaMissense on VUS; reclassification history; any per-variant call.

OUTPUTS (when implemented): m2m_vus_dmu_v1_results.json (provenance, script SHA-256, counts, A_path, A_ben, CIs, verdict per gene),
  m2m_vus_dmu_v1_table.tsv.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_benchmark_auc_v1 import auc, IN_SCOPE, sha256
    from m2m_dmu_fourth_row_v1 import per_position_q, prep, s
except ImportError:
    print("HARD STOP: run from the folder containing m2m_benchmark_auc_v1.py and m2m_dmu_fourth_row_v1.py")
    sys.exit(1)
from sklearn.linear_model import LogisticRegression

B = 2000
SEED = 84
VUS_TIER = "Uncertain significance"
SOURCES = {"BRCA1": "BRCA1_97", "TP53": "TP53_68b"}
WINDOW = {"BRCA1": [(4, 97), (1649, 1855)], "TP53": [(94, 289)]}
EXPECTED_AUC = {"BRCA1": 0.7051, "TP53": 0.7309}
TOOLCOLS = ["sift_score", "cadd_phred_max", "am_pathogenicity"]


def stop(msg):
    print("\nHARD STOP: " + msg)
    sys.exit(1)


def in_window(gene, pos):
    return any(lo <= pos <= hi for lo, hi in WINDOW[gene])


def vus_frame(gene, key_path, layer_canon):
    k = pd.read_csv(key_path, sep="\t")
    k = k[k["clinvar_tier"] == VUS_TIER]
    c = {"tier_rows": len(k), "in_scope": int(k["join_status"].isin(IN_SCOPE).sum())}
    k = k[k["join_status"].isin(IN_SCOPE) & k["protein_start"].notna()].copy()
    k["pos"] = k["protein_start"].round().astype(int)
    k = k.join(per_position_q(layer_canon, gene, SOURCES[gene]), on="pos")
    k = k[k["q_3"].notna() & k["q_4"].notna()].copy()
    k["s3"], k["s4"] = s(k["q_3"]), s(k["q_4"])
    c["covered"] = len(k)
    c["distinct_positions"] = int(k["pos"].nunique())
    outside = [int(p) for p in k["pos"].unique() if not in_window(gene, int(p))]
    if outside:
        stop(f"{gene}: VUS positions outside the pre-registered window: {outside[:10]}")
    return k, c


def groups(df):
    g = df.groupby("pos")["D"]
    return g.first().to_numpy(), g.size().to_numpy()


def a_stat(d_vus, d_ref):
    y = np.concatenate([np.ones(len(d_vus)), np.zeros(len(d_ref))]).astype(int)
    return auc(y, np.concatenate([d_vus, d_ref]))


def boot(vus, path, ben, unit, rng):
    out_p, out_b = [], []
    if unit == "cluster":
        G = [groups(x) for x in (vus, path, ben)]
    else:
        G = [(x["D"].to_numpy(), np.ones(len(x), dtype=int)) for x in (vus, path, ben)]
    for _ in range(B):
        draw = []
        for d, n in G:
            i = rng.integers(0, len(d), len(d))
            draw.append(np.repeat(d[i], n[i]))
        out_p.append(a_stat(draw[0], draw[1]))
        out_b.append(a_stat(draw[0], draw[2]))
    return np.percentile(out_p, [2.5, 97.5]), np.percentile(out_b, [2.5, 97.5])


def verdict(ci_p, ci_b):
    p_has = ci_p[0] <= 0.5 <= ci_p[1]
    b_has = ci_b[0] <= 0.5 <= ci_b[1]
    if p_has and b_has:
        return "UNPLACED"
    if p_has and ci_b[0] > 0.5:
        return "NEAR_PATHOGENIC"
    if b_has and ci_p[1] < 0.5:
        return "NEAR_BENIGN"
    if ci_b[0] > 0.5 and ci_p[1] < 0.5:
        return "INTERMEDIATE"
    return "OTHER"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=".")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--layer", default="data/variant_layer_features_v3_q2corrected.csv")
    ap.add_argument("--step0", action="store_true", help="counts and reproduction check only; no VUS scored")
    ap.add_argument("--prereg-committed", action="store_true")
    a = ap.parse_args()
    if not a.step0 and not a.prereg_committed:
        stop("full run needs --prereg-committed (commit this file first); use --step0 for counts only")
    if not os.path.exists(a.layer):
        stop(f"missing {a.layer}")
    layer = pd.read_csv(a.layer)
    layer.columns = [c.strip() for c in layer.columns]
    canon = layer[layer["is_canonical_source"].astype(str) == "True"]
    keys = {g: os.path.join(a.indir, f"{g.lower()}_variant_key_sift_cadd_am_v1.tsv") for g in SOURCES}

    ref_fit = {g: prep(g, keys[g], canon, SOURCES[g], False, None) for g in SOURCES}
    vus, counts = {}, {}
    print("\nSTEP 0 counts (no VUS score opened):")
    for g in SOURCES:
        vus[g], counts[g] = vus_frame(g, keys[g], canon)
        print(f"  {g}: {counts[g]}")
    if "function_class" in layer.columns:
        t = layer[(layer["gene"] == "TP53") & (layer["is_canonical_source"].astype(str) == "True")
                  & (layer["function_class"] == "VUS")]
        print(f"  cross-check: canonical TP53 layer rows with function_class == 'VUS': {len(t)} "
              f"(key table tier rows: {counts['TP53']['tier_rows']})")

    ref, models, repro = {}, {}, {}
    for g, other in (("BRCA1", "TP53"), ("TP53", "BRCA1")):
        o = ref_fit[other]
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        models[g] = clf
        r = ref_fit[g].dropna(subset=TOOLCOLS).copy()
        r["D"] = clf.decision_function(r[["s3", "s4"]])
        ref[g] = r
        y = r["label"].astype(int).to_numpy()
        got = auc(y, r["D"].to_numpy())
        ok = abs(got - EXPECTED_AUC[g]) <= 1e-4
        repro[g] = dict(expected=EXPECTED_AUC[g], got=got, n=len(r), n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), ok=ok)
        print(f"  REPRODUCTION {g}: AUC {got:.4f} vs {EXPECTED_AUC[g]:.4f}, n={len(r)} "
              f"pos={int(y.sum())} neg={int(len(y) - y.sum())} -> {'PASS' if ok else 'FAIL'}")
    if not all(v["ok"] for v in repro.values()):
        stop("DMU_LOGO did not reproduce the fourth-row AUC; VUS not scored")
    if a.step0:
        print("\nSTEP 0 done. Paste this output. No VUS was scored.")
        return

    results, rows = {}, []
    for g in SOURCES:
        v = vus[g].copy()
        v["D"] = models[g].decision_function(v[["s3", "s4"]])
        r = ref[g]
        path, ben = r[r["label"] == 1], r[r["label"] == 0]
        a_p, a_b = a_stat(v["D"].to_numpy(), path["D"].to_numpy()), a_stat(v["D"].to_numpy(), ben["D"].to_numpy())
        res = dict(n_vus=len(v), n_vus_positions=int(v["pos"].nunique()), n_path=len(path), n_ben=len(ben),
                   A_path=a_p, A_ben=a_b)
        for unit in ("cluster", "row"):
            cp, cb = boot(v, path, ben, unit, np.random.default_rng(SEED))
            res[unit] = dict(A_path_ci=[float(cp[0]), float(cp[1])], A_ben_ci=[float(cb[0]), float(cb[1])],
                             verdict=verdict(cp, cb))
            rows.append(dict(gene=g, unit=unit, n_vus=len(v), n_path=len(path), n_ben=len(ben), A_path=a_p,
                             A_path_lo=cp[0], A_path_hi=cp[1], A_ben=a_b, A_ben_lo=cb[0], A_ben_hi=cb[1],
                             verdict=res[unit]["verdict"]))
            print(f"{g} [{unit}] n_vus={len(v)} A_path={a_p:.4f} [{cp[0]:.4f}, {cp[1]:.4f}]  "
                  f"A_ben={a_b:.4f} [{cb[0]:.4f}, {cb[1]:.4f}]  VERDICT={res[unit]['verdict']}")
        results[g] = res
    me = os.path.abspath(__file__)
    prov = dict(script=me, script_sha256=sha256(me), seed=SEED, B=B, layer=dict(path=os.path.abspath(a.layer), sha256=sha256(a.layer)),
                keys={g: dict(path=os.path.abspath(p), sha256=sha256(p)) for g, p in keys.items()})
    with open(os.path.join(a.outdir, "m2m_vus_dmu_v1_results.json"), "w") as f:
        json.dump(dict(provenance=prov, counts=counts, reproduction=repro, results=results), f, indent=2, default=float)
    pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "m2m_vus_dmu_v1_table.tsv"), sep="\t", index=False)
    print("\nPrimary verdict is the CLUSTER row per gene (header). Row-level is sensitivity only.")
    print(f"script_sha256 {prov['script_sha256']}\nwrote m2m_vus_dmu_v1_results.json, m2m_vus_dmu_v1_table.tsv")


if __name__ == "__main__":
    main()