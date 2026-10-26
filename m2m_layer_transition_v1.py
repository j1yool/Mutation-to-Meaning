"""
m2m_layer_transition_v1.py - PRE-REGISTRATION (Day 93, R6; results headed to the M2M manuscript)

Plan item: layer-transition analysis (Plan Days 121-150), pulled forward. Layer narrowing to q_3 and q_4 approved Day 87.
Header and code are committed together before any run; no data file is opened before that commit.

Question: in the canonical MAVE sets, does layer 4 (q_4) carry function signal beyond layer 3 (q_3)?

Data: data/variant_layer_features_v3_q2corrected.csv. Rows: source_file BRCA1_97 (BRCA1) and TP53_68b (TP53),
is_canonical_source True, consequence contains 'missense'.
Reproduction gate (hard stop): rows per source_file BRCA1_97 3893, TP53_68b 8274, clinvar_tp53_vus_raw 601.
Labels: function_class benign (0) vs deleterious (1); intermediate excluded from AUC, counted in coverage.
Covered set: labeled rows with q_3, q_4 and position all non-missing, per gene.

Primary metrics, per gene: AUC_q3, AUC_q4 (higher q = more damaging; orientation NOT flipped) and the paired
difference dAUC = AUC_q4 - AUC_q3 on the same rows.
Uncertainty: position-cluster bootstrap, B=2000, seed 93, 95% percentile CIs (positions resampled with replacement).
Verdict per gene: Q4_ADDS if dAUC CI lower bound > 0; Q4_REMOVES if upper bound < 0; else NO_DIFFERENCE. No margin.
Descriptive only (no test): coverage counts per gene x function_class; Spearman(q_3, q_4) in the covered set;
distinct values of q_1 and q_2 among missense rows (constant layers are reported, not scored).
Not assessable: layers 5 and 6 are absent from the file, so protein->pathway and pathway->phenotype are not tested.
Scope: canonical MAVE variants only; no ClinVar VUS rows; no tool benchmark.
Outputs: m2m_layer_transition_v1_table.tsv, _results.json, _fig.png, _fig.pdf.
"""
import sys, json, hashlib, subprocess, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
FEAT = HERE / "data" / "variant_layer_features_v3_q2corrected.csv"
STEM = "m2m_layer_transition_v1"
B, SEED = 2000, 93
CANON = {"BRCA1": "BRCA1_97", "TP53": "TP53_68b"}
EXPECT = {"BRCA1_97": 3893, "TP53_68b": 8274, "clinvar_tp53_vus_raw": 601}
NEED = ["variant_id", "gene", "is_canonical_source", "source_file", "consequence", "position",
        "function_class", "q_1", "q_2", "q_3", "q_4"]


def stop(msg):
    print("HARD STOP:", msg)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def header_guard():
    name = Path(__file__).name
    r = subprocess.run(["git", "log", "--reverse", "--format=COMMIT %H %cI", "--numstat", "--", name],
                       cwd=HERE, capture_output=True, text=True)
    ls = [l for l in r.stdout.splitlines() if l.strip()]
    if len(ls) < 2 or not ls[0].startswith("COMMIT"):
        stop("script has no commit with numstat; commit it before the real run")
    ins = ls[1].split("\t")[0]
    if not ins.isdigit() or int(ins) == 0:
        stop("first commit of this script has 0 insertions")
    st = subprocess.run(["git", "status", "--porcelain", "--", name], cwd=HERE,
                        capture_output=True, text=True).stdout.strip()
    if st:
        stop("script differs from its committed version: " + st)
    print("commit guard PASS:", ls[0][7:], "insertions", ins)
    return ls[0][7:]


def boot(d, B, seed):
    parts = {p: (g["y"].to_numpy(), g["q_3"].to_numpy(), g["q_4"].to_numpy()) for p, g in d.groupby("position")}
    keys = list(parts)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        y = np.concatenate([parts[keys[i]][0] for i in pick])
        if y.min() == y.max():
            continue
        s3 = np.concatenate([parts[keys[i]][1] for i in pick])
        s4 = np.concatenate([parts[keys[i]][2] for i in pick])
        a3, a4 = roc_auc_score(y, s3), roc_auc_score(y, s4)
        out.append((a3, a4, a4 - a3))
    return np.array(out)


def summarize(d, B, seed):
    a3 = roc_auc_score(d["y"], d["q_3"])
    a4 = roc_auc_score(d["y"], d["q_4"])
    bt = boot(d, B, seed)
    ci = lambda k: [float(x) for x in np.percentile(bt[:, k], [2.5, 97.5])]
    dci = ci(2)
    verdict = "NO_DIFFERENCE"
    if dci[0] > 0:
        verdict = "Q4_ADDS"
    elif dci[1] < 0:
        verdict = "Q4_REMOVES"
    return {"auc_q3": float(a3), "auc_q3_ci": ci(0), "auc_q4": float(a4), "auc_q4_ci": ci(1),
            "dauc": float(a4 - a3), "dauc_ci": dci, "verdict": verdict, "n_boot_valid": int(len(bt))}


def selftest():
    assert abs(roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) - 0.75) < 1e-12
    rng = np.random.default_rng(1)
    pos = np.repeat(np.arange(60), 6)
    y = rng.integers(0, 2, pos.size)
    d = pd.DataFrame({"position": pos, "y": y, "q_3": y * 1.0 + rng.normal(0, 1, y.size),
                      "q_4": rng.normal(0, 1, y.size)})
    r = summarize(d, 300, 7)
    assert r["auc_q3"] > 0.65 and abs(r["auc_q4"] - 0.5) < 0.12, r
    assert r["verdict"] == "Q4_REMOVES", r
    r2 = summarize(d.assign(q_4=d["q_3"]), 300, 7)
    assert r2["dauc"] == 0 and r2["verdict"] == "NO_DIFFERENCE", r2
    print("selftest PASS")


def main():
    commit = header_guard()
    selftest()
    if not FEAT.exists():
        stop("missing " + str(FEAT))
    df = pd.read_csv(FEAT, low_memory=False)
    miss = [c for c in NEED if c not in df.columns]
    if miss:
        stop("missing columns " + str(miss))
    cnt = df["source_file"].value_counts().to_dict()
    for k, v in EXPECT.items():
        if cnt.get(k) != v:
            stop(f"row-count gate {k}: {cnt.get(k)} != {v}")
    print("row-count gate PASS:", {k: cnt[k] for k in EXPECT})
    df["canon"] = df["is_canonical_source"].astype(str).str.lower().eq("true")
    sub = df[df["source_file"].isin(CANON.values())]
    print("function_class (canonical sources):", sub["function_class"].astype(str).str.lower().value_counts().to_dict())
    print("consequence (top 10):", sub["consequence"].astype(str).str.lower().value_counts().head(10).to_dict())
    rows, res = [], {}
    for gene, src in CANON.items():
        d = df[(df["source_file"] == src) & df["canon"]].copy()
        print(gene, src, "canonical rows:", len(d))
        d["fc"] = d["function_class"].astype(str).str.lower()
        d = d[d["consequence"].astype(str).str.lower().str.contains("missense")].copy()
        if d.empty:
            stop(gene + ": no missense rows")
        for c in ("q_1", "q_2", "q_3", "q_4", "position"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        res[gene] = {"n_missense": int(len(d)), "q1_distinct": int(d["q_1"].nunique()),
                     "q2_distinct": int(d["q_2"].nunique())}
        for fc, g in d.groupby("fc"):
            rows.append({"gene": gene, "function_class": fc, "n_missense": int(len(g)),
                         "n_q3": int(g["q_3"].notna().sum()), "n_q4": int(g["q_4"].notna().sum()),
                         "n_covered": int(g[["q_3", "q_4", "position"]].notna().all(axis=1).sum())})
        cov = d.dropna(subset=["q_3", "q_4", "position"])
        lab = cov[cov["fc"].isin(["benign", "deleterious"])].copy()
        lab["y"] = (lab["fc"] == "deleterious").astype(int)
        if lab["y"].nunique() < 2:
            stop(gene + ": one label class in covered set")
        r = summarize(lab, B, SEED)
        r.update({"n": int(len(lab)), "n_deleterious": int(lab["y"].sum()),
                  "n_positions": int(lab["position"].nunique()),
                  "spearman_q3_q4": float(spearmanr(lab["q_3"], lab["q_4"])[0]),
                  "position_min": float(lab["position"].min()), "position_max": float(lab["position"].max())})
        res[gene].update(r)
        print(gene, json.dumps(res[gene]))
    meta = {"script_sha256": sha(__file__), "feature_file_sha256": sha(FEAT), "header_commit": commit,
            "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "B": B, "seed": SEED}
    (HERE / (STEM + "_results.json")).write_text(json.dumps({"meta": meta, "genes": res}, indent=2))
    pd.DataFrame(rows).to_csv(HERE / (STEM + "_table.tsv"), sep="\t", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, gene in enumerate(CANON):
        r = res[gene]
        for j, k in enumerate(("q3", "q4")):
            lo, hi = r["auc_" + k + "_ci"]
            a = r["auc_" + k]
            ax.errorbar(i + (j - 0.5) * 0.3, a, yerr=[[a - lo], [hi - a]], fmt="o", capsize=4,
                        color=("C0", "C1")[j], label=("q_3", "q_4")[j] if i == 0 else None)
    ax.axhline(0.5, ls=":", c="gray")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"BRCA1 (n={res['BRCA1']['n']})", f"TP53 (n={res['TP53']['n']})"])
    ax.set_ylabel("AUC, deleterious vs benign")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / (STEM + "_fig.png"), dpi=200)
    fig.savefig(HERE / (STEM + "_fig.pdf"))
    for g in CANON:
        print("VERDICT", g, res[g]["verdict"], round(res[g]["dauc"], 4), res[g]["dauc_ci"])
    print("OUTPUTS written:", STEM + "_table.tsv, _results.json, _fig.png, _fig.pdf")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()