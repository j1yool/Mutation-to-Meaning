"""
m2m_vus_fig_v1.py - Day 93. Figure for open item 22: D(mu) of benign reference variants, VUS and pathogenic
reference variants, BRCA1 and TP53. NO NEW TEST. Exploratory display of the pre-registered m2m_vus_dmu_v1 analysis.
Pipeline functions are imported from m2m_vus_dmu_v1.py, m2m_dmu_fourth_row_v1.py and m2m_benchmark_auc_v1.py.
Hard stops: reference AUC reproduces 0.7051 / 0.7309 (1e-4); covered VUS counts 355 / 334; A_path and A_ben
recomputed equal m2m_vus_dmu_v1_results.json (1e-9). Higher D = more pathogenic-like.
Outputs: m2m_vus_fig_v1.png, m2m_vus_fig_v1.pdf, m2m_vus_fig_v1_values.tsv
"""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_vus_dmu_v1 import vus_frame, TOOLCOLS, SOURCES, EXPECTED_AUC, a_stat
    from m2m_benchmark_auc_v1 import auc
    from m2m_dmu_fourth_row_v1 import prep
except ImportError as e:
    print("HARD STOP: run from the folder containing the three m2m scripts:", e)
    sys.exit(1)
from sklearn.linear_model import LogisticRegression

LAYER = "data/variant_layer_features_v3_q2corrected.csv"
RES = "m2m_vus_dmu_v1_results.json"
EXPECT_COVERED = {"BRCA1": 355, "TP53": 334}


def stop(msg):
    print("HARD STOP:", msg)
    sys.exit(1)


def main():
    for p in (LAYER, RES):
        if not os.path.exists(p):
            stop("missing " + p)
    J = json.load(open(RES))["results"]
    layer = pd.read_csv(LAYER)
    layer.columns = [c.strip() for c in layer.columns]
    canon = layer[layer["is_canonical_source"].astype(str) == "True"]
    keys = {g: os.path.join(".", f"{g.lower()}_variant_key_sift_cadd_am_v1.tsv") for g in SOURCES}
    ref_fit = {g: prep(g, keys[g], canon, SOURCES[g], False, None) for g in SOURCES}
    data, rows = {}, []
    for g, other in (("BRCA1", "TP53"), ("TP53", "BRCA1")):
        o = ref_fit[other]
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        r = ref_fit[g].dropna(subset=TOOLCOLS).copy()
        r["D"] = clf.decision_function(r[["s3", "s4"]])
        got = auc(r["label"].astype(int).to_numpy(), r["D"].to_numpy())
        if abs(got - EXPECTED_AUC[g]) > 1e-4:
            stop(f"{g}: reference AUC {got:.4f}")
        v, c = vus_frame(g, keys[g], canon)
        if len(v) != EXPECT_COVERED[g]:
            stop(f"{g}: covered VUS {len(v)} != {EXPECT_COVERED[g]}")
        v = v.copy()
        v["D"] = clf.decision_function(v[["s3", "s4"]])
        path, ben = r[r["label"] == 1], r[r["label"] == 0]
        ap, ab = a_stat(v["D"].to_numpy(), path["D"].to_numpy()), a_stat(v["D"].to_numpy(), ben["D"].to_numpy())
        if abs(ap - J[g]["A_path"]) > 1e-9 or abs(ab - J[g]["A_ben"]) > 1e-9:
            stop(f"{g}: A_path/A_ben {ap:.6f}/{ab:.6f} differ from the results JSON")
        print(f"{g}: gates PASS (AUC {got:.4f}; A_path {ap:.4f}; A_ben {ab:.4f}; n VUS {len(v)}, path {len(path)}, ben {len(ben)})")
        data[g] = {"benign": ben["D"].to_numpy(), "vus": v["D"].to_numpy(), "path": path["D"].to_numpy()}
        for name, df, col in (("benign", ben, "protein_start"), ("vus", v, "pos"), ("path", path, "protein_start")):
            pos = df[col] if col in df.columns else np.nan
            rows.append(pd.DataFrame({"gene": g, "group": name, "position": pos, "D": df["D"].to_numpy()}))
        for k, arr in data[g].items():
            q = np.percentile(arr, [25, 50, 75])
            print(f"   {k}: n={len(arr)} median={q[1]:.3f} IQR=[{q[0]:.3f}, {q[2]:.3f}]")
    pd.concat(rows, ignore_index=True).to_csv("m2m_vus_fig_v1_values.tsv", sep="\t", index=False, float_format="%.6f")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [("benign", "Benign reference"), ("vus", "VUS"), ("path", "Pathogenic reference")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8))
    rng = np.random.default_rng(93)
    for ax, g, tag in zip(axes, ("BRCA1", "TP53"), ("A", "B")):
        ax.boxplot([data[g][k] for k, _ in order], positions=[0, 1, 2], widths=0.5, showfliers=False)
        for i, (k, _) in enumerate(order):
            y = data[g][k]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=6, alpha=0.35,
                       color=("C0", "C7", "C3")[i], linewidths=0)
        allv = np.concatenate(list(data[g].values()))
        ax.set_ylim(allv.min() - 0.5, allv.max() + 2.2)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"{t}\n(n={len(data[g][k])})" for k, t in order], fontsize=8)
        ax.set_ylabel("D(\u03bc) (higher = more pathogenic-like)")
        ax.set_title(f"{tag}. {g}", loc="left")
        cl = J[g]["cluster"]
        ax.text(0.02, 0.98, f"A_path {J[g]['A_path']:.3f} [{cl['A_path_ci'][0]:.3f}, {cl['A_path_ci'][1]:.3f}]\n"
                f"A_ben {J[g]['A_ben']:.3f} [{cl['A_ben_ci'][0]:.3f}, {cl['A_ben_ci'][1]:.3f}]",
                transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig("m2m_vus_fig_v1.png", dpi=200)
    fig.savefig("m2m_vus_fig_v1.pdf")
    print("WROTE m2m_vus_fig_v1.png, m2m_vus_fig_v1.pdf, m2m_vus_fig_v1_values.tsv")


if __name__ == "__main__":
    main()