"""m2m_case_fig_v1.py  (Day 103, v1 with layer panel)

EXPLORATORY, no pre-registration, no inference (R6). Descriptive figure of the 10 Project C case rows of
m2m_projectc_cases_strict_v1.tsv (commit 2f0c708). Per gene, three panels: (1) the within-pool rank of
SIFT, CADD and AlphaMissense (r_sift, r_cadd, r_am; the four anchor rows have no rank in the case file, so their raw scores are written in the row instead); (2) the layer values q_3 and q_4 of the case residue,
joined by gene and residue from data\\variant_layer_features_v3_q2corrected.csv; (3) D(mu) (column D).
D(mu) is NOT recomputed here; the join only supplies q_3 and q_4.

Usage:  python m2m_case_fig_v1.py             (run from the MUTATION TO MEANING folder)
        python m2m_case_fig_v1.py --selftest   (planted data, no real file read)
Outputs: m2m_case_fig_v1.png, m2m_case_fig_v1.pdf, m2m_case_fig_v1_values.tsv
"""
import argparse, csv, math, os, sys, tempfile

CASES = "m2m_projectc_cases_strict_v1.tsv"
FEAT = os.path.join("data", "variant_layer_features_v3_q2corrected.csv")
OUT = "m2m_case_fig_v1"
NEED = ["gene", "role", "VariationID", "substitution_label", "residue", "D",
        "r_sift", "r_cadd", "r_am", "sift_score", "cadd_phred_max", "am_pathogenicity",
        "disagreement", "sift_zero_tie"]
FNEED = ["gene", "consequence", "position", "q_3", "q_4"]
DIS_TOL = 2e-4


class Stop(Exception):
    pass


def num(s):
    s = (s or "").strip()
    if s == "":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        raise Stop("non-numeric value %r" % s)


def load_q(path):
    if not os.path.exists(path):
        raise Stop("features file not found: %s" % path)
    q = {}
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in FNEED if c not in (rd.fieldnames or [])]
        if missing:
            raise Stop("features file missing columns %s" % missing)
        for r in rd:
            if r["consequence"] != "missense" or r["q_3"] == "" or r["q_4"] == "" or r["position"] == "":
                continue
            key = (r["gene"], int(float(r["position"])))
            q.setdefault(key, set()).add((float(r["q_3"]), float(r["q_4"])))
    bad = [k for k, v in q.items() if len(v) > 1]
    if bad:
        raise Stop("q_3/q_4 not single-valued per gene and residue, e.g. %s" % (bad[:3],))
    return {k: next(iter(v)) for k, v in q.items()}


def load(path, featpath):
    if not os.path.exists(path):
        raise Stop("file not found: %s" % path)
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        missing = [c for c in NEED if c not in (rd.fieldnames or [])]
        if missing:
            raise Stop("missing columns %s; header is %s" % (missing, rd.fieldnames))
        rows = list(rd)
    if len(rows) != 10:
        raise Stop("expected 10 case rows, found %d" % len(rows))
    genes = []
    for r in rows:
        if r["gene"] not in genes:
            genes.append(r["gene"])
    if len(genes) != 2:
        raise Stop("expected 2 genes, found %s" % genes)
    for g in genes:
        gr = [r for r in rows if r["gene"] == g]
        ns = sum(1 for r in gr if r["role"].strip().lower().startswith("seed"))
        if len(gr) != 5 or ns != 3:
            raise Stop("%s: expected 5 rows with 3 seeds, found %d rows and %d seeds" % (g, len(gr), ns))
    q = load_q(featpath)
    out, n_dis_checked = [], 0
    for r in rows:
        d = dict(gene=r["gene"], role=r["role"].strip(), vid=r["VariationID"], label=r["substitution_label"],
                 D=num(r["D"]), rs=num(r["r_sift"]), rc=num(r["r_cadd"]), ra=num(r["r_am"]),
                 tie=r["sift_zero_tie"].strip().lower() in ("yes", "true", "1", "y"),
                 dis=num(r["disagreement"]), sift=num(r["sift_score"]), cadd=num(r["cadd_phred_max"]), am=num(r["am_pathogenicity"]))
        if math.isnan(d["D"]):
            raise Stop("D missing for %s %s" % (d["gene"], d["label"]))
        res = num(r["residue"])
        if math.isnan(res):
            raise Stop("residue missing for %s %s" % (d["gene"], d["label"]))
        key = (d["gene"], int(res))
        if key not in q:
            raise Stop("no q_3/q_4 row for %s residue %d (%s)" % (key[0], key[1], d["label"]))
        d["q3"], d["q4"] = q[key]
        for k in ("q3", "q4"):
            if not (0.0 <= d[k] <= 1.0):
                raise Stop("%s out of [0,1] for %s %s" % (k, d["gene"], d["label"]))
        for k in ("rs", "rc", "ra"):
            if not math.isnan(d[k]) and not (0.0 <= d[k] <= 1.0):
                raise Stop("%s out of [0,1] for %s %s" % (k, d["gene"], d["label"]))
        rk = [d[k] for k in ("rs", "rc", "ra") if not math.isnan(d[k])]
        if not math.isnan(d["dis"]) and len(rk) == 3:
            if abs(d["dis"] - (max(rk) - min(rk))) > DIS_TOL:
                raise Stop("disagreement %.4f != max-min rank %.4f for %s %s"
                           % (d["dis"], max(rk) - min(rk), d["gene"], d["label"]))
            n_dis_checked += 1
        out.append(d)
    return out, genes, n_dis_checked


def draw(rows, genes, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), gridspec_kw={"width_ratios": [3, 1.6, 1.6]})
    for gi, g in enumerate(genes):
        gr = [r for r in rows if r["gene"] == g]
        ys = list(range(len(gr)))[::-1]
        axA, axQ, axB = axes[gi]
        for y, r in zip(ys, gr):
            rk = [r[k] for k in ("rs", "rc", "ra") if not math.isnan(r[k])]
            if len(rk) >= 2:
                axA.plot([min(rk), max(rk)], [y, y], color="0.75", lw=2, zorder=1)
            if not math.isnan(r["rs"]):
                axA.scatter(r["rs"], y, marker="o", s=55, zorder=3, edgecolor="C0",
                            facecolor="white" if r["tie"] else "C0", linewidth=1.5)
            if not math.isnan(r["rc"]):
                axA.scatter(r["rc"], y, marker="s", s=50, zorder=3, color="C1")
            if not math.isnan(r["ra"]):
                axA.scatter(r["ra"], y, marker="^", s=60, zorder=3, color="C2")
            if len(rk) == 0:
                axA.text(0.5, y, "no pool rank; raw SIFT %.2f | CADD %.1f | AM %.3f" % (r["sift"], r["cadd"], r["am"]), ha="center", va="center", fontsize=8.5, color="0.25")
            axQ.plot([r["q3"], r["q4"]], [y, y], color="0.85", lw=2, zorder=1)
            axQ.scatter(r["q3"], y, marker="P", s=60, color="C4", zorder=3)
            axQ.scatter(r["q4"], y, marker="X", s=60, color="C5", zorder=3)
            axB.scatter(r["D"], y, marker="D", s=45, color="black", zorder=3)
        labs = ["%s (%s)" % (r["label"], r["role"]) for r in gr]
        axA.set_yticks(ys); axA.set_yticklabels(labs, fontsize=9)
        for ax in (axQ, axB):
            ax.set_yticks(ys); ax.set_yticklabels([])
        for ax in (axA, axQ, axB):
            ax.set_ylim(-0.7, len(gr) - 0.3)
        axA.set_xlim(-0.03, 1.03); axQ.set_xlim(-0.03, 1.03)
        axA.axvline(0.5, color="0.9", lw=1, zorder=0)
        axB.axvline(0, color="0.6", lw=1, ls=":", zorder=0)
        axA.set_title("%s: tool rank within gene pool" % g, fontsize=10, loc="left")
        axQ.set_title("%s: layer values" % g, fontsize=10, loc="left")
        axB.set_title("%s: D(\u03bc)" % g, fontsize=10, loc="left")
        axA.set_xlabel("rank (0 to 1, higher = more deleterious)", fontsize=9)
        axQ.set_xlabel("q_3, q_4 of the residue (0 to 1)", fontsize=9)
        axB.set_xlabel("D(\u03bc), DMU_LOGO", fontsize=9)
    h = [plt.Line2D([], [], marker="o", ls="", color="C0", label="SIFT"),
         plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="C0", label="SIFT, tied zero block"),
         plt.Line2D([], [], marker="s", ls="", color="C1", label="CADD"),
         plt.Line2D([], [], marker="^", ls="", color="C2", label="AlphaMissense"),
         plt.Line2D([], [], marker="P", ls="", color="C4", label="q_3"),
         plt.Line2D([], [], marker="X", ls="", color="C5", label="q_4"),
         plt.Line2D([], [], marker="D", ls="", color="black", label="D(\u03bc)")]
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.legend(handles=h, fontsize=9, loc="lower center", ncol=7, frameon=False)
    fig.savefig(prefix + ".png", dpi=200)
    fig.savefig(prefix + ".pdf")
    plt.close(fig)
    with open(prefix + "_values.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["gene", "role", "VariationID", "substitution_label", "D", "r_sift", "r_cadd", "r_am",
                    "sift_zero_tie", "disagreement", "sift_score", "cadd_phred_max", "am_pathogenicity", "q_3", "q_4"])
        for r in rows:
            w.writerow([r["gene"], r["role"], r["vid"], r["label"], r["D"], r["rs"], r["rc"], r["ra"],
                        r["tie"], r["dis"], r["sift"], r["cadd"], r["am"], r["q3"], r["q4"]])


def run(path, featpath, prefix):
    rows, genes, nchk = load(path, featpath)
    draw(rows, genes, prefix)
    print("rows %d | genes %s | seeds %d | anchors %d" % (len(rows), genes,
          sum(1 for r in rows if r["role"].lower().startswith("seed")),
          sum(1 for r in rows if not r["role"].lower().startswith("seed"))))
    print("q_3/q_4 joined for %d of %d rows by gene and residue" % (len(rows), len(rows)))
    print("disagreement = max rank - min rank checked on %d rows (tolerance %.0e): all agree" % (nchk, DIS_TOL))
    print("missing rank values: %d | SIFT tied-zero rows flagged: %d" % (
        sum(1 for r in rows for k in ("rs", "rc", "ra") if math.isnan(r[k])), sum(1 for r in rows if r["tie"])))
    print("wrote %s.png, %s.pdf, %s_values.tsv" % (prefix, prefix, prefix))


def selftest():
    hdr = ["gene", "role", "VariationID", "substitution_label", "residue", "D", "d_pctile", "r_sift", "r_cadd", "r_am",
           "sift_score", "cadd_phred_max", "am_pathogenicity", "am_class", "disagreement", "sift_zero_tie",
           "tool_consistency", "specific_disagreement", "T1_class", "reclass_arm", "D_reclass"]
    fh_ = ["variant_id", "gene", "consequence", "position", "q_3", "q_4"]
    spec = [("BRCA1", "seed", "A17G", 2.42, 0.134, 0.8847, 0.3862, "no"), ("BRCA1", "seed", "E1731D", 1.48, 0.2709, 0.9942, 0.7003, "no"),
            ("BRCA1", "seed", "F43V", 5.27, 0.271, 0.895, 0.971, "no"), ("BRCA1", "anchor_path", "M1689R", 5.36, 0.05, 0.9, 0.95, "no"),
            ("BRCA1", "anchor_ben", "D1818N", -4.89, 0.31, 0.3, 0.1, "no"),
            ("TP53", "seed", "D228N", -0.33, 0.768, 0.94, 0.065, "yes"), ("TP53", "seed", "E180D", 0.11, 0.768, 0.094, 0.896, "yes"),
            ("TP53", "seed", "D184G", -0.5, 0.179, 0.956, 0.224, "no"), ("TP53", "anchor_path", "M246V", 1.56, 0.02, 0.9, 0.93, "no"),
            ("TP53", "anchor_ben", "H115R", -0.68, 0.4, 0.8, 0.084, "no")]
    def case_rows():
        out = []
        for i, (g, role, lab, D, rs, rc, ra, tie) in enumerate(spec):
            anc = role.startswith("anchor")
            dis = "" if anc else "%.4f" % (max(rs, rc, ra) - min(rs, rc, ra))
            out.append([g, role, str(i), lab, str(10 + i), str(D), "0.5", "" if anc else str(rs), "" if anc else str(rc), "" if anc else str(ra), "0.05", "23.7", "0.935", "x", dis, tie, "", "", "n", "n", ""])
        return out
    def feat_rows():
        return [["u%d" % i, s[0], "missense", "%d.0" % (10 + i), "%.3f" % (0.1 + 0.08 * i), "%.3f" % (0.9 - 0.08 * i)] for i, s in enumerate(spec)]
    def write(rows, p, h):
        with open(p, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t" if h is hdr or h[0] != "variant_id" else ",", lineterminator="\n")
            w.writerow(h); w.writerows(rows)
    with tempfile.TemporaryDirectory() as tmp:
        P = lambda n: os.path.join(tmp, n)
        write(case_rows(), P("c.tsv"), hdr); write(feat_rows(), P("f.csv"), fh_)
        ok = 0
        def stops(tag, crow=None, frow=None, ch=hdr, fh=fh_):
            nonlocal ok
            write(crow if crow is not None else case_rows(), P(tag + "c.tsv"), ch)
            write(frow if frow is not None else feat_rows(), P(tag + "f.csv"), fh)
            try:
                load(P(tag + "c.tsv"), P(tag + "f.csv"))
            except Stop:
                ok += 1; return
            print("SELFTEST FAIL: %s did not stop" % tag)
        rows, genes, nchk = load(P("c.tsv"), P("f.csv"))
        ok += int(len(rows) == 10 and genes == ["BRCA1", "TP53"] and nchk == 6 and abs(rows[0]["q3"] - 0.1) < 1e-9 and abs(rows[9]["q4"] - 0.18) < 1e-9)
        draw(rows, genes, P("t"))
        ok += int(all(os.path.getsize(P("t" + e)) > 0 for e in (".png", ".pdf", "_values.tsv")))
        stops("nine", crow=case_rows()[:9])
        b = case_rows(); b[0][14] = "0.9000"; stops("dis", crow=b)
        b = case_rows(); b[2][1] = "anchor_x"; stops("roles", crow=b)
        b = case_rows(); b[0][7] = "1.5"; b[0][14] = "0.0"; stops("range", crow=b)
        ok += int(sum(1 for r in rows if all(math.isnan(r[k]) for k in ("rs", "rc", "ra"))) == 4 and abs(rows[3]["am"] - 0.935) < 1e-9)
        stops("misscol", ch=[c for c in hdr if c != "r_cadd"], crow=[[v for v, c in zip(r, hdr) if c != "r_cadd"] for r in case_rows()])
        b = case_rows(); b[3][5] = ""; stops("missD", crow=b)
        stops("nores", frow=feat_rows()[1:])
        f = feat_rows(); f.append(["dup", "BRCA1", "missense", "10.0", "0.5", "0.5"]); stops("conflict", frow=f)
    print("self-test %d/11" % ok)
    return ok == 11


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--features", default=FEAT)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    try:
        if a.selftest:
            sys.exit(0 if selftest() else 1)
        run(a.cases, a.features, a.out)
    except Stop as e:
        print("STOP:", e)
        sys.exit(1)