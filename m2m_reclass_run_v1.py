"""
m2m_reclass_run_v1.py -- analysis for the pre-registration in m2m_reclass_dmu_v1.py (header committed 980590c).
The header file is NOT modified. Decisions D-R1 to D-R5 are implemented as written there.

  python m2m_reclass_run_v1.py --selftest   planted fixtures only; no archive file, no layer file; writes
                                            m2m_reclass_run_v1_selftest_ok.txt (script sha256 + PASS)
  python m2m_reclass_run_v1.py --run        real run. Refuses unless: header committed, clean, pushed; selection_v1.tsv
                                            T1 earlier than the CUTOFF_C month; this script committed, clean, pushed;
                                            the self-test marker matches this script's sha256.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_benchmark_auc_v1 import auc
except ImportError:
    print("HARD STOP: run from the folder containing m2m_benchmark_auc_v1.py")
    sys.exit(1)

ME = Path(__file__).name
MARKER = Path("m2m_reclass_run_v1_selftest_ok.txt")
B = 2000
SEED = 91
ALPHA = 0.05 / 4          # four contrasts, Bonferroni (D-R4)
MIN_ARM, MIN_POS, MIN_STABLE = 20, 10, 20   # D-R5
GENES = ("BRCA1", "TP53")
CANON_TX = {"BRCA1": "NM_007294", "TP53": "NM_000546"}
WINDOW = {"BRCA1": [(4, 97), (1649, 1855)], "TP53": [(94, 289)]}   # header; checked against m2m_vus_dmu_v1.WINDOW
VUS = "Uncertain significance"
PATH = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BEN = {"Benign", "Likely benign", "Benign/Likely benign"}
AA3 = {"Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile",
       "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val"}
P_NAME = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
P_COL = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")
WANT = {"AlleleID", "Name", "GeneSymbol", "ClinicalSignificance", "HGVS(p.)"}


def stop(msg):
    print("\nHARD STOP: " + msg)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def in_window(gene, pos):
    return any(lo <= pos <= hi for lo, hi in WINDOW[gene])


def parse_variant(gene, name, hgvsp):
    """D-R3: position from HGVS(p.) where the release has it, otherwise Name. Returns ((ref,pos,alt), None) or (None, reason)."""
    n = name if isinstance(name, str) else ""
    if CANON_TX[gene] not in n:
        return None, "non_canonical_transcript"
    a = None
    if isinstance(hgvsp, str) and hgvsp.strip() not in ("", "-"):
        m = P_COL.search(hgvsp.strip())
        if m:
            a = m.groups()
    b = P_NAME.search(n)
    b = b.groups() if b else None
    if a is None and b is None:
        return None, "no_single_residue_missense_pattern"
    if a is not None and b is not None and a != b:
        return None, "p_notation_conflict"
    ref, pos, alt = a if a is not None else b
    if ref not in AA3 or alt not in AA3:
        return None, "non_standard_residue_or_stop"
    if ref == alt:
        return None, "synonymous"
    return (ref, int(pos), alt), None


def read_release(path):
    parts = []
    for ch in pd.read_csv(path, sep="\t", compression="gzip", usecols=lambda c: c.lstrip("#") in WANT, dtype=str,
                          chunksize=300000, quoting=csv.QUOTE_NONE, on_bad_lines="warn"):
        ch.columns = [c.lstrip("#") for c in ch.columns]
        parts.append(ch[ch["GeneSymbol"].isin(GENES)])
    d = pd.concat(parts, ignore_index=True)
    if "HGVS(p.)" not in d.columns:
        d["HGVS(p.)"] = np.nan
    return d


def allele_table(df):
    """One record per AlleleID: set of ClinicalSignificance strings across rows, gene, name, HGVS(p.)."""
    out = {}
    for aid, g in df.groupby("AlleleID", sort=False):
        hp = [x for x in g["HGVS(p.)"].tolist() if isinstance(x, str) and x.strip() not in ("", "-")]
        out[aid] = dict(gene=g["GeneSymbol"].iloc[0], name=g["Name"].iloc[0], hgvsp=hp[0] if hp else np.nan,
                        cs=frozenset(g["ClinicalSignificance"].fillna("<NA>").tolist()))
    return out


def build_arms(t0, t1, dlookup):
    """t0, t1: allele tables. dlookup(gene, pos) -> D or None. Returns (variants DataFrame, counts by gene)."""
    rows, counts = [], {g: {} for g in GENES}

    def bump(g, k):
        counts[g][k] = counts[g].get(k, 0) + 1

    for aid, r in t0.items():
        g = r["gene"]
        if VUS not in r["cs"]:
            continue
        bump(g, "t0_vus_alleles")
        if len(r["cs"]) > 1:
            bump(g, "excl_cross_assembly_disagreement_T0")
            continue
        parsed, why = parse_variant(g, r["name"], r["hgvsp"])
        if parsed is None:
            bump(g, "excl_" + why)
            continue
        ref, pos, alt = parsed
        if not in_window(g, pos):
            bump(g, "excl_outside_window")
            continue
        D = dlookup(g, pos)
        if D is None or (isinstance(D, float) and np.isnan(D)):
            bump(g, "excl_q_null_or_uncovered")
            continue
        if aid not in t1:
            bump(g, "excl_absent_at_T1")
            continue
        c1 = t1[aid]["cs"]
        if len(c1) > 1:
            bump(g, "excl_cross_assembly_disagreement_T1")
            continue
        s1 = next(iter(c1))
        if s1 in PATH:
            arm = "RECLASS_PATH"
        elif s1 in BEN:
            arm = "RECLASS_BEN"
        elif s1 == VUS:
            arm = "STABLE"
        else:
            bump(g, "excl_other_T1_string")
            counts[g].setdefault("other_T1_strings", {})
            counts[g]["other_T1_strings"][s1] = counts[g]["other_T1_strings"].get(s1, 0) + 1
            continue
        bump(g, "arm_" + arm)
        rows.append(dict(AlleleID=aid, gene=g, ref=ref, pos=pos, alt=alt, T1=s1, arm=arm, D=float(D)))
    cols = ["AlleleID", "gene", "ref", "pos", "alt", "T1", "arm", "D"]
    return pd.DataFrame(rows, columns=cols), counts


def _grp(df, unit):
    if unit == "cluster":
        g = df.groupby("pos")["D"]
        return g.first().to_numpy(), g.size().to_numpy()
    return df["D"].to_numpy(), np.ones(len(df), dtype=int)


def a_stat(x, y):
    lab = np.concatenate([np.ones(len(x)), np.zeros(len(y))]).astype(int)
    return auc(lab, np.concatenate([x, y]))


def boot_ci(arm, stable, unit, seed):
    rng = np.random.default_rng(seed)
    (da, na), (ds, ns) = _grp(arm, unit), _grp(stable, unit)
    vals = np.empty(B)
    for b in range(B):
        ia = rng.integers(0, len(da), len(da))
        isb = rng.integers(0, len(ds), len(ds))
        vals[b] = a_stat(np.repeat(da[ia], na[ia]), np.repeat(ds[isb], ns[isb]))
    return np.percentile(vals, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])


def contrast(gene, arm_name, v, seed):
    arm, stable = v[v["arm"] == arm_name], v[v["arm"] == "STABLE"]
    res = dict(gene=gene, contrast=arm_name + "_vs_STABLE", n_arm=len(arm), pos_arm=int(arm["pos"].nunique()),
               n_stable=len(stable), pos_stable=int(stable["pos"].nunique()),
               median_D_arm=float(arm["D"].median()) if len(arm) else None,
               median_D_stable=float(stable["D"].median()) if len(stable) else None)
    if len(arm) < MIN_ARM or res["pos_arm"] < MIN_POS or len(stable) < MIN_STABLE:
        res["verdict"] = "DESCRIPTIVE_ONLY"
        return res
    res["A"] = a_stat(arm["D"].to_numpy(), stable["D"].to_numpy())
    ci = boot_ci(arm, stable, "cluster", seed)
    res["ci_cluster_98.75"] = [float(ci[0]), float(ci[1])]
    ci_row = boot_ci(arm, stable, "row", seed)
    res["ci_row_98.75_sensitivity"] = [float(ci_row[0]), float(ci_row[1])]
    if arm_name == "RECLASS_PATH":
        res["verdict"] = "PASS" if ci[0] > 0.5 else ("REVERSED" if ci[1] < 0.5 else "FAIL")
    else:
        res["verdict"] = "PASS" if ci[1] < 0.5 else ("REVERSED" if ci[0] > 0.5 else "FAIL")
    return res


def run_contrasts(v):
    out = []
    k = 0
    for g in GENES:
        for arm_name in ("RECLASS_PATH", "RECLASS_BEN"):
            out.append(contrast(g, arm_name, v[v["gene"] == g], SEED + k))
            k += 1
    return out


# ---------------------------------------------------------------- self-test
def _row(aid, gene, name, cs, hp=np.nan):
    return dict(AlleleID=aid, GeneSymbol=gene, Name=name, ClinicalSignificance=cs, **{"HGVS(p.)": hp})


def selftest():
    ok = True

    def check(label, cond):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + label)
        ok = ok and bool(cond)

    # parser
    for gene, name, hp, exp in [
        ("BRCA1", "NM_007294.3(BRCA1):c.190T>G (p.Cys64Gly)", "NP_009225.1:p.Cys64Gly", ("Cys", 64, "Gly")),
        ("BRCA1", "NM_007294.3(BRCA1):c.190T>G (p.Cys64Gly)", np.nan, ("Cys", 64, "Gly")),
        ("BRCA1", "NM_007294.3(BRCA1):c.190T>G (p.Cys64Gly)", "-", ("Cys", 64, "Gly")),
        ("TP53", "NM_000546.5(TP53):c.742C>T (p.Arg248Trp)", "NP_000537.3:p.Arg248Trp", ("Arg", 248, "Trp"))]:
        got, why = parse_variant(gene, name, hp)
        check("parse %s %s" % (gene, name[-20:]), got == exp)
    for gene, name, hp, why_exp in [
        ("TP53", "NM_000546.5(TP53):c.639A>G (p.Arg213=)", np.nan, "no_single_residue_missense_pattern"),
        ("TP53", "NM_000546.5(TP53):c.1A>T (p.Lys120Ter)", np.nan, "non_standard_residue_or_stop"),
        ("BRCA1", "NM_007294.3(BRCA1):c.68_69delAG (p.Glu23Valfs)", np.nan, "no_single_residue_missense_pattern"),
        ("BRCA1", "NM_009999.1(BRCA1):c.190T>G (p.Cys64Gly)", np.nan, "non_canonical_transcript"),
        ("BRCA1", "NM_007294.3(BRCA1):c.190T>G (p.Cys64Gly)", "NP_1:p.Cys64Ser", "p_notation_conflict"),
        ("BRCA1", "NM_007294.3(BRCA1):c.1A>G (p.Met1?)", np.nan, "no_single_residue_missense_pattern"),
        ("BRCA1", "BRCA1, 59-BP INS", np.nan, "non_canonical_transcript")]:
        got, why = parse_variant(gene, name, hp)
        check("reject %s -> %s" % (name[-24:], why_exp), got is None and why == why_exp)

    # arms from fixture tables (two rows per allele = two assemblies)
    def mk(rows):
        return allele_table(pd.DataFrame(rows))
    bn = "NM_007294.3(BRCA1):c.%s (p.%s)"
    t0 = mk([
        _row("1", "BRCA1", bn % ("a", "Cys64Gly"), VUS), _row("1", "BRCA1", bn % ("a", "Cys64Gly"), VUS),
        _row("2", "BRCA1", bn % ("b", "Cys61Gly"), VUS),
        _row("3", "BRCA1", bn % ("c", "Ala65Val"), VUS),
        _row("4", "BRCA1", bn % ("d", "Leu66Pro"), VUS),
        _row("5", "BRCA1", bn % ("e", "Ser67Pro"), VUS), _row("5", "BRCA1", bn % ("e", "Ser67Pro"), "Benign"),
        _row("6", "BRCA1", bn % ("f", "Arg500Trp"), VUS),
        _row("7", "BRCA1", bn % ("g", "Gly68Asp"), VUS),
        _row("8", "BRCA1", bn % ("h", "Gly69Asp"), VUS),
        _row("9", "BRCA1", bn % ("i", "Gly70Asp"), "Pathogenic"),
        _row("10", "TP53", "NM_000546.5(TP53):c.742C>T (p.Arg248Trp)", VUS),
        _row("11", "TP53", "NM_000546.5(TP53):c.1A>T (p.Lys120Ter)", VUS),
        _row("12", "BRCA1", bn % ("k", "Gly71Asp"), VUS),
        _row("13", "BRCA1", bn % ("m", "Arg72Trp"), VUS)])
    t1 = mk([
        _row("1", "BRCA1", bn % ("a", "Cys64Gly"), "Pathogenic"), _row("1", "BRCA1", bn % ("a", "Cys64Gly"), "Pathogenic"),
        _row("2", "BRCA1", bn % ("b", "Cys61Gly"), VUS),
        _row("3", "BRCA1", bn % ("c", "Ala65Val"), "Likely benign"),
        _row("5", "BRCA1", bn % ("e", "Ser67Pro"), VUS),
        _row("6", "BRCA1", bn % ("f", "Arg500Trp"), VUS),
        _row("7", "BRCA1", bn % ("g", "Gly68Asp"), "Conflicting interpretations of pathogenicity"),
        _row("8", "BRCA1", bn % ("h", "Gly69Asp"), VUS), _row("8", "BRCA1", bn % ("h", "Gly69Asp"), "Benign"),
        _row("10", "TP53", "NM_000546.5(TP53):c.742C>T (p.Arg248Trp)", "Likely pathogenic"),
        _row("11", "TP53", "NM_000546.5(TP53):c.1A>T (p.Lys120Ter)", "Pathogenic"),
        _row("12", "BRCA1", bn % ("k", "Gly71Asp"), "Pathogenic/Likely pathogenic")])
    dl = lambda g, p: {64: 1.0, 61: 0.5, 65: -1.0, 66: 0.0, 67: 0.2, 68: 0.3, 69: 0.4, 71: 2.0, 248: 3.0}.get(p)
    v, c = build_arms(t0, t1, dl)
    arms = dict(zip(v["AlleleID"], v["arm"]))
    check("allele 1 RECLASS_PATH", arms.get("1") == "RECLASS_PATH")
    check("allele 2 STABLE", arms.get("2") == "STABLE")
    check("allele 3 RECLASS_BEN", arms.get("3") == "RECLASS_BEN")
    check("allele 12 RECLASS_PATH (P/LP string)", arms.get("12") == "RECLASS_PATH")
    check("allele 10 TP53 RECLASS_PATH", arms.get("10") == "RECLASS_PATH")
    check("allele 4 absent at T1 excluded", "4" not in arms and c["BRCA1"].get("excl_absent_at_T1") == 1)
    check("allele 5 T0 cross-assembly disagreement excluded", c["BRCA1"].get("excl_cross_assembly_disagreement_T0") == 1)
    check("allele 6 outside window excluded", c["BRCA1"].get("excl_outside_window") == 1)
    check("allele 7 conflicting T1 excluded", c["BRCA1"].get("excl_other_T1_string") == 1)
    check("allele 8 T1 cross-assembly disagreement excluded", c["BRCA1"].get("excl_cross_assembly_disagreement_T1") == 1)
    check("allele 9 non-VUS at T0 never counted", "9" not in arms and c["BRCA1"]["t0_vus_alleles"] == 10)
    check("allele 11 stop codon excluded", "11" not in arms and c["TP53"].get("excl_non_standard_residue_or_stop") == 1)
    check("allele 13 (no D at position 72) counted as q-null", "13" not in arms and c["BRCA1"].get("excl_q_null_or_uncovered") == 1)
    check("arm D carried", abs(float(v.loc[v["AlleleID"] == "12", "D"].iloc[0]) - 2.0) < 1e-12)

    # statistics on planted data (D constant within position)
    rng = np.random.default_rng(5)

    def planted(shift_p, shift_b, n_pos_arm=25, per_pos=2, n_pos_stable=60):
        rows = []
        pos = 100
        for arm, sh, npos in (("STABLE", 0.0, n_pos_stable), ("RECLASS_PATH", shift_p, n_pos_arm), ("RECLASS_BEN", shift_b, n_pos_arm)):
            for _ in range(npos):
                d = rng.normal(sh, 1.0)
                for _ in range(per_pos):
                    rows.append(dict(AlleleID=str(len(rows)), gene="TP53", ref="Arg", pos=pos, alt="Trp", T1="x", arm=arm, D=d))
                pos += 1
        return pd.DataFrame(rows)
    v1 = planted(+2.0, -2.0)
    r = {x["contrast"]: x for x in run_contrasts(v1) if x["gene"] == "TP53"}
    check("planted +2/-2 shift: PATH PASS", r["RECLASS_PATH_vs_STABLE"]["verdict"] == "PASS")
    check("planted +2/-2 shift: BEN PASS", r["RECLASS_BEN_vs_STABLE"]["verdict"] == "PASS")
    v2 = planted(0.0, 0.0)
    r = {x["contrast"]: x for x in run_contrasts(v2) if x["gene"] == "TP53"}
    check("no shift: PATH FAIL", r["RECLASS_PATH_vs_STABLE"]["verdict"] == "FAIL")
    check("no shift: BEN FAIL", r["RECLASS_BEN_vs_STABLE"]["verdict"] == "FAIL")
    v3 = planted(-2.0, +2.0)
    r = {x["contrast"]: x for x in run_contrasts(v3) if x["gene"] == "TP53"}
    check("opposite shift: PATH REVERSED", r["RECLASS_PATH_vs_STABLE"]["verdict"] == "REVERSED")
    check("opposite shift: BEN REVERSED", r["RECLASS_BEN_vs_STABLE"]["verdict"] == "REVERSED")
    v4 = planted(+2.0, -2.0, n_pos_arm=9)
    r = {x["contrast"]: x for x in run_contrasts(v4) if x["gene"] == "TP53"}
    check("9 positions (18 variants) is DESCRIPTIVE_ONLY", r["RECLASS_PATH_vs_STABLE"]["verdict"] == "DESCRIPTIVE_ONLY")
    v5 = planted(+2.0, -2.0, n_pos_arm=12, per_pos=1)
    r = {x["contrast"]: x for x in run_contrasts(v5) if x["gene"] == "TP53"}
    check("12 variants is DESCRIPTIVE_ONLY (below 20)", r["RECLASS_PATH_vs_STABLE"]["verdict"] == "DESCRIPTIVE_ONLY")
    check("tie handling: A of identical sets is 0.5", abs(a_stat(np.array([1.0, 1.0]), np.array([1.0, 1.0])) - 0.5) < 1e-12)
    check("ALPHA gives a 98.75 percent interval", abs((1 - ALPHA) - 0.9875) < 1e-12)
    if not ok:
        stop("self-test failed; no marker written")
    MARKER.write_text("%s selftest PASS %s\n" % (sha256(ME), datetime.datetime.now().isoformat(timespec="seconds")), encoding="utf-8")
    print("\nSELFTEST PASS. wrote %s for script sha256 %s" % (MARKER, sha256(ME)))


# ---------------------------------------------------------------- real run
def git(*a):
    r = subprocess.run(["git"] + list(a), capture_output=True, text=True)
    if r.returncode != 0:
        stop("git %s failed: %s" % (" ".join(a), r.stderr.strip()))
    return r.stdout


def run_guard():
    from m2m_archive_name_probe_v1 import guard   # header committed+clean+pushed; selection T1 < CUTOFF_C month
    rows = guard()
    if git("status", "--porcelain", "--", ME).strip():
        stop("%s is untracked or has uncommitted changes; commit it before the real run" % ME)
    if int(git("rev-list", "--count", "@{u}..HEAD").strip()) != 0:
        stop("unpushed commits; git push first")
    if not MARKER.exists() or MARKER.read_text().split()[0] != sha256(ME):
        stop("no self-test marker for this version of %s; run --selftest first" % ME)
    return rows


def fit_dmu(layer_path, indir):
    from m2m_vus_dmu_v1 import SOURCES, EXPECTED_AUC, TOOLCOLS, WINDOW as VW
    from m2m_dmu_fourth_row_v1 import per_position_q, prep, s
    from sklearn.linear_model import LogisticRegression
    if {k: [tuple(x) for x in v] for k, v in VW.items()} != WINDOW:
        stop("WINDOW differs from m2m_vus_dmu_v1.py")
    layer = pd.read_csv(layer_path)
    layer.columns = [c.strip() for c in layer.columns]
    canon = layer[layer["is_canonical_source"].astype(str) == "True"]
    keys = {g: os.path.join(indir, "%s_variant_key_sift_cadd_am_v1.tsv" % g.lower()) for g in SOURCES}
    ref_fit = {g: prep(g, keys[g], canon, SOURCES[g], False, None) for g in SOURCES}
    models, repro = {}, {}
    for g, other in (("BRCA1", "TP53"), ("TP53", "BRCA1")):
        o = ref_fit[other]
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(o[["s3", "s4"]], o["label"].astype(int))
        models[g] = clf
        r = ref_fit[g].dropna(subset=TOOLCOLS).copy()
        r["D"] = clf.decision_function(r[["s3", "s4"]])
        got = auc(r["label"].astype(int).to_numpy(), r["D"].to_numpy())
        ok = abs(got - EXPECTED_AUC[g]) <= 1e-4
        repro[g] = dict(expected=EXPECTED_AUC[g], got=float(got), n=len(r), ok=bool(ok))
        print("  REPRODUCTION %s: AUC %.4f vs %.4f n=%d -> %s" % (g, got, EXPECTED_AUC[g], len(r), "PASS" if ok else "FAIL"))
    if not all(x["ok"] for x in repro.values()):
        stop("DMU_LOGO did not reproduce the fourth-row AUC; archive files not scored")
    dmap = {}
    for g in SOURCES:
        tab = per_position_q(canon, g, SOURCES[g]).copy()
        tab["s3"], tab["s4"] = s(tab["q_3"]), s(tab["q_4"])
        tab["D"] = models[g].decision_function(tab[["s3", "s4"]])
        dmap[g] = {int(p): float(d) for p, d in tab["D"].items()}
    return (lambda g, p: dmap[g].get(int(p))), repro, dict(layer=sha256(layer_path), keys={g: sha256(p) for g, p in keys.items()})


def real_run(a):
    sel = run_guard()
    print("\nFitting D(mu) and checking reproduction (no archive file opened yet):")
    dlookup, repro, shas = fit_dmu(a.layer, a.indir)
    OUT = Path("data") / "clinvar_archive"
    tabs = {}
    for role in ("T0", "T1"):
        p = OUT / sel[role]["name"]
        if sha256(p) != sel[role]["sha256"]:
            stop("%s sha256 differs from selection_v1.tsv" % p)
        print("reading %s %s" % (role, p.name))
        tabs[role] = allele_table(read_release(p))
    v, counts = build_arms(tabs["T0"], tabs["T1"], dlookup)
    print("\nCounts by gene:")
    for g in GENES:
        print("  %s: %s" % (g, json.dumps(counts[g], sort_keys=True)))
    res = run_contrasts(v)
    print("\nContrasts (98.75 percent cluster-bootstrap interval; A = P(D_arm > D_STABLE)):")
    for r in res:
        print("  %-5s %-24s n_arm=%-4d pos_arm=%-3d n_stable=%-4d pos_stable=%-3d A=%s CI=%s  %s" % (
            r["gene"], r["contrast"], r["n_arm"], r["pos_arm"], r["n_stable"], r["pos_stable"],
            ("%.4f" % r["A"]) if "A" in r else "-",
            ("[%.4f, %.4f]" % tuple(r["ci_cluster_98.75"])) if "ci_cluster_98.75" in r else "-", r["verdict"]))
    v.to_csv("m2m_reclass_run_v1_variants.tsv", sep="\t", index=False)
    hdr = git("log", "-1", "--format=%h %ci", "--", "m2m_reclass_dmu_v1.py").strip()
    prov = dict(script=ME, script_sha256=sha256(ME), header_commit=hdr, B=B, seed=SEED, alpha=ALPHA,
                selection={k: dict(name=x["name"], sha256=x["sha256"]) for k, x in sel.items()},
                reproduction=repro, input_sha256=shas, python=sys.version.split()[0],
                numpy=np.__version__, pandas=pd.__version__)
    with open("m2m_reclass_run_v1_results.json", "w") as f:
        json.dump(dict(provenance=prov, counts=counts, contrasts=res), f, indent=2, default=float)
    pd.DataFrame(res).to_csv("m2m_reclass_run_v1_table.tsv", sep="\t", index=False)
    print("\nwrote m2m_reclass_run_v1_results.json, m2m_reclass_run_v1_table.tsv, m2m_reclass_run_v1_variants.tsv")
    print("script_sha256", prov["script_sha256"])


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--indir", default=".")
    ap.add_argument("--layer", default="data/variant_layer_features_v3_q2corrected.csv")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        real_run(a)


if __name__ == "__main__":
    main()