"""
m2m_projectc_cases_v1.py  (Day 94, Project C case table; exploratory, no pre-registration per R6)

Reads  : m2m_projectc_seed_v2.tsv  (committed e29a5f9; still carries duplicate anchors and float columns)
         m2m_reclass_run_v1_variants.tsv  (optional; T1 outcome join)
Writes : m2m_projectc_cases_v1.tsv
Rule   : per gene, 3 seeds (rank_in_gene 1-3) and 2 anchors (1 pathogenic, 1 benign).
         Anchors: within a class, rank by (1) number of the three tools whose raw score points the same way as the
         anchor label (SIFT <= 0.05 deleterious; CADD PHRED >= 20; AlphaMissense > 0.564 pathogenic, < 0.34 benign),
         (2) most extreme D (highest for pathogenic, lowest for benign), (3) lower VariationID; then collapse to one
         row per residue and take the first.
Seeds  : disagreement = max(r_sift, r_cadd, r_am) - min(r_sift, r_cadd, r_am), checked against the file.
Anchors: carry no pool ranks in the seed table; raw tool scores are reported instead.
"""
import os
import sys
import pandas as pd

SEED = "m2m_projectc_seed_v2.tsv"
VARS = "m2m_reclass_run_v1_variants.tsv"
OUT = "m2m_projectc_cases_v1.tsv"
N_SEEDS = 3
TOOLS = [("SIFT", "r_sift"), ("CADD", "r_cadd"), ("AlphaMissense", "r_am")]

df = pd.read_csv(SEED, sep="\t", dtype={"VariationID": str})
need = ["gene", "role", "VariationID", "amino_acids", "pos", "protein_start", "sift_score",
        "cadd_phred_max", "am_pathogenicity", "am_class", "D", "d_pctile", "r_sift", "r_cadd",
        "r_am", "disagreement", "rank_in_gene", "substitution"]
missing = [c for c in need if c not in df.columns]
if missing:
    sys.exit("STOP: seed columns missing: %s" % missing)
print("SEED ROWS:", len(df))
print(df.groupby(["gene", "role"]).size().to_string())

df["residue"] = pd.to_numeric(df["pos"], errors="coerce").fillna(pd.to_numeric(df["protein_start"], errors="coerce"))
if df["residue"].isna().any():
    sys.exit("STOP: rows without a residue")
df["residue"] = df["residue"].astype(int)
df["VariationID"] = df["VariationID"].str.replace(r"\.0+$", "", regex=True)


def sub_label(r):
    ref, alt = r["amino_acids"].split("/") if isinstance(r["amino_acids"], str) else (None, None)
    if ref is None:
        return r["substitution"]
    return "%s%d%s" % (ref, r["residue"], alt)


df["substitution_label"] = df.apply(sub_label, axis=1)


def consistency(r, role):
    if role == "anchor_pathogenic":
        return int(r["sift_score"] <= 0.05) + int(r["cadd_phred_max"] >= 20) + int(r["am_pathogenicity"] > 0.564)
    return int(r["sift_score"] > 0.05) + int(r["cadd_phred_max"] < 20) + int(r["am_pathogenicity"] < 0.34)


rows = []
for gene in ["BRCA1", "TP53"]:
    g = df[df["gene"] == gene]
    seeds = g[g["role"] == "seed"].copy()
    seeds["rank_in_gene"] = seeds["rank_in_gene"].astype(int)
    seeds = seeds.sort_values("rank_in_gene").head(N_SEEDS)
    calc = seeds[["r_sift", "r_cadd", "r_am"]].max(axis=1) - seeds[["r_sift", "r_cadd", "r_am"]].min(axis=1)
    if (calc - seeds["disagreement"]).abs().max() > 5e-4:
        sys.exit("STOP: disagreement column is not max-min of the three ranks for %s" % gene)
    for _, r in seeds.iterrows():
        rows.append(r)
    for role, asc in [("anchor_pathogenic", False), ("anchor_benign", True)]:
        a = g[g["role"] == role].copy()
        a["VID_int"] = a["VariationID"].astype(int)
        a["tool_consistency"] = a.apply(lambda r: consistency(r, role), axis=1)
        a["Dkey"] = a["D"] if asc else -a["D"]
        a = a.sort_values(["tool_consistency", "Dkey", "VID_int"], ascending=[False, True, True])
        before = len(a)
        a = a.drop_duplicates("residue", keep="first")
        print("%s %s: %d anchors in file, %d distinct residues" % (gene, role, before, len(a)))
        rows.append(a.iloc[0])

out = pd.DataFrame(rows).reset_index(drop=True)
if out.groupby("gene").size().tolist() != [5, 5]:
    sys.exit("STOP: expected 5 rows per gene")


def note(r):
    if r["role"] == "seed":
        rk = {n: r[c] for n, c in TOOLS}
        hi = max(rk, key=rk.get)
        lo = min(rk, key=rk.get)
        return "%s rank %.3f vs %s rank %.3f" % (hi, rk[hi], lo, rk[lo])
    return "anchor, %d of 3 tools agree with label; no pool ranks; SIFT %.2f, CADD %.1f, AM %.3f" % (
        r["tool_consistency"], r["sift_score"], r["cadd_phred_max"], r["am_pathogenicity"])


out["specific_disagreement"] = out.apply(note, axis=1)
out["sift_zero_tie"] = out["sift_score"].apply(lambda x: "yes" if x == 0 else "no")
out["tool_consistency"] = out["tool_consistency"].apply(lambda x: "" if pd.isna(x) else str(int(x)))

out["T1_outcome"] = "NA_variants_file_not_found"
if os.path.exists(VARS):
    v = pd.read_csv(VARS, sep="\t", dtype=str)
    print("VARIANTS FILE COLUMNS:", list(v.columns), "ROWS:", len(v))
    idc = [c for c in v.columns if c.lower().replace("_", "") == "variationid"]
    armc = [c for c in v.columns if c.lower() in ("arm", "t1_arm", "outcome", "t1_outcome", "t1_class", "t1")]
    if len(idc) == 1 and len(armc) == 1:
        m = dict(zip(v[idc[0]].str.replace(r"\.0+$", "", regex=True), v[armc[0]]))
        out["T1_outcome"] = out["VariationID"].map(m).fillna("not_in_T0_eligible_set")
        print("T1 JOIN: id column %s, arm column %s" % (idc[0], armc[0]))
    else:
        out["T1_outcome"] = "NA_join_not_done"
        print("T1 JOIN NOT DONE: id candidates %s, arm candidates %s; paste the columns line above" % (idc, armc))
else:
    print("T1 JOIN NOT DONE: %s not found in this folder" % VARS)

cols = ["gene", "role", "VariationID", "substitution_label", "residue", "D", "d_pctile", "r_sift", "r_cadd", "r_am",
        "sift_score", "cadd_phred_max", "am_pathogenicity", "am_class", "disagreement", "sift_zero_tie",
        "tool_consistency", "T1_outcome", "specific_disagreement"]
out = out[cols]
out.to_csv(OUT, sep="\t", index=False, float_format="%.4f")
print("ROWS WRITTEN: %d -> %s" % (len(out), OUT))
print(out[["gene", "role", "VariationID", "substitution_label", "residue", "D", "r_sift", "r_cadd", "r_am",
           "sift_zero_tie", "tool_consistency", "T1_outcome"]].to_string(index=False))
dup = out[out["role"].str.startswith("anchor")].groupby("gene")["D"].apply(lambda s: s.round(4).duplicated().any())
print("REPEATED ANCHOR D WITHIN GENE:", dup.to_dict())