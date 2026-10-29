"""
m2m_projectc_cases_strict_v1.py  (Day 96). Project C case table rebuilt under the strict SIFT rule.
Exploratory (R6): no pre-registration, no inference. Plan impact: none (case-table convention only).
Change from m2m_projectc_cases_v1.py: SIFT counts as deleterious only when score < 0.05 (v1 used <= 0.05).
Everything else is v1 unchanged (3 seeds by rank_in_gene, 2 anchors per gene, tie-breaks, one row per residue),
and the T1 join of m2m_projectc_cases_t1_v2.py is included, so one run gives the final table.
Run from the MUTATION TO MEANING folder:   python m2m_projectc_cases_strict_v1.py
Reads : m2m_projectc_seed_v2.tsv, m2m_reclass_run_v1_variants.tsv, m2m_projectc_cases_v2.tsv (old table, for checks)
Writes: m2m_projectc_cases_strict_v1.tsv (only after every check passes)
HARD STOPS (nothing is written): missing file or column; a gene without 3 seeds and both anchor roles; seeds that
differ from the old table's seeds (the SIFT rule cannot change seeds); zero rows in the variants file for a gene;
a T1 match that differs from the old table for a variant the old table already holds. Zero T1 matches are allowed
only because the old table has zero too (a real absence found Day 94); the count is printed.
Then: stages this script and the table, prints git diff --cached --stat, and asks before committing.
"""
import hashlib
import subprocess
import sys

import pandas as pd

SEED, VARS, OLD = "m2m_projectc_seed_v2.tsv", "m2m_reclass_run_v1_variants.tsv", "m2m_projectc_cases_v2.tsv"
OUT = "m2m_projectc_cases_strict_v1.tsv"
N_SEEDS = 3
TOOLS = [("SIFT", "r_sift"), ("CADD", "r_cadd"), ("AlphaMissense", "r_am")]
AA = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H",
      "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
      "Tyr": "Y", "Val": "V"}
NEED = ["gene", "role", "VariationID", "amino_acids", "pos", "protein_start", "sift_score", "cadd_phred_max",
        "am_pathogenicity", "am_class", "D", "d_pctile", "r_sift", "r_cadd", "r_am", "disagreement",
        "rank_in_gene", "substitution"]
COLS = ["gene", "role", "VariationID", "substitution_label", "residue", "D", "d_pctile", "r_sift", "r_cadd", "r_am",
        "sift_score", "cadd_phred_max", "am_pathogenicity", "am_class", "disagreement", "sift_zero_tie",
        "tool_consistency", "specific_disagreement", "T1_class", "reclass_arm", "D_reclass"]


def stop(msg):
    print("\nHARD STOP: %s. Nothing written." % msg)
    sys.exit(1)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def vid(s):
    return s.astype(str).str.replace(r"\.0+$", "", regex=True)


try:
    df = pd.read_csv(SEED, sep="\t", dtype={"VariationID": str})
    v = pd.read_csv(VARS, sep="\t", dtype=str)
    old = pd.read_csv(OLD, sep="\t", dtype={"VariationID": str})
except OSError as e:
    stop("cannot open input: %s" % e)
for name, frame, cols in (("seed table", df, NEED), ("variants file", v, ["gene", "ref", "pos", "alt", "T1", "arm", "D"]),
                          ("old case table", old, ["gene", "role", "VariationID", "T1_class", "reclass_arm"])):
    miss = [c for c in cols if c not in frame.columns]
    if miss:
        stop("%s columns missing: %s" % (name, miss))
print("SEED ROWS:", len(df))
print(df.groupby(["gene", "role"]).size().to_string())
print("seed rows whose amino_acids is missing (pandas reads the text N/A, Asn to Ala, as missing):",
      int(df["amino_acids"].isna().sum()))

df["residue"] = pd.to_numeric(df["pos"], errors="coerce").fillna(pd.to_numeric(df["protein_start"], errors="coerce"))
if df["residue"].isna().any():
    stop("rows without a residue")
df["residue"] = df["residue"].astype(int)
df["VariationID"] = vid(df["VariationID"])
old["VariationID"] = vid(old["VariationID"])


def sub_label(r):
    ref, alt = r["amino_acids"].split("/") if isinstance(r["amino_acids"], str) else (None, None)
    return r["substitution"] if ref is None else "%s%d%s" % (ref, r["residue"], alt)


df["substitution_label"] = df.apply(sub_label, axis=1)


def consistency(r, role, strict=True):
    s = r["sift_score"]
    if role == "anchor_pathogenic":
        sift_ok = (s < 0.05) if strict else (s <= 0.05)
        return int(sift_ok) + int(r["cadd_phred_max"] >= 20) + int(r["am_pathogenicity"] > 0.564)
    sift_ok = (s >= 0.05) if strict else (s > 0.05)
    return int(sift_ok) + int(r["cadd_phred_max"] < 20) + int(r["am_pathogenicity"] < 0.34)


rows = []
for gene in ["BRCA1", "TP53"]:
    g = df[df["gene"] == gene]
    seeds = g[g["role"] == "seed"].copy()
    seeds["rank_in_gene"] = seeds["rank_in_gene"].astype(int)
    seeds = seeds.sort_values("rank_in_gene").head(N_SEEDS)
    if len(seeds) != N_SEEDS:
        stop("%s has %d seeds" % (gene, len(seeds)))
    calc = seeds[["r_sift", "r_cadd", "r_am"]].max(axis=1) - seeds[["r_sift", "r_cadd", "r_am"]].min(axis=1)
    if (calc - seeds["disagreement"]).abs().max() > 5e-4:
        stop("disagreement column is not max-min of the three ranks for %s" % gene)
    old_seeds = old[(old["gene"] == gene) & (old["role"] == "seed")]["VariationID"].tolist()
    if seeds["VariationID"].tolist() != old_seeds:
        stop("%s seeds %s differ from the old table's %s" % (gene, seeds["VariationID"].tolist(), old_seeds))
    for _, r in seeds.iterrows():
        rows.append(r)
    for role, asc in [("anchor_pathogenic", False), ("anchor_benign", True)]:
        a = g[g["role"] == role].copy()
        if a.empty:
            stop("%s has no %s rows" % (gene, role))
        a["VID_int"] = a["VariationID"].astype(int)
        a["tool_consistency"] = a.apply(lambda r: consistency(r, role, True), axis=1)
        a["consistency_old_rule"] = a.apply(lambda r: consistency(r, role, False), axis=1)
        a["Dkey"] = a["D"] if asc else -a["D"]
        a = a.sort_values(["tool_consistency", "Dkey", "VID_int"], ascending=[False, True, True])
        before = len(a)
        a = a.drop_duplicates("residue", keep="first")
        print("\n%s %s: %d anchors in file, %d distinct residues; top 3 under the strict rule:" % (gene, role, before, len(a)))
        print(a[["VariationID", "substitution_label", "D", "sift_score", "cadd_phred_max", "am_pathogenicity",
                 "tool_consistency", "consistency_old_rule"]].head(3).to_string(index=False))
        o = old[(old["gene"] == gene) & (old["role"] == role)]
        new_id = a.iloc[0]["VariationID"]
        print("  OLD ANCHOR %s | NEW ANCHOR %s (%s)" % (
            o["VariationID"].tolist(), new_id, a.iloc[0]["substitution_label"]),
            "-> UNCHANGED" if o["VariationID"].tolist() == [new_id] else "-> CHANGED")
        rows.append(a.iloc[0])

out = pd.DataFrame(rows).reset_index(drop=True)
if out.groupby("gene").size().tolist() != [5, 5]:
    stop("expected 5 rows per gene")


def note(r):
    if r["role"] == "seed":
        rk = {n: r[c] for n, c in TOOLS}
        hi, lo = max(rk, key=rk.get), min(rk, key=rk.get)
        return "%s rank %.3f vs %s rank %.3f" % (hi, rk[hi], lo, rk[lo])
    return "anchor, %d of 3 tools agree with label; no pool ranks; SIFT %.2f, CADD %.1f, AM %.3f" % (
        r["tool_consistency"], r["sift_score"], r["cadd_phred_max"], r["am_pathogenicity"])


out["specific_disagreement"] = out.apply(note, axis=1)
out["sift_zero_tie"] = out["sift_score"].apply(lambda x: "yes" if x == 0 else "no")
out["tool_consistency"] = out["tool_consistency"].apply(lambda x: "" if pd.isna(x) else str(int(x)))

# T1 join (logic of m2m_projectc_cases_t1_v2.py)
v["ref"] = v["ref"].map(lambda x: AA.get(x, x))
v["alt"] = v["alt"].map(lambda x: AA.get(x, x))
v["pos_i"] = pd.to_numeric(v["pos"], errors="coerce").astype("Int64")
for gene in ["BRCA1", "TP53"]:
    if int((v["gene"] == gene).sum()) == 0:
        stop("variants file has zero rows for %s" % gene)
vk = v.rename(columns={"D": "D_reclass", "arm": "reclass_arm", "T1": "T1_class"})[
    ["gene", "ref", "pos_i", "alt", "T1_class", "reclass_arm", "D_reclass"]]
cp = out["substitution_label"].astype(str).str.extract(r"^([A-Z])(\d+)([A-Z])$")
out["ref"], out["alt"], out["pos_i"] = cp[0], cp[2], pd.to_numeric(cp[1]).astype("Int64")
print("\ncase rows whose label is not ref+position+alt (cannot be joined):", int(cp[0].isna().sum()))
out = out.merge(vk, on=["gene", "ref", "pos_i", "alt"], how="left")
n_match = int(out["T1_class"].notna().sum())
out["T1_class"] = out["T1_class"].fillna("not_in_T0_file")
out["reclass_arm"] = out["reclass_arm"].fillna("not_in_T0_file")
if len(out) != 10:
    stop("T1 join changed the row count to %d (duplicate keys in the variants file)" % len(out))
print("T1 MATCHES: %d of 10 case rows (old table: %d)" % (n_match, int((old["T1_class"] != "not_in_T0_file").sum())))
chk = out.merge(old[["gene", "VariationID", "T1_class", "reclass_arm"]], on=["gene", "VariationID"], suffixes=("", "_old"))
if ((chk["T1_class"] != chk["T1_class_old"]) | (chk["reclass_arm"] != chk["reclass_arm_old"])).any():
    stop("T1 result differs from the old table for a variant it already holds")
out = out[COLS]
out.to_csv(OUT, sep="\t", index=False, float_format="%.4f")
print("\nROWS WRITTEN: %d -> %s" % (len(out), OUT))
print(out[["gene", "role", "VariationID", "substitution_label", "D", "sift_score", "cadd_phred_max",
           "am_pathogenicity", "tool_consistency", "T1_class"]].to_string(index=False))
print("sha256 seed:", sha(SEED))
print("sha256 variants:", sha(VARS))
print("sha256 old table:", sha(OLD))
print("sha256 output:", sha(OUT))


def git(*a):
    return subprocess.run(["git"] + list(a), capture_output=True, text=True)


files = ["m2m_projectc_cases_strict_v1.py", OUT]
msg = "Day 96: Project C case table rebuilt under strict SIFT (< 0.05), with T1 join"
pre = git("diff", "--cached", "--name-only").stdout.split()
if pre:
    print("STOP before staging: other files are already staged: %s. Nothing committed." % pre)
    sys.exit(1)
git("add", *files)
print(git("diff", "--cached", "--stat").stdout)
if input("Commit these files? [y/N] ").strip().lower() != "y":
    git("reset", "-q", "HEAD", "--", *files)
    print("Not committed; files unstaged.")
    sys.exit(0)
r = git("commit", "-m", msg)
print(r.stdout, r.stderr)
print(git("log", "-1", "--format=%h %ci %s").stdout)