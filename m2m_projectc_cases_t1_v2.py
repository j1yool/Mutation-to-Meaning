"""
m2m_projectc_cases_t1_v3.py (Day 94). T1 join with a validity check.
Question: is the zero match a join bug or a real absence (current-ClinVar seeds vs the 159 T0 variants)?
Test: join ALL 42 rows of m2m_projectc_seed_v2.tsv (30 seeds, 12 anchors), not only the 10 case rows.
Reads : m2m_projectc_seed_v2.tsv, m2m_projectc_cases_v1.tsv, m2m_reclass_run_v1_variants.tsv
Writes: m2m_projectc_cases_v2.tsv (always; T1 = not_in_T0_file where there is no match), m2m_projectc_join_check_v1.tsv
"""
import sys
import pandas as pd

AA = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H",
      "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
      "Tyr": "Y", "Val": "V"}
seed = pd.read_csv("m2m_projectc_seed_v2.tsv", sep="\t", dtype={"VariationID": str})
cases = pd.read_csv("m2m_projectc_cases_v1.tsv", sep="\t", dtype={"VariationID": str})
v = pd.read_csv("m2m_reclass_run_v1_variants.tsv", sep="\t", dtype=str)
for col in ["gene", "ref", "pos", "alt", "T1", "arm", "D"]:
    if col not in v.columns:
        sys.exit("STOP: column %s missing; columns are %s" % (col, list(v.columns)))
v["ref"] = v["ref"].map(lambda x: AA.get(x, x))
v["alt"] = v["alt"].map(lambda x: AA.get(x, x))
v["pos"] = pd.to_numeric(v["pos"], errors="coerce").astype("Int64")
print("VARIANTS FILE: %d rows; genes %s; pos range %s-%s" % (len(v), v["gene"].value_counts().to_dict(), v["pos"].min(), v["pos"].max()))
print("variants-file keys, first 3:", v[["gene", "ref", "pos", "alt"]].head(3).values.tolist())

seed["pos_i"] = pd.to_numeric(seed["pos"], errors="coerce").fillna(pd.to_numeric(seed["protein_start"], errors="coerce")).astype(int)
sp = seed["amino_acids"].str.split("/", expand=True)
seed["ref"], seed["alt"] = sp[0], sp[1]
print("seed-table keys, first 3:", seed[["gene", "ref", "pos_i", "alt"]].head(3).values.tolist())
vk = v.rename(columns={"pos": "pos_i", "D": "D_reclass"})[["gene", "ref", "pos_i", "alt", "T1", "arm", "D_reclass"]]
vk["pos_i"] = vk["pos_i"].astype("Int64")
seed["pos_i"] = seed["pos_i"].astype("Int64")
j = seed.merge(vk, on=["gene", "ref", "pos_i", "alt"], how="left")
hit = j[j["T1"].notna()].copy()
print("EXACT MATCHES (gene, ref, pos, alt) among all 42 seed-table rows: %d" % len(hit))
if len(hit):
    hit["D_matches"] = (pd.to_numeric(hit["D_reclass"], errors="coerce") - hit["D"]).abs() < 5e-4
    print(hit[["gene", "role", "ref", "pos_i", "alt", "D", "D_reclass", "D_matches", "T1", "arm"]].to_string(index=False))
    print("D_matches all True:", bool(hit["D_matches"].all()))
# position-only overlap, to separate a key problem from a real absence
pj = seed.merge(vk, on=["gene", "pos_i"], how="inner", suffixes=("", "_v"))
print("POSITION-ONLY OVERLAP (same gene and residue): %d pairs" % len(pj))
if len(pj):
    print(pj[["gene", "role", "ref", "pos_i", "alt", "ref_v", "alt_v", "D", "D_reclass"]].head(12).to_string(index=False))

# case table: the 10 rows
cases["pos_i"] = cases["residue"].astype("Int64")
cp = cases["substitution_label"].str.extract(r"^([A-Z])(\d+)([A-Z])$")
cases["ref"], cases["alt"] = cp[0], cp[2]
m = cases.merge(vk, on=["gene", "ref", "pos_i", "alt"], how="left")
m["T1"] = m["T1"].fillna("not_in_T0_file")
m["arm"] = m["arm"].fillna("not_in_T0_file")
m = m.rename(columns={"T1": "T1_class", "arm": "reclass_arm"}).drop(columns=["T1_outcome", "ref", "alt", "pos_i"])
m.to_csv("m2m_projectc_cases_v2.tsv", sep="\t", index=False, float_format="%.4f")
print("CASE ROWS WITH A T1 MATCH: %d of %d -> m2m_projectc_cases_v2.tsv" % ((m["T1_class"] != "not_in_T0_file").sum(), len(m)))
print(m[["gene", "role", "substitution_label", "T1_class", "reclass_arm"]].to_string(index=False))
j[["gene", "role", "VariationID", "ref", "pos_i", "alt", "T1", "arm", "D", "D_reclass"]].to_csv(
    "m2m_projectc_join_check_v1.tsv", sep="\t", index=False, float_format="%.4f")