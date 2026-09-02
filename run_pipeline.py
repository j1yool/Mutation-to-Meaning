"""
run_pipeline.py

Single consolidated entry point for the Mutation-to-Meaning Distance
pipeline: structural feature computation (BRCA1 + TP53) -> layer feature
extraction (q_1-q_4) -> D(mu) aggregate metric + sign-convention check.

USAGE:
    python run_pipeline.py --data-dir "C:/path/to/your/data/folder"

If --data-dir is omitted, defaults to the folder this script itself is
sitting in (so if all your files are next to run_pipeline.py, you can just
run `python run_pipeline.py` with no arguments).

EVERY file path in this script is built from ONE data_dir variable set at
the top of main(). There is no other place a bare filename like "1T29.cif"
gets used on its own -- that inconsistency (compute_structural_features.py
using bare relative filenames while layer_feature_extraction.py used a
separate hardcoded DATA_DIR) was the actual bug behind your last two
errors. This file fixes that by construction: one argument, used
everywhere, checked up front.

REQUIRED FILES in --data-dir (exact names):
    sequence.fasta                          (BRCA1 mRNA, NM_007294.x)
    1T29.cif                                (BRCA1 BRCT domains, unzipped)
    7LYB.cif                                (BRCA1 RING domain, unzipped)
    1TUP.cif                                (TP53 DNA-binding domain, unzipped)
    urn_mavedb_00000068-a-1_scores.csv      (TP53, Giacomelli, nutlin3+WTp53)
    urn_mavedb_00000097-0-2_scores.csv      (BRCA1, Findlay, SGE)

Optional (loaded if present, skipped with a note if not):
    urn_mavedb_00000068-b-1_scores.csv      (TP53, nutlin3 null background)
    urn_mavedb_00000068-c-1_scores.csv      (TP53, etoposide)

OUTPUTS (written to --data-dir):
    brca1_structural_features.csv
    tp53_structural_features.csv
    variant_layer_features_v1.csv
    variant_distance_scores_v1.csv

REQUIRES: pandas, numpy, biopython (`pip install biopython` in your
genomics conda env if you see "ModuleNotFoundError: No module named 'Bio'").
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

STANDARD_CODON_TABLE = {
    'TTT':'F','TTC':'F','TTA':'L','TTG':'L','CTT':'L','CTC':'L','CTA':'L','CTG':'L',
    'ATT':'I','ATC':'I','ATA':'I','ATG':'M','GTT':'V','GTC':'V','GTA':'V','GTG':'V',
    'TCT':'S','TCC':'S','TCA':'S','TCG':'S','CCT':'P','CCC':'P','CCA':'P','CCG':'P',
    'ACT':'T','ACC':'T','ACA':'T','ACG':'T','GCT':'A','GCC':'A','GCA':'A','GCG':'A',
    'TAT':'Y','TAC':'Y','TAA':'*','TAG':'*','CAT':'H','CAC':'H','CAA':'Q','CAG':'Q',
    'AAT':'N','AAC':'N','AAA':'K','AAG':'K','GAT':'D','GAC':'D','GAA':'E','GAG':'E',
    'TGT':'C','TGC':'C','TGA':'*','TGG':'W','CGT':'R','CGC':'R','CGA':'R','CGG':'R',
    'AGT':'S','AGC':'S','AGA':'R','AGG':'R','GGT':'G','GGC':'G','GGA':'G','GGG':'G',
}
THREE_TO_ONE = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'
}

PROTEIN_LENGTH = {"TP53": 393, "BRCA1": 1863}
NMD_ESCAPE_WINDOW_AA = 50
BRCA1_CDS_START = 114   # 1-based, confirmed from GenBank CDS feature 114..5705
BRCA1_CDS_END = 5705
DELETERIOUS_Z = -1.0    # PLACEHOLDER -- confirm against published cutoffs
BENIGN_Z = 0.0          # PLACEHOLDER
O_MAX = 50.0
Q_COLS = ["q_1", "q_2", "q_3", "q_4"]


# =============================================================================
# PRE-FLIGHT CHECK
# =============================================================================

REQUIRED_FILES = [
    "sequence.fasta", "1T29.cif", "7LYB.cif", "1TUP.cif",
    "urn_mavedb_00000068-a-1_scores.csv", "urn_mavedb_00000097-0-2_scores.csv",
]
OPTIONAL_FILES = ["urn_mavedb_00000068-b-1_scores.csv", "urn_mavedb_00000068-c-1_scores.csv"]


def preflight_check(data_dir: Path):
    print(f"Data directory: {data_dir.resolve()}")
    missing = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing:
        print("\n[STOP] Missing required file(s) in --data-dir:")
        for f in missing:
            print(f"    - {f}")
        print(f"\nAll required files must sit directly inside: {data_dir.resolve()}")
        print("(.cif files must be unzipped -- if you only have .cif.gz, extract first.)")
        sys.exit(1)
    for f in OPTIONAL_FILES:
        if not (data_dir / f).exists():
            print(f"  [i] optional file not present, will skip: {f}")
    print("All required files found.\n")


# =============================================================================
# STEP 1: STRUCTURAL FEATURES (BRCA1: 1T29 + 7LYB, TP53: 1TUP)
# =============================================================================

def get_ca_coords(chain):
    out = {}
    for res in chain:
        if res.id[0] != ' ':
            continue
        if 'CA' in res:
            out[res.id[1]] = res['CA'].get_coord()
    return out


def get_all_atom_coords(chain):
    coords = []
    for res in chain:
        for atom in res:
            coords.append(atom.get_coord())
    return np.array(coords) if coords else np.zeros((0, 3))


def compute_burial(ca_coords_dict, radius=10.0):
    resnums = sorted(ca_coords_dict.keys())
    coords = np.array([ca_coords_dict[r] for r in resnums])
    n = len(resnums)
    counts = np.zeros(n)
    for i in range(n):
        d = np.linalg.norm(coords - coords[i], axis=1)
        counts[i] = np.sum(d < radius) - 1
    ranks = pd.Series(counts).rank(pct=True).values
    return dict(zip(resnums, ranks))


def compute_proximity(ca_coords_dict, partner_coords, cutoff=15.0):
    out = {}
    if partner_coords.shape[0] == 0:
        return {r: np.nan for r in ca_coords_dict}
    for resnum, ca in ca_coords_dict.items():
        dists = np.linalg.norm(partner_coords - ca, axis=1)
        out[resnum] = max(0.0, 1.0 - dists.min() / cutoff)
    return out


def compute_brca1_structural_features(data_dir: Path):
    from Bio.PDB.MMCIFParser import MMCIFParser
    parser = MMCIFParser(QUIET=True)
    records = []

    # 1T29: BRCT domains, canonical numbering (auth==label, confirmed)
    s = parser.get_structure("1T29", str(data_dir / "1T29.cif"))
    model = s[0]
    ca_brct = get_ca_coords(model["A"])
    partner_atoms = get_all_atom_coords(model["B"])  # BACH1 peptide
    burial = compute_burial(ca_brct)
    proximity = compute_proximity(ca_brct, partner_atoms)
    for resnum in sorted(ca_brct.keys()):
        records.append({"canonical_position": resnum, "q_3": burial[resnum],
                         "q_4": proximity[resnum], "source_structure": "1T29_BRCT"})
    print(f"  1T29 BRCT: {len(ca_brct)} residues, range {min(ca_brct)}-{max(ca_brct)}")

    # 7LYB: RING domain. CONFIRMED auth chain M == BRCA1 (label 'I'), NOT
    # Biopython's naively-lettered chain "I" (that's actually a DNA strand).
    s2 = parser.get_structure("7LYB", str(data_dir / "7LYB.cif"))
    model2 = s2[0]
    ca_ring = get_ca_coords(model2["M"])
    partner_atoms_ring = np.vstack([
        get_all_atom_coords(model2["N"]),  # BARD1
        get_all_atom_coords(model2["P"]),  # UbcH5c
    ])
    burial_ring = compute_burial(ca_ring)
    proximity_ring = compute_proximity(ca_ring, partner_atoms_ring)
    for resnum in sorted(ca_ring.keys()):
        records.append({"canonical_position": resnum, "q_3": burial_ring[resnum],
                         "q_4": proximity_ring[resnum], "source_structure": "7LYB_RING"})
    print(f"  7LYB RING: {len(ca_ring)} residues, range {min(ca_ring)}-{max(ca_ring)}")

    df = pd.DataFrame(records)
    out_path = data_dir / "brca1_structural_features.csv"
    df.to_csv(out_path, index=False)
    print(f"  Wrote {out_path.name}: {len(df)} rows, {df['canonical_position'].nunique()}/1863 BRCA1 residues covered")
    return df


def compute_tp53_structural_features(data_dir: Path):
    from Bio.PDB.MMCIFParser import MMCIFParser
    parser = MMCIFParser(QUIET=True)

    s = parser.get_structure("1TUP", str(data_dir / "1TUP.cif"))
    model = s[0]
    ca_dbd = get_ca_coords(model["A"])   # p53 DBD, most complete copy, canonical numbering confirmed
    dna_atoms = np.vstack([get_all_atom_coords(model["E"]), get_all_atom_coords(model["F"])])
    burial = compute_burial(ca_dbd)
    proximity = compute_proximity(ca_dbd, dna_atoms)

    records = [{"canonical_position": r, "q_3": burial[r], "q_4": proximity[r],
                "source_structure": "1TUP_DBD"} for r in sorted(ca_dbd.keys())]
    df = pd.DataFrame(records)
    out_path = data_dir / "tp53_structural_features.csv"
    df.to_csv(out_path, index=False)
    print(f"  1TUP DBD: {len(ca_dbd)} residues, range {min(ca_dbd)}-{max(ca_dbd)}")
    print(f"  Wrote {out_path.name}: {len(df)} rows, {df['canonical_position'].nunique()}/393 TP53 residues covered")
    return df


# =============================================================================
# STEP 2: LAYER FEATURE EXTRACTION (q_1..q_4 per variant)
# =============================================================================

def load_brca1_reference_cds(data_dir: Path):
    fasta_path = data_dir / "sequence.fasta"
    lines = fasta_path.read_text().splitlines()
    mrna = "".join(l.strip() for l in lines if not l.startswith(">")).upper()
    if len(mrna) < BRCA1_CDS_END:
        return None
    return mrna[BRCA1_CDS_START - 1:BRCA1_CDS_END]


def classify_snv_from_cds(cds_seq, nt_pos, ref_base, alt_base):
    if cds_seq is None or nt_pos is None or pd.isna(nt_pos) or pd.isna(ref_base) or pd.isna(alt_base):
        return None, None
    nt_pos = int(nt_pos)
    if nt_pos < 1 or nt_pos > len(cds_seq):
        return None, None
    idx0 = nt_pos - 1
    if cds_seq[idx0] != ref_base:
        return None, None
    codon_num = idx0 // 3
    codon_start = codon_num * 3
    ref_codon = cds_seq[codon_start:codon_start + 3]
    if len(ref_codon) != 3:
        return None, None
    pos_in_codon = idx0 - codon_start
    alt_codon = ref_codon[:pos_in_codon] + alt_base + ref_codon[pos_in_codon + 1:]
    ref_aa = STANDARD_CODON_TABLE.get(ref_codon)
    alt_aa = STANDARD_CODON_TABLE.get(alt_codon)
    if ref_aa is None or alt_aa is None:
        return None, None
    aa_position = codon_num + 1
    if alt_aa == ref_aa:
        return "synonymous", aa_position
    if alt_aa == "*":
        return "nonsense", aa_position
    return "missense", aa_position


def parse_hgvs_nt_snv(hgvs_nt):
    if pd.isna(hgvs_nt):
        return None, None, None
    m = re.search(r"c\.(\d+)([ACGT])>([ACGT])", str(hgvs_nt))
    if not m:
        return None, None, None
    return int(m.group(1)), m.group(2), m.group(3)


def parse_hgvs_pro(hgvs):
    if pd.isna(hgvs):
        return None, None
    m = re.match(r"p\.[A-Za-z]{3}(\d+)(=|Ter|[A-Za-z]{3})", str(hgvs))
    if not m:
        return None, None
    pos = int(m.group(1))
    suffix = m.group(2)
    if suffix == "=":
        return "synonymous", pos
    if suffix == "Ter":
        return "nonsense", pos
    return "missense", pos


def q1_splicing_heuristic(consequence):
    if consequence is None:
        return np.nan
    consequence = str(consequence).strip().lower()
    HIGH = {"splice_donor_variant", "splice_acceptor_variant", "splice_donor_5th_base_variant"}
    MODERATE = {"splice_region_variant", "splice_polypyrimidine_tract_variant"}
    LOW = {"synonymous_variant", "intron_variant", "5_prime_utr_variant", "3_prime_utr_variant"}
    if consequence in HIGH:
        return 0.90
    elif consequence in MODERATE:
        return 0.55
    elif consequence in LOW:
        return 0.05
    else:
        return 0.05  # unrecognized consequence string, treated as floor


def q2_nmd_gate(consequence, position, protein_length, escape_window=NMD_ESCAPE_WINDOW_AA):
    if consequence == "synonymous":
        return 0.02
    if consequence == "missense":
        return 0.03
    if consequence == "nonsense":
        if position is None:
            return np.nan
        return 0.30 if position >= protein_length - escape_window else 0.95
    return np.nan


def load_tp53(data_dir, name, filename, condition, canonical, struct_features):
    path = data_dir / filename
    if not path.exists():
        print(f"  [!] {name}: file not found at {path} -- skipping.")
        return None
    df = pd.read_csv(path)
    parsed = df["hgvs_pro"].apply(parse_hgvs_pro)
    df["consequence"] = parsed.apply(lambda t: t[0])
    df["position"] = parsed.apply(lambda t: t[1])
    df["variant_id"] = df["accession"]
    df["gene"] = "TP53"
    df["condition"] = condition
    df["is_canonical_source"] = canonical
    df["source_file"] = name
    df["raw_score"] = df["score"]
    plen = PROTEIN_LENGTH["TP53"]
    df["q_1"] = df["consequence"].apply(q1_splicing_heuristic)
    df["q_2"] = df.apply(lambda r: q2_nmd_gate(r["consequence"], r["position"], plen), axis=1)
    if struct_features is not None:
        df = df.merge(struct_features[["canonical_position", "q_3", "q_4"]],
                       left_on="position", right_on="canonical_position", how="left").drop(columns=["canonical_position"])
    else:
        df["q_3"] = np.nan
        df["q_4"] = np.nan
    return df[["variant_id", "gene", "condition", "is_canonical_source", "source_file",
               "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4"]]


def load_brca1(data_dir, name, filename, condition, canonical, struct_features):
    path = data_dir / filename
    if not path.exists():
        print(f"  [!] {name}: file not found at {path} -- skipping.")
        return None
    df = pd.read_csv(path)
    parsed_pos = df["hgvs_nt"].apply(parse_hgvs_nt_snv)
    df["nt_pos"] = parsed_pos.apply(lambda t: t[0])
    df["ref_base"] = parsed_pos.apply(lambda t: t[1])
    df["alt_base"] = parsed_pos.apply(lambda t: t[2])

    cds_seq = load_brca1_reference_cds(data_dir)
    classified = df.apply(lambda r: classify_snv_from_cds(cds_seq, r["nt_pos"], r["ref_base"], r["alt_base"]), axis=1)
    df["consequence"] = classified.apply(lambda t: t[0])
    df["position"] = classified.apply(lambda t: t[1])
    n_unclassified = df["consequence"].isna().sum()
    if n_unclassified:
        print(f"  [i] {name}: {n_unclassified}/{len(df)} variants unclassified (indel/multi-nt/ref-mismatch).")

    df["variant_id"] = df["accession"]
    df["gene"] = "BRCA1"
    df["condition"] = condition
    df["is_canonical_source"] = canonical
    df["source_file"] = name
    df["raw_score"] = df["score"]
    plen = PROTEIN_LENGTH["BRCA1"]
    df["q_1"] = df["consequence"].apply(q1_splicing_heuristic)
    df["q_2"] = df.apply(lambda r: q2_nmd_gate(r["consequence"], r["position"], plen), axis=1)
    if struct_features is not None:
        df = df.merge(struct_features[["canonical_position", "q_3", "q_4"]],
                       left_on="position", right_on="canonical_position", how="left").drop(columns=["canonical_position"])
    else:
        df["q_3"] = np.nan
        df["q_4"] = np.nan
    return df[["variant_id", "gene", "condition", "is_canonical_source", "source_file",
               "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4"]]


FUNCTION_CLASS_DIRECTION = {
    "nutlin3_null_bg": -1,   # TP53 68-b, canonical -- INVERTED per giacomelli_arm_mapping_audit_v1.md Sec 1.4/4
}


def assign_function_class(raw_score, condition):
    if pd.isna(raw_score):
        return None
    direction = FUNCTION_CLASS_DIRECTION.get(condition, 1)
    adjusted = raw_score * direction
    if adjusted <= DELETERIOUS_Z:
        return "deleterious"
    if adjusted >= BENIGN_Z:
        return "benign"
    return "intermediate"


def extract_layer_features(data_dir: Path, brca1_struct, tp53_struct):
    file_specs = [
        ("TP53_68a", "urn_mavedb_00000068-a-1_scores.csv", "nutlin3_plus_WTp53", False, "TP53"),
        ("TP53_68b", "urn_mavedb_00000068-b-1_scores.csv", "nutlin3_null_bg", True, "TP53"),
        ("TP53_68c", "urn_mavedb_00000068-c-1_scores.csv", "etoposide", False, "TP53"),
        ("BRCA1_97", "urn_mavedb_00000097-0-2_scores.csv", "SGE_function_and_RNA", True, "BRCA1"),
    ]
    frames = []
    for name, filename, condition, canonical, gene in file_specs:
        print(f"Loading {name} (gene={gene}, condition={condition}) ...")
        if gene == "TP53":
            df = load_tp53(data_dir, name, filename, condition, canonical, tp53_struct)
        else:
            df = load_brca1(data_dir, name, filename, condition, canonical, brca1_struct)
        if df is not None:
            frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df["function_class"] = None
    canon_mask = full_df["is_canonical_source"]
    full_df.loc[canon_mask, "function_class"] = full_df.loc[canon_mask].apply(
        lambda row: assign_function_class(row["raw_score"], row["condition"]), axis=1
    )    
    full_df["n_missing_transitions"] = full_df[Q_COLS].isna().sum(axis=1)

    out_path = data_dir / "variant_layer_features_v1.csv"
    full_df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path.name}: {len(full_df)} variants")

    for gene in full_df["gene"].unique():
        sub = full_df[full_df["gene"] == gene]
        n_complete = (sub["n_missing_transitions"] == 0).sum()
        print(f"  {gene}: {n_complete}/{len(sub)} fully scoreable ({100*n_complete/len(sub):.1f}%)")

    return full_df


# =============================================================================
# STEP 3: AGGREGATE D(mu) + SIGN-CONVENTION CHECK
# =============================================================================

def s_i(q, o_max=O_MAX):
    if pd.isna(q):
        return np.nan
    q = min(max(q, 0.0), 1.0)
    return np.log(1 + (o_max - 1) * q)


def aggregate_distance(row):
    s_vals = {c: s_i(row[c]) for c in Q_COLS}
    n_missing = sum(pd.isna(v) for v in s_vals.values())
    if n_missing >= 2:
        return np.nan, n_missing, "flag_undefined"
    available = {c: v for c, v in s_vals.items() if pd.notna(v)}
    if n_missing == 0:
        return sum(available.values()), 0, "complete"
    avg = sum(available.values()) / len(available)
    return avg * len(Q_COLS), 1, "renormalize"


def run_sign_convention_check(df, gene):
    print(f"\n{'='*70}\nSIGN CONVENTION CHECK -- {gene}\n"
          f"Prediction: deleterious -> LONGER D(mu), benign -> SHORTER D(mu)\n{'='*70}")
    sub = df[df["gene"] == gene].dropna(subset=["distance_score"])
    if sub.empty:
        print("  No scoreable variants for this gene.")
        return
    del_scores = sub[sub["function_class"] == "deleterious"]["distance_score"]
    ben_scores = sub[sub["function_class"] == "benign"]["distance_score"]
    print(f"  n deleterious: {len(del_scores)}  mean D(mu) = {del_scores.mean():.4f}" if len(del_scores) else "  n deleterious: 0")
    print(f"  n benign:      {len(ben_scores)}  mean D(mu) = {ben_scores.mean():.4f}" if len(ben_scores) else "  n benign: 0")
    if len(del_scores) and len(ben_scores):
        print(f"  Direction holds (deleterious > benign): {del_scores.mean() > ben_scores.mean()}")
    else:
        print("  INSUFFICIENT DATA to evaluate direction.")


def compute_aggregate_metric(data_dir: Path, full_df):
    results = full_df.apply(lambda r: pd.Series(aggregate_distance(r),
                             index=["distance_score", "n_missing_transitions", "policy_action"]), axis=1)
    full_df = pd.concat([full_df.drop(columns=["n_missing_transitions"]), results], axis=1)

    out_path = data_dir / "variant_distance_scores_v1.csv"
    cols = ["variant_id", "gene", "distance_score", "n_missing_transitions", "policy_action"] + \
           ([c for c in ("function_class",) if c in full_df.columns])
    full_df[cols].to_csv(out_path, index=False)
    print(f"\nWrote {out_path.name}")

    for gene in full_df["gene"].unique():
        sub = full_df[full_df["gene"] == gene]
        n = len(sub)
        n0 = (sub["policy_action"] == "complete").sum()
        n2 = (sub["policy_action"] == "flag_undefined").sum()
        print(f"{gene}: complete={n0} ({100*n0/n:.1f}%)  flag_undefined={n2} ({100*n2/n:.1f}%)")

    for gene in full_df["gene"].unique():
        run_sign_convention_check(full_df, gene)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Mutation-to-Meaning Distance pipeline, consolidated.")
    parser.add_argument("--data-dir", type=str, default=None,
                         help="Folder containing all input files. Defaults to this script's own folder.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parent
    preflight_check(data_dir)

    print("=" * 70)
    print("STEP 1: STRUCTURAL FEATURES")
    print("=" * 70)
    brca1_struct = compute_brca1_structural_features(data_dir)
    tp53_struct = compute_tp53_structural_features(data_dir)

    print("\n" + "=" * 70)
    print("STEP 2: LAYER FEATURE EXTRACTION")
    print("=" * 70)
    full_df = extract_layer_features(data_dir, brca1_struct, tp53_struct)

    print("\n" + "=" * 70)
    print("STEP 3: AGGREGATE D(mu) + SIGN-CONVENTION CHECK")
    print("=" * 70)
    compute_aggregate_metric(data_dir, full_df)

    print("\nDone. All outputs written to:", data_dir.resolve())


if __name__ == "__main__":
    main()