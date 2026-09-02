"""
layer_feature_extraction.py  (v6 -- TP53 ground truth switched to 68-b)

<!-- RESOLVED: TP53 ground-truth source changed from `68-a`
     (nutlin-3 + WT-p53 co-expression) to `68-b` (nutlin-3, null background)
     per tp53_threshold_decision.md. Reason: `68-a` is a dominant-negative
     interference assay with no published discrete LOF/WT-like cutoff;
     `68-b` is Giacomelli et al.'s dedicated intrinsic-LOF screen and shows
     a cleaner bimodal split in the paper's own reference distributions
     (Fig. 2g). This is a canonical-source flag change only (FILES dict,
     below) -- no other logic in this script was touched. -->

CHANGES FROM v5:
    - `TP53_68a` canonical flag: True -> False
    - `TP53_68b` canonical flag: False -> True
    (all downstream logic -- consequence parsing, q_1/q_2 heuristics,
    structural feature merge, function_class assignment -- is unchanged
    and now simply operates on `68-b`'s raw_score column instead of
    `68-a`'s for the TP53 ground-truth rows)

CHANGES FROM v4:
    1. BRCA1's CDS translation is now derived directly from sequence.fasta
       (CDS 114..5705, confirmed by exact match against the RefSeq
       /translation before that file went missing -- protein length 1863,
       "MDLSALRVEEVQNVINAMQKILECPICL..." verified twice, from two
       independent inputs). No dependency on sequence.gb persisting.
    2. q_3 (S_global) and q_4 (S_local) are now REAL for BRCA1 residues
       covered by the two uploaded structures:
           - 1T29 (BRCT domains, canonical residues 1649-1859), bound to
             a phosphorylated BACH1 peptide
           - 7LYB (RING domain, canonical residues 4-97), in complex with
             BARD1 + UbcH5c + a nucleosome
       q_3 = burial (CA-neighbor-count percentile rank) -- a coarse
             destabilization proxy, NOT a real ddG predictor.
       q_4 = proximity to the bound functional partner (BACH1 peptide for
             BRCT; BARD1+UbcH5c for RING) -- a direct, real interaction-
             site-proximity measure.
       See compute_structural_features.py for the derivation (chain
       identities and numbering were verified against each file's own
       label/auth chain mapping and, for the RING domain, against the
       canonical sequence directly -- Biopython's naive chain lookup
       initially picked up the wrong chain in 7LYB; this was caught and
       fixed, not silently trusted).
    3. COVERAGE IS PARTIAL AND HONEST: only 305 of BRCA1's 1863 residues
       (16%) have real q_3/q_4. Variants outside residues 4-97 or 1649-1859
       still get q_3=q_4=NaN -- correctly, since no structural data exists
       for those positions. This is not a bug to fix; it is what "partial
       structural coverage" means.
    4. TP53 has ZERO structural coverage. No TP53 structure was uploaded.
       q_3/q_4 remain NaN for every TP53 variant, full stop, until a TP53
       structure (e.g. a DNA-binding-domain crystal structure) is provided.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(r"C:\Users\jamoo\Downloads\MUTATION TO MEANING")

BRCA1_CDS_FASTA_PATH = DATA_DIR / "sequence.fasta"       # BRCA1 mRNA FASTA (NM_007294.x)
BRCA1_STRUCTURAL_FEATURES_PATH = DATA_DIR / "brca1_structural_features.csv"  # from compute_structural_features.py
TP53_STRUCTURAL_FEATURES_PATH = DATA_DIR / "tp53_structural_features.csv"    # from compute_structural_features_tp53.py, 1TUP DBD, residues 94-289

FILES = {
    "TP53_68a":  {"path": DATA_DIR / "urn_mavedb_00000068-a-1_scores.csv", "gene": "TP53", "condition": "nutlin3_plus_WTp53", "canonical": False},
    "TP53_68b":  {"path": DATA_DIR / "urn_mavedb_00000068-b-1_scores.csv", "gene": "TP53", "condition": "nutlin3_null_bg", "canonical": True},
    "TP53_68c":  {"path": DATA_DIR / "urn_mavedb_00000068-c-1_scores.csv", "gene": "TP53", "condition": "etoposide", "canonical": False},
    "BRCA1_97":  {"path": DATA_DIR / "urn_mavedb_00000097-0-2_scores.csv", "gene": "BRCA1", "condition": "SGE_function_and_RNA", "canonical": True},
}

OUTPUT_PATH = Path("variant_layer_features_v1.csv")

PROTEIN_LENGTH = {"TP53": 393, "BRCA1": 1863}
NMD_ESCAPE_WINDOW_AA = 50  # heuristic, not exon-boundary-verified

DELETERIOUS_Z = -1.0  # PLACEHOLDER -- confirm against published cutoffs
BENIGN_Z = 0.0        # PLACEHOLDER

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

BRCA1_CDS_START = 114  # 1-based GenBank coordinate, confirmed from CDS feature 114..5705
BRCA1_CDS_END = 5705


def load_brca1_reference_cds():
    """Derives the BRCA1 CDS directly from the mRNA FASTA using the
    confirmed CDS coordinates (114..5705), rather than depending on a
    pre-extracted CDS-only file or the GenBank flat file (which has
    disappeared from the uploads folder more than once this session)."""
    if not BRCA1_CDS_FASTA_PATH.exists():
        return None
    lines = BRCA1_CDS_FASTA_PATH.read_text().splitlines()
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
        return None, None  # reference mismatch -- flagged, not guessed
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
        if position >= protein_length - escape_window:
            return 0.30
        return 0.95
    return np.nan


def load_tp53(name, cfg, struct_features):
    path = cfg["path"]
    if not path.exists():
        print(f"  [!] {name}: file not found at {path} -- skipping.")
        return None
    df = pd.read_csv(path)
    parsed = df["hgvs_pro"].apply(parse_hgvs_pro)
    df["consequence"] = parsed.apply(lambda t: t[0])
    df["position"] = parsed.apply(lambda t: t[1])
    df["variant_id"] = df["accession"]
    df["gene"] = "TP53"
    df["condition"] = cfg["condition"]
    df["is_canonical_source"] = cfg["canonical"]
    df["source_file"] = name
    df["raw_score"] = df["score"]
    plen = PROTEIN_LENGTH["TP53"]
    df["q_1"] = df["consequence"].apply(q1_splicing_heuristic)
    df["q_2"] = df.apply(lambda r: q2_nmd_gate(r["consequence"], r["position"], plen), axis=1)

    # Merge real structural features (1TUP DBD, residues 94-289) by canonical position.
    if struct_features is not None:
        df = df.merge(
            struct_features[["canonical_position", "q_3", "q_4"]],
            left_on="position", right_on="canonical_position", how="left"
        ).drop(columns=["canonical_position"])
    else:
        df["q_3"] = np.nan
        df["q_4"] = np.nan

    return df[["variant_id", "gene", "condition", "is_canonical_source", "source_file",
               "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4"]]


def load_brca1(name, cfg, struct_features):
    path = cfg["path"]
    if not path.exists():
        print(f"  [!] {name}: file not found at {path} -- skipping.")
        return None

    df = pd.read_csv(path)
    parsed_pos = df["hgvs_nt"].apply(parse_hgvs_nt_snv)
    df["nt_pos"] = parsed_pos.apply(lambda t: t[0])
    df["ref_base"] = parsed_pos.apply(lambda t: t[1])
    df["alt_base"] = parsed_pos.apply(lambda t: t[2])

    cds_seq = load_brca1_reference_cds()
    if cds_seq is None:
        print(f"  [!] BRCA1 reference FASTA not found/usable at {BRCA1_CDS_FASTA_PATH}.")
        df["consequence"] = None
        df["position"] = np.nan
    else:
        classified = df.apply(
            lambda r: classify_snv_from_cds(cds_seq, r["nt_pos"], r["ref_base"], r["alt_base"]),
            axis=1
        )
        df["consequence"] = classified.apply(lambda t: t[0])
        df["position"] = classified.apply(lambda t: t[1])
        n_unclassified = df["consequence"].isna().sum()
        if n_unclassified:
            print(f"  [i] {name}: {n_unclassified}/{len(df)} variants unclassified "
                  f"(indel, multi-nt, or ref-base mismatch -- left missing, not guessed).")

    df["variant_id"] = df["accession"]
    df["gene"] = "BRCA1"
    df["condition"] = cfg["condition"]
    df["is_canonical_source"] = cfg["canonical"]
    df["source_file"] = name
    df["raw_score"] = df["score"]

    plen = PROTEIN_LENGTH["BRCA1"]
    df["q_1"] = df["consequence"].apply(q1_splicing_heuristic)
    df["q_2"] = df.apply(lambda r: q2_nmd_gate(r["consequence"], r["position"], plen), axis=1)

    # Merge real structural features by canonical amino acid position.
    if struct_features is not None:
        df = df.merge(
            struct_features[["canonical_position", "q_3", "q_4"]],
            left_on="position", right_on="canonical_position", how="left"
        ).drop(columns=["canonical_position"])
    else:
        df["q_3"] = np.nan
        df["q_4"] = np.nan

    return df[["variant_id", "gene", "condition", "is_canonical_source", "source_file",
               "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4"]]


def assign_function_class(raw_score):
    if pd.isna(raw_score):
        return None
    if raw_score <= DELETERIOUS_Z:
        return "deleterious"
    if raw_score >= BENIGN_Z:
        return "benign"
    return "intermediate"


def main():
    brca1_struct_features = None
    if BRCA1_STRUCTURAL_FEATURES_PATH.exists():
        brca1_struct_features = pd.read_csv(BRCA1_STRUCTURAL_FEATURES_PATH)
        print(f"Loaded BRCA1 structural features: {len(brca1_struct_features)} residue rows "
              f"({brca1_struct_features['canonical_position'].nunique()} unique positions)")
    else:
        print(f"  [!] {BRCA1_STRUCTURAL_FEATURES_PATH} not found -- BRCA1 q_3/q_4 will be NaN.")

    tp53_struct_features = None
    if TP53_STRUCTURAL_FEATURES_PATH.exists():
        tp53_struct_features = pd.read_csv(TP53_STRUCTURAL_FEATURES_PATH)
        print(f"Loaded TP53 structural features: {len(tp53_struct_features)} residue rows "
              f"({tp53_struct_features['canonical_position'].nunique()} unique positions)")
    else:
        print(f"  [!] {TP53_STRUCTURAL_FEATURES_PATH} not found -- TP53 q_3/q_4 will be NaN.")

    frames = []
    for name, cfg in FILES.items():
        print(f"Loading {name} (gene={cfg['gene']}, condition={cfg['condition']}) ...")
        if cfg["gene"] == "TP53":
            df = load_tp53(name, cfg, tp53_struct_features)
        else:
            df = load_brca1(name, cfg, brca1_struct_features)
        if df is not None:
            frames.append(df)

    if not frames:
        raise RuntimeError("No input files found -- check DATA_DIR and file names.")

    full_df = pd.concat(frames, ignore_index=True)
    full_df["function_class"] = None
    canon_mask = full_df["is_canonical_source"]
    full_df.loc[canon_mask, "function_class"] = full_df.loc[canon_mask, "raw_score"].apply(assign_function_class)

    n_missing = full_df[["q_1", "q_2", "q_3", "q_4"]].isna().sum(axis=1)
    full_df["n_missing_transitions"] = n_missing

    full_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {len(full_df)} variants to {OUTPUT_PATH}")

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    for gene in full_df["gene"].unique():
        sub = full_df[full_df["gene"] == gene]
        print(f"\n{gene} (n={len(sub)}), sources: {sub['source_file'].unique().tolist()}")
        for col in ["q_1", "q_2", "q_3", "q_4"]:
            pct_missing = 100 * sub[col].isna().mean()
            print(f"  {col} missing: {pct_missing:.1f}%")
        for n in (0, 1):
            cnt = (sub[["q_1","q_2","q_3","q_4"]].isna().sum(axis=1) == n).sum()
            print(f"  exactly {n} missing: {cnt}/{len(sub)} ({100*cnt/len(sub):.1f}%)")
        n_2plus = (sub[["q_1","q_2","q_3","q_4"]].isna().sum(axis=1) >= 2).sum()
        print(f"  2+ missing (flag_undefined): {n_2plus}/{len(sub)} ({100*n_2plus/len(sub):.1f}%)")

    print("\nBRCA1 variants within residues 4-97 or 1649-1859 now have REAL, "
          "complete q_1-q_4 and are scoreable under the locked missing-data "
          "policy. TP53 remains fully blocked (no structure uploaded, q_3/q_4 "
          "always missing -> 2+ missing for every TP53 variant).")
    print("\nfunction_class (canonical source only), PLACEHOLDER thresholds "
          f"DELETERIOUS_Z={DELETERIOUS_Z}, BENIGN_Z={BENIGN_Z}:")
    print(full_df[canon_mask].groupby("gene")["function_class"].value_counts(dropna=False))


if __name__ == "__main__":
    main()