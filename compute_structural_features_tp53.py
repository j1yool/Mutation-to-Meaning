"""
compute_structural_features_tp53.py

Computes real q_3 (burial) and q_4 (DNA-contact proximity) for TP53
residues covered by 1TUP (Cho, Gorina, Jeffrey & Pavletich 1994): the p53
DNA-binding domain bound to a DNA target site, canonical residues 94-289.

Chain identity confirmed via label/auth mapping (not assumed):
    auth chain A = p53 protein copy 1 (canonical residues 94-289, most complete)
    auth chains E, F = the two DNA strands
    Three near-identical p53 copies exist (A, B, C) in this asymmetric unit;
    chain A is used since it has the widest resolved range (94-289).

q_3: same burial proxy as BRCA1 (CA-neighbor count within 10A, percentile
     ranked within this structure's own residues).
q_4: proximity to DNA (auth chains E+F) -- this is p53's actual functional
     site (sequence-specific DNA binding), a more direct "functional site"
     match than an arbitrary protein-protein interface would be.

Output: tp53_structural_features.csv (canonical_position, q_3, q_4, source_structure)
"""

from Bio.PDB.MMCIFParser import MMCIFParser
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

parser = MMCIFParser(QUIET=True)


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


s = parser.get_structure("1TUP", "1TUP.cif")
model = s[0]

dbd_chain = model["A"]     # p53 DBD, most complete copy, canonical numbering confirmed
dna_e = model["E"]
dna_f = model["F"]

ca_dbd = get_ca_coords(dbd_chain)
dna_atoms = np.vstack([get_all_atom_coords(dna_e), get_all_atom_coords(dna_f)])

burial = compute_burial(ca_dbd)
proximity = compute_proximity(ca_dbd, dna_atoms)

records = []
for resnum in sorted(ca_dbd.keys()):
    records.append({
        "canonical_position": resnum,
        "q_3": burial[resnum],
        "q_4": proximity[resnum],
        "source_structure": "1TUP_DBD"
    })

df = pd.DataFrame(records)
df.to_csv("tp53_structural_features.csv", index=False)
print(f"TP53 DBD: {len(ca_dbd)} residues, range {min(ca_dbd)}-{max(ca_dbd)}")
print(f"Wrote {len(df)} rows. Coverage: {df['canonical_position'].nunique()} / 393 TP53 residues.")
print(df.head())
print(df.tail())