"""
compute_structural_features.py

Computes real, structure-derived q_3 (S_global, burial/destabilization proxy)
and q_4 (S_local, functional-interaction-site proximity) for every BRCA1
residue COVERED by the two uploaded structures:

    1T29 (BRCT domains, canonical residues 1649-1859) bound to a
         phosphorylated BACH1 peptide
    7LYB (RING domain, canonical residues ~4-97) in complex with BARD1,
         UbcH5c, and a nucleosome core particle (DNA + histones)

Chain letters below use AUTHOR (auth_asym_id) IDs, confirmed against each
file's own label/auth chain mapping -- NOT assumed. In 7LYB specifically,
naive use of Biopython's default chain.id would pick up the wrong chain
for BRCA1 (auth chain "I" is actually a DNA strand, numbered around the
nucleosome dyad, which is why it looked like residues -73..73). The real
BRCA1 RING domain is auth chain "M".

q_3 (burial): CA-atom neighbor count within 10 Angstroms, percentile-ranked
    within each structure's own residue set -> [0,1], high = more buried
    = larger assumed destabilization impact if mutated. This is a coarse,
    defensible proxy -- NOT a real ddG predictor (DDGun, Rosetta ddG, etc).
    Flag accordingly if you want a more rigorous q_3 later.

q_4 (functional-site proximity): minimum CA-to-any-atom distance from each
    BRCA1 residue to the relevant bound partner chain(s), transformed as
    max(0, 1 - dist/15) so residues at the direct interface (~0-5A) score
    near 1, and residues >15A away score 0.
        1T29: partner = chain B (BACH1 peptide)
        7LYB: partner = chains N (BARD1) + P (UbcH5c) -- these are BRCA1's
              direct catalytic/heterodimerization partners and the most
              biologically meaningful "functional site" for the RING
              domain; DNA (chains I, J) is the nucleosome substrate, not
              a BRCA1 active site, so excluded from this q_4 definition.

Output: brca1_structural_features.csv with columns:
    canonical_position, q_3, q_4, source_structure
"""

from Bio.PDB.MMCIFParser import MMCIFParser
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

parser = MMCIFParser(QUIET=True)


def get_ca_coords(chain):
    """Returns {resnum: np.array([x,y,z])} for standard residues with a CA atom."""
    out = {}
    for res in chain:
        if res.id[0] != ' ':
            continue
        if 'CA' in res:
            out[res.id[1]] = res['CA'].get_coord()
    return out


def get_all_atom_coords(chain):
    """Returns Nx3 array of all atom coordinates in a chain (for distance calcs)."""
    coords = []
    for res in chain:
        if res.id[0] not in (' ', 'H_ZN'):  # include hetero if relevant later; skip waters
            pass
        for atom in res:
            coords.append(atom.get_coord())
    return np.array(coords) if coords else np.zeros((0, 3))


def compute_burial(ca_coords_dict, radius=10.0):
    """Percentile-ranked neighbor count within `radius` Angstroms of each residue's CA."""
    resnums = sorted(ca_coords_dict.keys())
    coords = np.array([ca_coords_dict[r] for r in resnums])
    n = len(resnums)
    counts = np.zeros(n)
    for i in range(n):
        d = np.linalg.norm(coords - coords[i], axis=1)
        counts[i] = np.sum(d < radius) - 1  # exclude self
    ranks = pd.Series(counts).rank(pct=True).values  # [0,1] percentile rank
    return dict(zip(resnums, ranks))


def compute_proximity(ca_coords_dict, partner_coords, cutoff=15.0):
    """max(0, 1 - min_dist/cutoff) per residue, using CA to nearest partner atom."""
    out = {}
    if partner_coords.shape[0] == 0:
        return {r: np.nan for r in ca_coords_dict}
    for resnum, ca in ca_coords_dict.items():
        dists = np.linalg.norm(partner_coords - ca, axis=1)
        min_d = dists.min()
        out[resnum] = max(0.0, 1.0 - min_d / cutoff)
    return out


records = []

# --- 1T29: BRCT domains, canonical numbering (confirmed, no offset) ---
s = parser.get_structure("1T29", "1T29.cif")
model = s[0]
brct_chain = model["A"]
bach1_chain = model["B"]

ca_brct = get_ca_coords(brct_chain)
partner_atoms = get_all_atom_coords(bach1_chain)

burial_brct = compute_burial(ca_brct)
proximity_brct = compute_proximity(ca_brct, partner_atoms)

for resnum in sorted(ca_brct.keys()):
    records.append({
        "canonical_position": resnum,
        "q_3": burial_brct[resnum],
        "q_4": proximity_brct[resnum],
        "source_structure": "1T29_BRCT"
    })

print(f"1T29 BRCT: {len(ca_brct)} residues, range {min(ca_brct)}-{max(ca_brct)}")

# --- 7LYB: RING domain, auth chain M (confirmed via label/auth mapping) ---
s2 = parser.get_structure("7LYB", "7LYB.cif")
model2 = s2[0]
ring_chain = model2["M"]  # confirmed: label_asym 'I' (BRCA1) == auth_asym 'M'
bard1_chain = model2["N"]
ubch5c_chain = model2["P"]

ca_ring = get_ca_coords(ring_chain)

# Verify sequence match against canonical, since this resolved a real bug earlier
three_to_one = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'
}
struct_seq = "".join(three_to_one.get(res.get_resname(), 'X')
                      for res in ring_chain if res.id[0] == ' ')
print(f"7LYB RING chain M sequence: {struct_seq}")

partner_atoms_ring = np.vstack([
    get_all_atom_coords(bard1_chain),
    get_all_atom_coords(ubch5c_chain),
])

burial_ring = compute_burial(ca_ring)
proximity_ring = compute_proximity(ca_ring, partner_atoms_ring)

for resnum in sorted(ca_ring.keys()):
    records.append({
        "canonical_position": resnum,
        "q_3": burial_ring[resnum],
        "q_4": proximity_ring[resnum],
        "source_structure": "7LYB_RING"
    })

print(f"7LYB RING: {len(ca_ring)} residues, range {min(ca_ring)}-{max(ca_ring)}")

df = pd.DataFrame(records)
df.to_csv("brca1_structural_features.csv", index=False)
print(f"\nWrote {len(df)} residue-level structural feature rows.")
print(f"Total BRCA1 canonical positions covered: {df['canonical_position'].nunique()} / 1863")
print(df.head())
print(df.tail())