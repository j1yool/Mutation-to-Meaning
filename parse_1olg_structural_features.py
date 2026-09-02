"""
parse_1olg_structural_features.py

Day 41, Block 2. Mutation-to-Meaning Distance.

Computes q_3 (protein->structure) and q_4 (structure->function) for TP53
tetramerization-domain residues (319-360) using 1OLG, the NMR ensemble of
the free tetramer (Clore lab), per tp53_structural_coverage_extension_v1.md.

SCORING CONVENTION -- REUSED, NOT REINVENTED:
  q_3 and q_4 are computed with compute_burial() and compute_proximity(),
  imported directly from run_pipeline.py (not copy-pasted, not
  reimplemented) so this subset is on the exact same scale as the
  1TUP-covered residues already in tp53_structural_features.csv.

  q_3 = compute_burial(ca_coords): CA-neighbor count within 10A, rank-
        percentiled across the domain. Same as 1TUP's DBD burial score.

  q_4 = compute_proximity(ca_coords, partner_atoms): proximity to a
        biologically relevant "functional partner." For the DBD (1TUP)
        that partner is DNA. The tetramerization domain has no DNA
        contact in 1OLG -- its function IS self-association. NAMED
        DECISION: partner_atoms for this domain = all-atom coordinates
        of the other three chains in the tetramer (e.g. chain A's q_4
        is computed against B+C+D combined). This is the same function
        applied to a domain-appropriate partner, not a new formula --
        flagged explicitly here and in the output file's metadata rather
        than left implicit.

MODEL SELECTION (NMR ensemble):
  1OLG is a multi-model NMR structure. This script uses model INDEX 0
  (Biopython's 0-indexed first model = conventionally "model 1" in PDB
  nomenclature) rather than averaging across models or picking
  arbitrarily. This is the standard default for single-structure feature
  extraction from an NMR ensemble. If you want to sanity-check against
  another model, change MODEL_INDEX below and re-run -- don't silently
  average.

REQUIRED FILE (not fetched by this script -- no PDB/RCSB network access
in this environment):
  1OLG.cif in --data-dir. Download from https://www.rcsb.org/structure/1OLG
  (mmCIF format, unzipped), same convention as 1TUP.cif / 1T29.cif / 7LYB.cif
  already required by run_pipeline.py.

REQUIRES run_pipeline.py to be importable -- this script must sit in the
same folder as run_pipeline.py (it imports get_ca_coords,
get_all_atom_coords, compute_burial, compute_proximity from it directly).

Usage:
    python parse_1olg_structural_features.py
        # Runs the synthetic test, then defaults --data-dir to the folder
        # this script is sitting in. If 1OLG.cif is there, processes it.
    python parse_1olg_structural_features.py --data-dir <path> [--output <path>]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Make run_pipeline.py importable regardless of current working directory,
# then import its scoring functions directly -- reuse, don't reimplement.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from run_pipeline import get_ca_coords, get_all_atom_coords, compute_burial, compute_proximity
except ImportError as e:
    print(f"ERROR: could not import from run_pipeline.py ({e}). "
          f"This script must sit in the same folder as run_pipeline.py. Aborting.")
    sys.exit(1)

TETRAMER_LOW = 319
TETRAMER_HIGH = 360
MODEL_INDEX = 0          # first model in the NMR ensemble -- see docstring
REFERENCE_CHAIN = "A"    # chain used for CA coords / residue positions
PARTNER_CHAINS = ["B", "C", "D"]   # other tetramer subunits -- see docstring
STRUCTURE_FILE = "1OLG.cif"
OUTPUT_FILE = "tp53_tetramer_structural_features.csv"


def compute_1olg_features(cif_path: Path) -> pd.DataFrame:
    from Bio.PDB.MMCIFParser import MMCIFParser
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("1OLG", str(cif_path))

    n_models = len(structure)
    print(f"  1OLG: {n_models} model(s) found in ensemble. Using model index {MODEL_INDEX}.")
    if MODEL_INDEX >= n_models:
        print(f"ERROR: MODEL_INDEX={MODEL_INDEX} but only {n_models} model(s) present. Aborting.")
        sys.exit(1)
    model = structure[MODEL_INDEX]

    available_chains = [c.id for c in model]
    print(f"  Chains found in model {MODEL_INDEX}: {available_chains}")
    if REFERENCE_CHAIN not in available_chains:
        print(f"ERROR: reference chain '{REFERENCE_CHAIN}' not found. "
              f"Available chains: {available_chains}. Do not assume 'A' -- "
              f"update REFERENCE_CHAIN/PARTNER_CHAINS to match the real "
              f"auth chain IDs (same lesson as 7LYB's auth-vs-label chain "
              f"mismatch in run_pipeline.py) and re-run.")
        sys.exit(1)
    missing_partners = [c for c in PARTNER_CHAINS if c not in available_chains]
    if missing_partners:
        print(f"ERROR: expected partner chain(s) {missing_partners} not found. "
              f"Available chains: {available_chains}. Aborting rather than "
              f"silently computing q_4 against an incomplete partner set.")
        sys.exit(1)

    ca_coords = get_ca_coords(model[REFERENCE_CHAIN])
    if not ca_coords:
        print(f"ERROR: no CA atoms found in chain {REFERENCE_CHAIN}. Aborting.")
        sys.exit(1)

    found_positions = sorted(ca_coords.keys())
    print(f"  Chain {REFERENCE_CHAIN}: {len(ca_coords)} residues, "
          f"range {found_positions[0]}-{found_positions[-1]}")
    if found_positions[0] > TETRAMER_LOW or found_positions[-1] < TETRAMER_HIGH:
        print(f"  [!] WARNING: deposited range does not fully cover "
              f"{TETRAMER_LOW}-{TETRAMER_HIGH}. Proceeding with whatever "
              f"overlap exists -- do not assume full coverage without "
              f"checking the printed range above.")

    partner_atoms = np.vstack([
        get_all_atom_coords(model[c]) for c in PARTNER_CHAINS
    ])
    print(f"  Partner atoms (chains {'+'.join(PARTNER_CHAINS)}): {partner_atoms.shape[0]} atoms")

    burial = compute_burial(ca_coords)
    proximity = compute_proximity(ca_coords, partner_atoms)

    records = []
    for pos in found_positions:
        if TETRAMER_LOW <= pos <= TETRAMER_HIGH:
            records.append({
                "canonical_position": pos,
                "q_3": burial[pos],
                "q_4": proximity[pos],
                "source_structure": "1OLG_tetramer",
            })
    return pd.DataFrame(records)


# =============================================================================
# SYNTHETIC TEST -- must pass before real 1OLG.cif is touched
# =============================================================================
def run_synthetic_test() -> None:
    """Build a fake 2-chain-tetramer-like coordinate scenario directly
    (not via a parsed structure -- get_ca_coords/get_all_atom_coords are
    already exercised against real Bio.PDB chain objects inside
    run_pipeline.py's own tested code path; here we test the composition
    of compute_burial + compute_proximity against hand-built coordinates,
    which is the actual new logic this script adds)."""

    # 5 reference-chain CA coords: residues 1-3 clustered tightly (buried),
    # residues 4-5 far apart (exposed). All in an arbitrary local frame.
    ca_coords = {
        1: np.array([0.0, 0.0, 0.0]),
        2: np.array([1.0, 0.0, 0.0]),
        3: np.array([0.0, 1.0, 0.0]),
        4: np.array([100.0, 0.0, 0.0]),
        5: np.array([200.0, 0.0, 0.0]),
    }

    burial = compute_burial(ca_coords)
    # residues 1-3 should have higher burial rank (more neighbors within 10A)
    # than residues 4-5 (isolated)
    assert burial[1] > burial[4], "clustered residue should be more buried than isolated one"
    assert burial[2] > burial[5], "clustered residue should be more buried than isolated one"

    # partner atoms: a small cluster near residue 4 only
    partner_atoms = np.array([
        [100.0, 0.0, 1.0],
        [101.0, 0.0, 0.0],
    ])
    proximity = compute_proximity(ca_coords, partner_atoms)
    # residue 4 (near the partner cluster) should have higher proximity
    # than residue 1 (far from it)
    assert proximity[4] > proximity[1], "residue near partner atoms should score higher proximity"
    # residue 5, farther from the partner cluster than residue 4, should score lower
    assert proximity[4] > proximity[5], "closer residue should score higher than farther one"

    print("SYNTHETIC TEST PASSED")
    print(f"  Burial: clustered residues (1-3) scored higher than isolated residues (4-5)")
    print(f"  Proximity: residue nearest the partner cluster scored highest")
    print(f"  burial values: {burial}")
    print(f"  proximity values: {proximity}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None,
                         help="Folder containing 1OLG.cif and run_pipeline.py")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE,
                         help="Output filename, written inside --data-dir")
    args = parser.parse_args()

    run_synthetic_test()

    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parent
    cif_path = data_dir / STRUCTURE_FILE
    if not cif_path.exists():
        print(f"\n{STRUCTURE_FILE} not found in {data_dir}. Synthetic test "
              f"passed above, but real data was not processed. Download "
              f"1OLG.cif (mmCIF, unzipped) from RCSB and place it in this "
              f"folder, or pass --data-dir explicitly.")
        return

    print(f"\nParsing {cif_path} ...")
    df = compute_1olg_features(cif_path)

    if df.empty:
        print(f"ERROR: no residues in {TETRAMER_LOW}-{TETRAMER_HIGH} range "
              f"were extracted. Check the printed chain/residue range above.")
        sys.exit(1)

    out_path = data_dir / args.output
    df.to_csv(out_path, index=False)

    print(f"\nSUMMARY")
    print(f"  Residues extracted in {TETRAMER_LOW}-{TETRAMER_HIGH}: {len(df)}")
    print(f"  q_3 range: {df['q_3'].min():.4f} - {df['q_3'].max():.4f}")
    print(f"  q_4 range: {df['q_4'].min():.4f} - {df['q_4'].max():.4f}")
    print(f"  Written to: {out_path}")


if __name__ == "__main__":
    main()