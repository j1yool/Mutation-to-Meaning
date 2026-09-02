"""
synthetic_test_tp53_structural.py

Day 36, Block 4 -- Mutation-to-Meaning Distance project.

Purpose
-------
Block 3 (structural_feature_script_diff_v1.md) found all three flagged
items -- burial radius, percentile-rank direction, proximity transform --
MATCH exactly between compute_structural_features.py (BRCA1) and
compute_structural_features_tp53.py (TP53). The TP53 script reuses the
BRCA1 function bodies verbatim; there is no code-level divergence to fix.

This changes the shape of today's verification step. The original Day 35
forward note anticipated "one correct fix, synthetic-verified." There is
no fix to apply -- applying one to code that isn't broken would violate
the same "no debugging blind" discipline this protocol exists to enforce.

What Block 3 did NOT rule out: that the shared logic itself is wrong in a
way that affects BOTH BRCA1 and TP53 identically (a systemic bug hiding
behind cross-script agreement, rather than a TP53-specific one). This
script closes that gap. It replicates compute_burial() and
compute_proximity() VERBATIM from compute_structural_features_tp53.py
(confirmed identical to the BRCA1 version in Block 3) and runs them
against hand-built synthetic coordinates with known, unambiguous
ground-truth properties, checked against the Block 2 solvent-accessibility
convention: low neighbor-density / low RSA-equivalent = exposed, high
neighbor-density = buried; closer-to-partner = higher proximity score.

Functions are replicated rather than imported directly because
compute_structural_features_tp53.py executes top-level PDB parsing on
import (no __main__ guard) and would fail without 1TUP.cif present --
replication avoids that side effect while testing the exact logic in
question. Verbatim status confirmed against Block 3's diff, not assumed.

Synthetic design
-----------------
5 residues, Cα coordinates hand-placed in 3D space:
    R1 "buried_core"     -- centered inside a tight cluster with R2-R5
    R2, R3, R4            -- packed close to R1 (within 10A), giving R1
                             many neighbors
    R5 "exposed_isolated" -- placed 50A away from the cluster, alone

Partner atoms (DNA proxy): a small point cloud placed 3A from R1
(near) and 40A from R5 (far), so proximity direction is unambiguous
independent of burial.

Expected ground truth (per Block 2, Tien et al. 2013 RSA convention,
translated to this proxy): R1 (many neighbors) should rank as MORE
buried (higher q_3 percentile) than R5 (isolated). R1 (close to
partner) should score HIGHER q_4 (proximity) than R5 (far from
partner).

Output: synthetic_test_results.txt -- PASS/FAIL plus raw values, and
synthetic_structural_features_test.csv matching the exact column schema
of tp53_structural_features.csv (canonical_position, q_3, q_4,
source_structure), confirmed via direct inspection this run:
    columns: canonical_position (int64), q_3 (float64), q_4 (float64),
    source_structure (str)
"""

import numpy as np
import pandas as pd

RESULTS_PATH = "synthetic_test_results.txt"
CSV_PATH = "synthetic_structural_features_test.csv"


# --- Verbatim replication of the shared logic under test ---
# Confirmed identical between compute_structural_features.py (BRCA1) and
# compute_structural_features_tp53.py (TP53) in structural_feature_script_diff_v1.md,
# Block 3. Reproduced here, not imported, to avoid triggering module-level
# PDB file parsing on import.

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


def build_synthetic_coords():
    """Hand-built Cα coordinates with known, unambiguous burial/exposure
    and known, unambiguous proximity-to-partner relationships."""
    ca_coords = {
        # Tight cluster around the origin -- R1 is the center, R2-R4 pack
        # around it within the 10A burial radius, giving R1 many neighbors.
        1: np.array([0.0, 0.0, 0.0]),    # "buried_core"
        2: np.array([3.0, 0.0, 0.0]),    # packing neighbor
        3: np.array([0.0, 3.0, 0.0]),    # packing neighbor
        4: np.array([0.0, 0.0, 3.0]),    # packing neighbor
        # Isolated residue, 50A from the cluster -- no neighbors within
        # the 10A radius, so it must rank as the LEAST buried.
        5: np.array([50.0, 50.0, 50.0]), # "exposed_isolated"
    }
    # Partner (DNA-proxy) atom cloud: placed 3A from R1, ~40A+ from R5.
    partner_coords = np.array([
        [1.0, 1.0, 1.0],
        [2.0, 1.0, 0.5],
        [1.5, 0.5, 1.0],
    ])
    return ca_coords, partner_coords


def main():
    ca_coords, partner_coords = build_synthetic_coords()

    burial = compute_burial(ca_coords, radius=10.0)
    proximity = compute_proximity(ca_coords, partner_coords, cutoff=15.0)

    lines = []
    lines.append("=" * 70)
    lines.append("SYNTHETIC STRUCTURAL FEATURE TEST -- Day 36 Block 4")
    lines.append("=" * 70)
    lines.append("")
    lines.append("Testing shared compute_burial() / compute_proximity() logic")
    lines.append("(confirmed identical between BRCA1 and TP53 scripts, Block 3)")
    lines.append("against hand-built synthetic ground truth.")
    lines.append("")
    lines.append("Raw values:")
    for resnum in sorted(ca_coords.keys()):
        lines.append(f"  residue {resnum}: q_3 (burial)={burial[resnum]:.4f}  q_4 (proximity)={proximity[resnum]:.4f}")
    lines.append("")

    # --- Assertions against known ground truth ---
    all_pass = True

    # 1. Burial direction: clustered residue (1) must rank MORE buried
    #    than the isolated residue (5).
    test1 = burial[1] > burial[5]
    lines.append(f"TEST 1 -- burial direction (clustered residue 1 > isolated residue 5):")
    lines.append(f"  q_3[1]={burial[1]:.4f} vs q_3[5]={burial[5]:.4f}  -> {'PASS' if test1 else 'FAIL'}")
    all_pass &= test1

    # 2. Isolated residue should have the minimum possible burial rank
    #    (it has zero neighbors within radius -- ties for lowest count).
    test2 = burial[5] == min(burial.values())
    lines.append(f"TEST 2 -- isolated residue has minimum burial rank in the set:")
    lines.append(f"  q_3[5]={burial[5]:.4f}, min(all)={min(burial.values()):.4f}  -> {'PASS' if test2 else 'FAIL'}")
    all_pass &= test2

    # 3. Proximity direction: residue near partner (1) must score HIGHER
    #    than residue far from partner (5).
    test3 = proximity[1] > proximity[5]
    lines.append(f"TEST 3 -- proximity direction (near residue 1 > far residue 5):")
    lines.append(f"  q_4[1]={proximity[1]:.4f} vs q_4[5]={proximity[5]:.4f}  -> {'PASS' if test3 else 'FAIL'}")
    all_pass &= test3

    # 4. Far residue (>15A cutoff from all partner atoms) should clip to
    #    exactly 0.0, per the max(0.0, 1 - dist/cutoff) transform.
    test4 = proximity[5] == 0.0
    lines.append(f"TEST 4 -- far residue clips to exactly 0.0 beyond cutoff:")
    lines.append(f"  q_4[5]={proximity[5]:.4f}  -> {'PASS' if test4 else 'FAIL'}")
    all_pass &= test4

    lines.append("")
    lines.append("=" * 70)
    lines.append(f"OVERALL: {'PASS -- shared logic verified correct against synthetic ground truth' if all_pass else 'FAIL -- see failing test(s) above, do not proceed to real rerun'}")
    lines.append("=" * 70)

    output_text = "\n".join(lines)
    with open(RESULTS_PATH, "w") as f:
        f.write(output_text)
    print(output_text)

    # Write matching-schema CSV for completeness / inspection
    records = []
    for resnum in sorted(ca_coords.keys()):
        records.append({
            "canonical_position": resnum,
            "q_3": burial[resnum],
            "q_4": proximity[resnum],
            "source_structure": "SYNTHETIC_TEST",
        })
    pd.DataFrame(records).to_csv(CSV_PATH, index=False)
    print(f"\nWrote {RESULTS_PATH} and {CSV_PATH}")

    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()