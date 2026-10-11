"""
m2m_dmu_coverage_facts_v1.py   (Day 79)

PURPOSE: print the three Methods facts for the D(mu) fourth row that its output files do not carry.
  (1) Structure coverage: min/max residue and contiguous segments where q_3 and q_4 exist, per gene
      (BRCA1 header claim: 4-97 and 1649-1859; TP53: from the structure file, not previously printed).
  (2) n distinct amino-acid substitutions in the D(mu)-covered sets (primary common-covered and
      secondary covered) per gene.
  (3) n distinct amino-acid substitutions in the FULL common set (SIFT+CADD+AM) per gene, for
      cross-checking against n_distinct_substitutions in m2m_benchmark_auc_v1_table.tsv.
No scores are computed and no model is fitted. This reuses prep() and per_position_q() from
m2m_dmu_fourth_row_v1.py (imported, not copied), so it applies the identical covered-set rule.

Run from the MUTATION TO MEANING folder:
    python m2m_dmu_coverage_facts_v1.py
Output: m2m_dmu_coverage_facts_v1.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
try:
    from m2m_dmu_fourth_row_v1 import prep, per_position_q
    from m2m_benchmark_auc_v1 import make_labels, IN_SCOPE, TOOLS, substitution_id
except ImportError as e:
    print(f"HARD STOP: run from the folder containing m2m_dmu_fourth_row_v1.py ({e})")
    sys.exit(1)

LAYER = "data/variant_layer_features_v3_q2corrected.csv"
SOURCES = {"BRCA1": "BRCA1_97", "TP53": "TP53_68b"}


def segments(positions):
    p = sorted(int(x) for x in positions)
    segs, start, prev = [], p[0], p[0]
    for x in p[1:]:
        if x != prev + 1:
            segs.append((start, prev))
            start = x
        prev = x
    segs.append((start, prev))
    return segs


def main():
    if not os.path.exists(LAYER):
        print(f"HARD STOP: missing {LAYER}")
        sys.exit(1)
    layer = pd.read_csv(LAYER)
    layer.columns = [c.strip() for c in layer.columns]
    layer["is_canon"] = layer["is_canonical_source"].astype(str) == "True"
    canon = layer[layer["is_canon"]]
    rng = np.random.default_rng(1)
    out = {}
    for gene in ("BRCA1", "TP53"):
        q = per_position_q(canon, gene, SOURCES[gene])
        segs = segments(q.index)
        print(f"\n{gene}: positions with q_3 and q_4: {len(q)}; min {int(q.index.min())}, "
              f"max {int(q.index.max())}; contiguous segments: {segs}")

        keyp = f"{gene.lower()}_variant_key_sift_cadd_am_v1.tsv"
        full = pd.read_csv(keyp, sep="\t")
        full = full[full["join_status"].isin(IN_SCOPE)].copy()
        full["label"] = make_labels(full, gene)
        full = full[full["label"].notna()].copy()
        need = [c for c, _ in TOOLS.values()]
        fcommon = full.dropna(subset=need)
        n_full = int(substitution_id(fcommon).nunique())
        print(f"{gene}: FULL common set n={len(fcommon)}; distinct substitutions={n_full}")

        d = prep(gene, keyp, canon, SOURCES[gene], False, rng)
        d["substitution"] = substitution_id(d)
        common = d.dropna(subset=need)
        n_sec, n_pri = int(d["substitution"].nunique()), int(common["substitution"].nunique())
        print(f"{gene}: covered PRIMARY (common) n={len(common)}; distinct substitutions={n_pri}")
        print(f"{gene}: covered SECONDARY n={len(d)}; distinct substitutions={n_sec}")
        out[gene] = dict(n_positions=int(len(q)), min_pos=int(q.index.min()),
                         max_pos=int(q.index.max()), segments=segs,
                         full_common_n=int(len(fcommon)), full_common_distinct=n_full,
                         covered_primary_n=int(len(common)), covered_primary_distinct=n_pri,
                         covered_secondary_n=int(len(d)), covered_secondary_distinct=n_sec)
    with open("m2m_dmu_coverage_facts_v1.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote m2m_dmu_coverage_facts_v1.json")


if __name__ == "__main__":
    main()