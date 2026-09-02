"""
diagnose_arm_b_sign_v1.py

Day 54 Block 1. DIAGNOSTIC ONLY -- no fix, no edits to any existing script.
Per project rule: no fix before a named cause at file/line level.

This script does two independent things:

1. Establishes the ground-truth sign convention of raw urn:mavedb:00000068-b
   scores using variants with unambiguous, literature-confirmed functional
   status (canonical TP53 DNA-binding-domain hotspot LOF mutants, nonsense/
   premature-stop variants, and synonymous/WT-like variants).

2. Inspects compute_reweighted_dmu_v2.py's ACTUAL source (via importlib +
   inspect, not by re-reading it by eye) for any code that ingests raw
   MaveDB arm-b scores or applies a sign transform to them. This is done
   programmatically rather than assumed, because naming a fix location that
   turns out not to exist would violate the file/line-level rule as badly
   as skipping the diagnosis entirely.

Expected outcome going in was "find the flipped line." What this script
is built to also handle honestly: the possibility that no such line exists
in this file at all, in which case that absence -- not a line number -- is
the diagnostic finding, and it changes where Day 54 Block 3 needs to look.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import inspect
import importlib.util
import pandas as pd

# ── Real, confirmed paths (do not guess) ──────────────────────────────────
RAW_ARM_B_PATH = "data/urn_mavedb_00000068-b-1_scores.csv"
V2_SCRIPT_PATH = "code/compute_reweighted_dmu_v2.py"

# ── Confirmed real columns in the raw arm-b file (checked against actual
#    upload: accession, hgvs_pro, score -- NOT assumed) ──────────────────
ACCESSION_COL = "accession"
HGVS_COL = "hgvs_pro"
SCORE_COL = "score"
REQUIRED_RAW_COLS = [ACCESSION_COL, HGVS_COL, SCORE_COL]

# ── Ground-truth variant sets (literature-confirmed TP53 functional status,
#    independent of this project's own pipeline) ─────────────────────────
# Canonical DNA-binding-domain hotspot LOF mutants (Giacomelli et al. 2018;
# IARC TP53 database recurrent hotspots).
HOTSPOT_LOF_HGVS = [
    "p.Arg175His",
    "p.Arg248Trp",
    "p.Arg273His",
    "p.Arg282Trp",
    "p.Gly245Ser",
]


def load_and_validate(path, required_cols):
    if not os.path.exists(path):
        sys.exit(f"FATAL: input file not found at {path}. Not proceeding.")
    df = pd.read_csv(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        sys.exit(
            f"FATAL: expected column(s) {missing} not found in {path}.\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"Not proceeding with a guessed schema."
        )
    return df


def ground_truth_direction(df):
    """
    Returns a dict of summary stats for three unambiguous-status groups,
    plus the named hotspot table, so the direction call is traceable back
    to specific rows rather than asserted from a single aggregate number.
    """
    # Named hotspot LOF variants -- print each one individually.
    hotspot_rows = df[df[HGVS_COL].isin(HOTSPOT_LOF_HGVS)].copy()
    found = set(hotspot_rows[HGVS_COL])
    missing = [h for h in HOTSPOT_LOF_HGVS if h not in found]
    if missing:
        print(f"NOTE: {len(missing)} hotspot variant(s) not found in raw file "
              f"by exact hgvs_pro match: {missing}")

    # Nonsense / premature stop (p.___Ter) -- unambiguous LOF as a class.
    nonsense_rows = df[df[HGVS_COL].str.contains("Ter", na=False)]

    # Synonymous (p.___=) -- unambiguous WT-like / benign as a class.
    synonymous_rows = df[df[HGVS_COL].str.endswith("=", na=False)]

    if len(nonsense_rows) == 0 or len(synonymous_rows) == 0:
        sys.exit(
            f"FATAL: ground-truth reference classes empty. "
            f"nonsense n={len(nonsense_rows)}, synonymous n={len(synonymous_rows)}. "
            f"Cannot establish sign convention without both. Not proceeding."
        )

    return {
        "hotspot_rows": hotspot_rows,
        "nonsense_mean": nonsense_rows[SCORE_COL].mean(),
        "nonsense_median": nonsense_rows[SCORE_COL].median(),
        "nonsense_n": len(nonsense_rows),
        "synonymous_mean": synonymous_rows[SCORE_COL].mean(),
        "synonymous_median": synonymous_rows[SCORE_COL].median(),
        "synonymous_n": len(synonymous_rows),
    }


def load_v2_module(path):
    spec = importlib.util.spec_from_file_location("compute_reweighted_dmu_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan_v2_for_arm_b_handling(path):
    """
    Programmatically checks compute_reweighted_dmu_v2.py's actual source
    text for (a) any reference to raw MaveDB / arm-b ingestion, and
    (b) what its declared INPUT_PATH and required columns actually are.
    Returns a structured result rather than a yes/no, so the diagnosis
    doc can quote it directly.
    """
    if not os.path.exists(path):
        sys.exit(f"FATAL: {path} not found. Not proceeding.")

    module = load_v2_module(path)
    source = inspect.getsource(module)

    arm_b_keywords = ["mavedb", "arm_b", "arm-b", "68-b", "68_b", "raw_score"]
    sign_keywords = ["sign", "flip", "invert"]

    arm_b_hits = [kw for kw in arm_b_keywords if kw.lower() in source.lower()]
    # Filter false-positive substring matches (e.g. "sign" inside "assign")
    # by checking word-boundary-ish context.
    import re
    real_sign_hits = []
    for kw in sign_keywords:
        for m in re.finditer(re.escape(kw), source, re.IGNORECASE):
            start = max(0, m.start() - 1)
            preceding_char = source[start] if start >= 0 else ""
            if preceding_char.isalpha():
                continue  # part of a longer identifier like "assign"
            real_sign_hits.append(kw)
            break

    return {
        "declared_input_path": getattr(module, "INPUT_PATH", None),
        "declared_required_cols": getattr(module, "REQUIRED_COLS", None),
        "arm_b_reference_keywords_found": arm_b_hits,
        "sign_transform_keywords_found": list(set(real_sign_hits)),
        "source_line_count": len(source.splitlines()),
    }


def print_report(gt, scan_result):
    print("=" * 70)
    print("GROUND TRUTH: raw urn:mavedb:00000068-b score direction")
    print("=" * 70)
    print(f"{'variant':<20}{'raw arm-b score':>18}   expected direction")
    print("-" * 70)
    for _, row in gt["hotspot_rows"].iterrows():
        print(f"{row[HGVS_COL]:<20}{row[SCORE_COL]:>18.4f}   damaging (hotspot LOF)")
    print("-" * 70)
    print(f"{'nonsense/Ter class (n=' + str(gt['nonsense_n']) + ')':<20}"
          f"{gt['nonsense_mean']:>18.4f}   damaging (mean); "
          f"median={gt['nonsense_median']:.4f}")
    print(f"{'synonymous class (n=' + str(gt['synonymous_n']) + ')':<20}"
          f"{gt['synonymous_mean']:>18.4f}   benign/WT-like (mean); "
          f"median={gt['synonymous_median']:.4f}")
    print("-" * 70)

    hotspot_mean = gt["hotspot_rows"][SCORE_COL].mean()
    if hotspot_mean > gt["synonymous_mean"] and gt["nonsense_mean"] > gt["synonymous_mean"]:
        direction = ("HIGHER raw arm-b score = MORE DAMAGING "
                     "(hotspot and nonsense classes score above synonymous class)")
    elif hotspot_mean < gt["synonymous_mean"] and gt["nonsense_mean"] < gt["synonymous_mean"]:
        direction = ("LOWER raw arm-b score = MORE DAMAGING "
                     "(hotspot and nonsense classes score below synonymous class)")
    else:
        direction = "AMBIGUOUS -- hotspot and nonsense classes do not agree in direction"
    print(f"DIRECTION CALL: {direction}")

    print()
    print("=" * 70)
    print("SCAN: does compute_reweighted_dmu_v2.py ingest raw arm-b scores "
          "or apply a sign transform to them?")
    print("=" * 70)
    print(f"Declared INPUT_PATH in v2.py: {scan_result['declared_input_path']}")
    print(f"Declared REQUIRED_COLS in v2.py: {scan_result['declared_required_cols']}")
    print(f"Arm-b / raw-MaveDB reference keywords found in v2.py source: "
          f"{scan_result['arm_b_reference_keywords_found'] or 'NONE'}")
    print(f"Sign/flip/invert transform keywords found in v2.py source "
          f"(word-boundary checked): {scan_result['sign_transform_keywords_found'] or 'NONE'}")
    print()
    if not scan_result["arm_b_reference_keywords_found"]:
        print("FINDING: compute_reweighted_dmu_v2.py does not reference raw arm-b "
              "data or any MaveDB accession anywhere in its source. It reads "
              f"q_2/q_3/q_4 directly from {scan_result['declared_input_path']}, "
              "a pre-merged feature file. Any sign convention applied to raw "
              "arm-b scores was decided upstream, in whatever script produced "
              "that feature file -- not in this script. There is no line in "
              "compute_reweighted_dmu_v2.py to name as the cause, because this "
              "script performs no arm-b-specific transform at all.")


if __name__ == "__main__":
    raw_df = load_and_validate(RAW_ARM_B_PATH, REQUIRED_RAW_COLS)
    gt = ground_truth_direction(raw_df)
    scan_result = scan_v2_for_arm_b_handling(V2_SCRIPT_PATH)
    print_report(gt, scan_result)