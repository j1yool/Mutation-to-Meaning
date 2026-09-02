"""
compute_t2_proxy_v2.py

Day 58 | Mutation-to-Meaning Distance
Supersedes compute_t2_proxy_v1.py. v1 is not modified or deleted.

WHY THIS SUPERSEDES v1 (named causes, not a rewrite for its own sake)
-----------------------------------------------------------------------
1. v1 pointed at variant_layer_features_v2.csv and a separate
   VUS list file (data/clinvar_tp53_vus_raw.tsv) that turned out not
   to exist. The 601 canonical TP53 VUS rows are a FILTER on
   variant_layer_features_v3.csv (source_file == 'clinvar_tp53_vus_raw'),
   not a standalone file. Confirmed directly against the real v2/v3
   files on Day 58, not assumed.
2. v1 assumed variant_layer_features_v2.csv already carried a
   'protein_variant' column in AlphaMissense's bare "<ref><pos><alt>"
   notation (e.g. "R175H"). Confirmed real schema: v3's protein_variant
   column holds HGVSp three-letter notation (e.g. "p.Arg175His",
   "p.Met384="), produced by acquire_variant_layer_v3.py from ClinVar
   and MaveDB HGVSp fields. This is a real notation gap, not
   interchangeable with AlphaMissense's format -- a conversion step is
   required and is added here as an independently self-tested function,
   NOT folded into compute_t2_proxy()'s already-validated join logic.
3. v1 assumed a 'uniprot_id' column already existed in the variant
   table. Confirmed real v2/v3 schema (14 / 15 columns, full list
   below) has no such column. TP53's UniProt accession (P04637) is
   public, stable identifying information for the gene already present
   in the 'gene' column -- not fabricated data, a fixed lookup for a
   named gene.

compute_t2_proxy() and synthetic_self_test() below are COPIED VERBATIM
from v1, unchanged. That join logic already passed its self-test on
Day 57 against hand-derivable fixtures -- per project discipline, code
that already passed self-test is not touched. Only the real-data glue
around it (schema, file discovery, notation conversion) changes.

CONFIRMED real v2/v3 schema (verified against the actual uploaded file,
2026-08-27):
  ['variant_id', 'gene', 'condition', 'is_canonical_source',
   'source_file', 'consequence', 'position', 'raw_score', 'q_1', 'q_2',
   'q_3', 'q_4', 'function_class', 'n_missing_transitions']
  (+ 'protein_variant' in v3, added by acquire_variant_layer_v3.py)
  gene value counts: TP53 = 25,423, BRCA1 = 3,893
  VUS subset: source_file == 'clinvar_tp53_vus_raw', n = 601, all TP53

SCOPE: TP53 only, per t2_proxy_decision_v1.md. BRCA1 rows are excluded
from this run entirely -- not because they're unimportant, but because
the T2 proxy decision was validated against TP53/Giacomelli only, and
extending to BRCA1 without re-validation would be exactly the kind of
un-scoped generalization the project's "Scope of CONFIRMED verdicts"
principle prohibits.

Inputs (real)
-------------
  data/variant_layer_features_v3.csv
      auto-discovered under the project tree if not passed explicitly.
  <alphamissense TP53 predictions file>
      NOT YET IN HAND as of this script's creation. Auto-discovered by
      filename pattern (*alphamissense*tp53* or *alphamissense*
      containing a P04637 subset) under the project tree. If not found,
      this script exits with the exact filename pattern searched for
      and where to obtain the real file -- it does NOT proceed without
      it, and does NOT fabricate placeholder pathogenicity values.
      Expected columns (AlphaMissense's documented public schema):
      uniprot_id, protein_variant, am_pathogenicity, am_class.

Outputs
-------
  data/t2_proxy_scores_v1.tsv
      columns: variant_id, protein_variant, protein_variant_am,
      t2_proxy, am_class, matched
  Printed coverage report: N matched / total TP53 rows, AND separately
      N matched / 601 VUS rows specifically, with unmatched VUS
      variant_ids listed by name (not just a count).

Usage
-----
    python compute_t2_proxy_v2.py --self-test-only
    python compute_t2_proxy_v2.py
    python compute_t2_proxy_v2.py --v3-path ... --am-path ... --output ...
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# ---- all numeric / data imports go below this line, never above ----
import re
import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("compute_t2_proxy_v2.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

TP53_UNIPROT_ID = "P04637"  # public, stable UniProt accession for human TP53

REQUIRED_VARIANT_COLS = {"variant_id", "protein_variant", "uniprot_id"}
REQUIRED_AM_COLS = {"uniprot_id", "protein_variant", "am_pathogenicity", "am_class"}

VUS_SOURCE_FILE_TAG = "clinvar_tp53_vus_raw"
EXPECTED_VUS_ROWS = 601

SEARCH_ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------
# COPIED VERBATIM FROM v1 -- already self-tested and validated on Day 57.
# Do not modify. Any real-data glue changes happen outside this function.
# ----------------------------------------------------------------------

def _check_schema(df: pd.DataFrame, expected: set, source_label: str) -> None:
    actual = set(df.columns)
    if not expected.issubset(actual):
        sys.exit(
            f"SCHEMA MISMATCH in {source_label}\n"
            f"  expected (subset of): {sorted(expected)}\n"
            f"  actual columns:       {sorted(actual)}\n"
            f"This is the named cause to fix before any downstream code runs. "
            f"Do not remap columns by guessing -- confirm the real schema and "
            f"update REQUIRED_*_COLS / the join key explicitly."
        )


def compute_t2_proxy(variant_df: pd.DataFrame, am_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join variant_df onto am_df by (uniprot_id, protein_variant).
    T2 proxy value is am_pathogenicity verbatim -- no transformation,
    no rescaling, no derivation from other D(mu) terms.

    Rows with no match get t2_proxy = NaN and matched = False. This
    function does NOT drop unmatched rows and does NOT impute a
    placeholder value for them.
    """
    _check_schema(variant_df, REQUIRED_VARIANT_COLS, "variant_df (in compute_t2_proxy)")
    _check_schema(am_df, REQUIRED_AM_COLS, "am_df (in compute_t2_proxy)")

    am_slim = am_df[["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"]].drop_duplicates(
        subset=["uniprot_id", "protein_variant"]
    )

    merged = variant_df.merge(
        am_slim,
        on=["uniprot_id", "protein_variant"],
        how="left",
        indicator=True,
    )
    merged["t2_proxy"] = merged["am_pathogenicity"]
    merged["matched"] = merged["_merge"] == "both"
    merged = merged.drop(columns=["_merge", "am_pathogenicity"])

    return merged[["variant_id", "protein_variant", "t2_proxy", "am_class", "matched"]]


def synthetic_self_test() -> None:
    """Unchanged from v1 -- see v1 docstring for full rationale."""
    variant_df = pd.DataFrame({
        "variant_id": ["v1", "v2", "v3", "v4", "v5_unmatched_variant", "v6_wrong_gene"],
        "protein_variant": ["R175H", "R248Q", "G245S", "Y220C", "Z999Z", "R175H"],
        "uniprot_id": ["P04637", "P04637", "P04637", "P04637", "P04637", "P38398"],
    })

    am_df = pd.DataFrame({
        "uniprot_id": ["P04637", "P04637", "P04637", "P04637", "P04637"],
        "protein_variant": ["R175H", "R248Q", "G245S", "Y220C", "C176F"],
        "am_pathogenicity": [0.9912, 0.9845, 0.8734, 0.9203, 0.7711],
        "am_class": ["likely_pathogenic", "likely_pathogenic", "likely_pathogenic", "likely_pathogenic", "ambiguous"],
    })

    expected_t2 = {
        "v1": 0.9912, "v2": 0.9845, "v3": 0.8734, "v4": 0.9203,
        "v5_unmatched_variant": None, "v6_wrong_gene": None,
    }
    expected_matched = {
        "v1": True, "v2": True, "v3": True, "v4": True,
        "v5_unmatched_variant": False, "v6_wrong_gene": False,
    }

    result = compute_t2_proxy(variant_df, am_df)

    if len(result) != len(variant_df):
        sys.exit(f"[SELF-TEST FAIL] row count {len(result)} != {len(variant_df)}")

    for vid, exp_val in expected_t2.items():
        row = result.loc[result["variant_id"] == vid]
        if len(row) != 1:
            sys.exit(f"[SELF-TEST FAIL] {vid} appears {len(row)} times, expected 1.")
        actual_val = row["t2_proxy"].values[0]
        actual_matched = bool(row["matched"].values[0])
        if exp_val is None:
            if not pd.isna(actual_val):
                sys.exit(f"[SELF-TEST FAIL] {vid}: expected NaN, got {actual_val}.")
        else:
            if pd.isna(actual_val) or abs(actual_val - exp_val) > 1e-9:
                sys.exit(f"[SELF-TEST FAIL] {vid}: expected {exp_val}, got {actual_val}.")
        if actual_matched != expected_matched[vid]:
            sys.exit(f"[SELF-TEST FAIL] {vid}: expected matched={expected_matched[vid]}, got {actual_matched}.")

    n_matched = result["matched"].sum()
    unmatched_ids = sorted(result.loc[~result["matched"], "variant_id"].tolist())
    if n_matched != 4:
        sys.exit(f"[SELF-TEST FAIL] expected 4 matched, got {n_matched}.")
    if unmatched_ids != ["v5_unmatched_variant", "v6_wrong_gene"]:
        sys.exit(f"[SELF-TEST FAIL] unexpected unmatched list: {unmatched_ids}")
    if list(am_df.columns) != ["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"]:
        sys.exit("[SELF-TEST FAIL] am_df was mutated in place.")

    log.info(f"[SELF-TEST PASS: join logic, copied from v1] "
             f"coverage {n_matched}/{len(result)}, unmatched={unmatched_ids}")


# ----------------------------------------------------------------------
# NEW IN v2: HGVSp three-letter -> AlphaMissense bare notation conversion
# Independently self-tested. compute_t2_proxy() above never sees a
# three-letter string -- conversion happens before the join, and rows
# that fail to convert are marked unmatched with a logged reason, never
# silently dropped or coerced.
# ----------------------------------------------------------------------

_AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}

_HGVSP_PATTERN = re.compile(r"^p\.([A-Za-z]{3})(\d+)([A-Za-z]{3}|=)$")


def normalize_hgvsp_to_am_notation(hgvsp: str | None) -> str | None:
    """
    Converts HGVSp three-letter notation to AlphaMissense's bare
    "<ref><pos><alt>" single-letter notation.
      'p.Arg175His' -> 'R175H'      (missense)
      'p.Met384='   -> 'M384M'      (synonymous -- ref==alt, AM won't
                                      have a prediction for this, which
                                      is correct: AM only scores actual
                                      amino acid changes)
      'p.Trp91Ter'  -> 'W91*'       (nonsense -- AM won't match this
                                      either, also correctly)
    Returns None (with the caller responsible for logging) for anything
    that doesn't match the single-substitution pattern -- indels,
    duplications, extensions, frameshifts, or malformed strings. This
    is not a failure; AlphaMissense only covers single missense
    substitutions, so these rows are legitimately unscoreable by this
    proxy regardless of notation.
    """
    if hgvsp is None or not isinstance(hgvsp, str) or hgvsp == "":
        return None

    m = _HGVSP_PATTERN.match(hgvsp.strip())
    if not m:
        return None

    ref3, pos, alt3 = m.group(1), m.group(2), m.group(3)
    ref1 = _AA3_TO_1.get(ref3)
    if ref1 is None:
        return None

    if alt3 == "=":
        alt1 = ref1  # synonymous: alt equals ref
    else:
        alt1 = _AA3_TO_1.get(alt3)
        if alt1 is None:
            return None

    return f"{ref1}{pos}{alt1}"


def notation_self_test() -> None:
    fixtures = [
        ("p.Arg175His", "R175H"),
        ("p.Met384=",   "M384M"),
        ("p.Trp91Ter",  "W91*"),
        ("p.Gly245_Ser246del", None),   # indel, not a single substitution
        (None, None),
        ("garbage",     None),
    ]
    failures = []
    for i, (raw, expected) in enumerate(fixtures, 1):
        actual = normalize_hgvsp_to_am_notation(raw)
        status = "PASS" if actual == expected else "FAIL"
        log.info(f"  [{status}] notation fixture {i}: input={raw!r} "
                 f"expected={expected!r} actual={actual!r}")
        if status == "FAIL":
            failures.append(i)
    if failures:
        sys.exit(f"[SELF-TEST FAIL] notation conversion fixture(s) {failures} "
                  f"failed. Real acquisition NOT started.")
    log.info("[SELF-TEST PASS: notation conversion] 6/6 fixtures matched.")


# ----------------------------------------------------------------------
# Auto-discovery -- same pattern as acquire_variant_layer_v3.py, so this
# can run from VS Code's Run button with zero configured arguments.
# ----------------------------------------------------------------------

def find_file(filename_or_glob: str, search_root: Path, is_glob: bool = False) -> str:
    if is_glob:
        matches = list(search_root.rglob(filename_or_glob))
    else:
        matches = list(search_root.rglob(filename_or_glob))

    if not matches:
        return None  # caller decides how to handle -- differs by file criticality
    if len(matches) > 1:
        sys.exit(
            f"FATAL: found {len(matches)} candidates for '{filename_or_glob}' "
            f"under {search_root}, ambiguous which to use:\n"
            + "\n".join(f"  {m}" for m in matches)
            + f"\nPass the correct one explicitly with the matching --flag."
        )
    log.info(f"Auto-discovered '{filename_or_glob}' -> {matches[0]}")
    return str(matches[0])


def find_alphamissense_file(search_root: Path) -> str:
    """
    Searches several plausible filename patterns for the AlphaMissense
    TP53 predictions file, since the exact filename this project will
    use is not yet fixed (the file is not yet in hand as of this
    script's creation).
    """
    patterns = [
        "*alphamissense*tp53*",
        "*AlphaMissense*TP53*",
        "*alphamissense*P04637*",
    ]
    for pat in patterns:
        matches = list(search_root.rglob(pat))
        matches = [m for m in matches if m.suffix in (".tsv", ".csv", ".txt")]
        if len(matches) == 1:
            log.info(f"Auto-discovered AlphaMissense TP53 file -> {matches[0]}")
            return str(matches[0])
        if len(matches) > 1:
            sys.exit(
                f"FATAL: found {len(matches)} candidate AlphaMissense files "
                f"matching '{pat}':\n" + "\n".join(f"  {m}" for m in matches)
                + f"\nPass the correct one explicitly via --am-path."
            )

    sys.exit(
        "FATAL: no AlphaMissense TP53 predictions file found under "
        f"{search_root}.\n"
        "This script requires a local file with columns: uniprot_id, "
        "protein_variant, am_pathogenicity, am_class (AlphaMissense's "
        "documented public release schema), filtered or filterable to "
        f"uniprot_id == '{TP53_UNIPROT_ID}' (TP53).\n\n"
        "This is real external data, not something this script can "
        "generate -- get it from:\n"
        "  https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz\n"
        "  (full-genome file -- filter to uniprot_id == 'P04637' after "
        "downloading, e.g.:\n"
        "  zcat AlphaMissense_aa_substitutions.tsv.gz | awk -F'\\t' "
        "'$1==\"P04637\"' > alphamissense_tp53_predictions.tsv)\n"
        "or check AlphaMissense's site for a pre-filtered per-gene subset.\n"
        "Place the resulting file anywhere under the project tree and "
        "rerun -- no argument needed, it will be auto-discovered -- or "
        "pass its path explicitly via --am-path."
    )


# ----------------------------------------------------------------------
# Real-data execution
# ----------------------------------------------------------------------

def run_real_data(v3_path: str, am_path: str, output_path: str) -> None:
    if not Path(v3_path).exists():
        sys.exit(f"FATAL: v3 file not found at {v3_path}")
    v3 = pd.read_csv(v3_path)
    log.info(f"Loaded v3: {len(v3)} rows, columns: {list(v3.columns)}")

    if "protein_variant" not in v3.columns:
        sys.exit(
            f"FATAL: v3 has no 'protein_variant' column.\n"
            f"REAL COLUMNS: {list(v3.columns)}\n"
            f"This script requires v3 (post acquire_variant_layer_v3.py), "
            f"not v2 -- confirm --v3-path points at the right file."
        )

    tp53 = v3[v3["gene"] == "TP53"].copy()
    log.info(f"Scoped to TP53 rows only (T2 proxy decision scope): "
             f"{len(tp53)}/{len(v3)} rows")

    tp53["uniprot_id"] = TP53_UNIPROT_ID

    tp53["protein_variant_am"] = tp53["protein_variant"].apply(normalize_hgvsp_to_am_notation)
    n_convertible = tp53["protein_variant_am"].notna().sum()
    log.info(f"HGVSp -> AlphaMissense notation conversion: "
             f"{n_convertible}/{len(tp53)} rows produced a scoreable "
             f"single-substitution notation "
             f"({n_convertible/len(tp53)*100:.1f}%). Remaining rows are "
             f"synonymous/nonsense/indel/unparseable and will correctly "
             f"show as unmatched -- not an error.")

    # Build the variant_df the (unchanged) compute_t2_proxy() expects:
    # variant_id, protein_variant, uniprot_id -- but protein_variant here
    # must be the AM-notation column, not the original HGVSp one. Rename
    # for the join, keep the original HGVSp column alongside for output.
    variant_df = tp53.rename(columns={
        "protein_variant": "protein_variant_hgvsp",
        "protein_variant_am": "protein_variant",
    })

    if not Path(am_path).exists():
        sys.exit(f"FATAL: AlphaMissense file not found at {am_path}")
    am_df = pd.read_csv(am_path, sep=None, engine="python")  # tolerate tsv or csv
    _check_schema(am_df, REQUIRED_AM_COLS, f"am_df ({am_path})")
    log.info(f"Loaded AlphaMissense TP53 predictions: {len(am_df)} rows")

    result = compute_t2_proxy(
        variant_df[["variant_id", "protein_variant", "uniprot_id"]],
        am_df,
    )
    # Reattach the original HGVSp notation and source_file for reporting
    result = result.merge(
        tp53[["variant_id", "protein_variant", "source_file"]].rename(
            columns={"protein_variant": "protein_variant_hgvsp"}
        ),
        on="variant_id", how="left",
    )
    result = result.rename(columns={"protein_variant": "protein_variant_am"})

    result.to_csv(output_path, sep="\t", index=False)
    log.info(f"WROTE {output_path}: {len(result)} rows")

    # --- coverage report: overall TP53, then VUS-specific ---
    n_matched_total = result["matched"].sum()
    log.info(f"Overall TP53 coverage: {n_matched_total}/{len(result)} "
             f"({n_matched_total/len(result)*100:.2f}%)")

    vus_result = result[result["source_file"] == VUS_SOURCE_FILE_TAG]
    if len(vus_result) != EXPECTED_VUS_ROWS:
        log.warning(
            f"VUS subset has {len(vus_result)} rows, expected exactly "
            f"{EXPECTED_VUS_ROWS}. Note this discrepancy in RESEARCH_LOG.md."
        )
    n_matched_vus = vus_result["matched"].sum()
    coverage_vus_pct = 100.0 * n_matched_vus / max(len(vus_result), 1)
    unmatched_vus_ids = sorted(vus_result.loc[~vus_result["matched"], "variant_id"].tolist())

    log.info(f"VUS-specific coverage (the number Day 58 exists to produce): "
             f"{n_matched_vus}/{len(vus_result)} ({coverage_vus_pct:.2f}%)")
    log.info(f"Unmatched VUS variant_ids ({len(unmatched_vus_ids)} total): "
             f"{unmatched_vus_ids}")

    unmatched_path = Path(output_path).parent / "t2_proxy_unmatched_vus_v1.log"
    unmatched_path.write_text("\n".join(unmatched_vus_ids))
    log.info(f"Unmatched VUS list also written to {unmatched_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-path", default=None,
                         help="Optional. Auto-discovered if omitted.")
    parser.add_argument("--am-path", default=None,
                         help="Optional. Auto-discovered by filename pattern if omitted.")
    parser.add_argument("--output", default=None,
                         help="Optional. Defaults to t2_proxy_scores_v1.tsv "
                              "written next to the discovered v3 file.")
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()

    log.info("Running synthetic_self_test() [join logic, copied from v1] ...")
    synthetic_self_test()
    log.info("Running notation_self_test() [new in v2] ...")
    notation_self_test()
    log.info("All self-tests passed.\n")

    if args.self_test_only:
        return

    if args.v3_path is None:
        found = find_file("variant_layer_features_v3.csv", SEARCH_ROOT)
        if found is None:
            sys.exit(
                "FATAL: variant_layer_features_v3.csv not found under "
                f"{SEARCH_ROOT}. Run acquire_variant_layer_v3.py first, "
                "or pass --v3-path explicitly."
            )
        args.v3_path = found

    if args.am_path is None:
        args.am_path = find_alphamissense_file(SEARCH_ROOT)

    if args.output is None:
        args.output = str(Path(args.v3_path).parent / "t2_proxy_scores_v1.tsv")
        log.info(f"No --output given, defaulting to {args.output}")

    run_real_data(args.v3_path, args.am_path, args.output)


if __name__ == "__main__":
    main()