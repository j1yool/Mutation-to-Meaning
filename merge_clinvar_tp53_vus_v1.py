"""
Day 44 Block 4 (path ii) -- merge ClinVar TP53 VUS into variant_layer_features_v2.csv.

Does NOT modify run_pipeline.py. Reuses its parse_hgvs_pro(), q1_splicing_heuristic(),
q2_nmd_gate(), and aggregate_distance() via importlib, so the VUS rows are scored
with the exact same logic as everything else in the pipeline -- not a reimplementation.

INPUT REQUIRED (not fetched by this script -- no network access to ClinVar from
this environment):
    clinvar_tp53_vus_raw.csv
        Downloaded from ClinVar's TP53 gene page, filtered to
        Clinical significance = "Uncertain significance", exported via
        ClinVar's own "Download" -> CSV.
    tp53_structural_features.csv
        Already exists as a run_pipeline.py output. NOT recomputed here --
        loaded as-is, per the rule against reconstructing existing deliverables.

SCHEMA HANDLING:
    ClinVar's exact export column names are NOT assumed correct. The preflight
    check below tries a small set of known-historical aliases for each required
    field and reports exactly what it found (or didn't) rather than guessing
    silently. If none of the aliases match, the script stops and prints the
    actual header so the column names can be fixed by hand -- one correct pass,
    not a debug cycle.

OUTPUT (supersedes wholesale, does not append in place):
    variant_layer_features_v2.csv   -- v1 rows + new ClinVar VUS rows
    variant_distance_scores_v2.csv  -- D(mu) recomputed via run_pipeline.aggregate_distance
    clinvar_vus_merge_report_v1.md  -- named counts: parsed / dropped / merged, and why
"""

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RUN_PIPELINE_PATH = DATA_DIR / "run_pipeline.py"
CLINVAR_RAW_PATH = DATA_DIR / "clinvar_tp53_vus_raw.csv"
TP53_STRUCT_PATH = DATA_DIR / "tp53_structural_features.csv"
FEATURES_V1_PATH = DATA_DIR / "variant_layer_features_v1.csv"

FEATURES_V2_PATH = DATA_DIR / "variant_layer_features_v2.csv"
DISTANCES_V2_PATH = DATA_DIR / "variant_distance_scores_v2.csv"
REPORT_PATH = DATA_DIR / "clinvar_vus_merge_report_v1.md"

OUTPUT_COLUMNS = [
    "variant_id", "gene", "condition", "is_canonical_source", "source_file",
    "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4",
    "function_class", "n_missing_transitions",
]

# ClinVar CSV/TSV export column aliases. Confirmed against a real Aug 2026
# export (clinvar_download_*.tsv): header is
#   Variation, Genes, Type, Condition, Classification, Review status,
#   Molecular consequence, Protein change, Germline date last evaluated,
#   Somatic clinical impact date last evaluated, Oncogenicity date last
#   evaluated, GRCh37 Location, GRCh38 Location, Variation ID, VCV accession,
#   rs_ID
# Older/alternate export formats are kept as fallback aliases in case the
# export format changes again later.
COLUMN_ALIASES = {
    "variation": ["Variation", "Name", "name"],
    "gene": ["Genes", "Gene(s)", "Gene", "gene"],
    "type": ["Type"],
    "clinical_significance": [
        "Classification", "Germline classification",
        "Clinical significance (Last reviewed)", "Clinical significance",
        "ClinicalSignificance",
    ],
    "accession": ["VCV accession", "Variation ID", "Accession", "VariationID"],
}

# Row types run_pipeline.py's parse_hgvs_pro() can meaningfully classify.
# Frameshift/indel/CNV/structural variant HGVS-p notation (e.g. "p.Asp393fs")
# doesn't match its regex and isn't in scope for this merge -- excluded
# explicitly rather than left to silently fall into "unparseable."
SUPPORTED_TYPES = {"single nucleotide variant"}

HGVS_P_RE = re.compile(r"\(p\.([A-Za-z]{3}\d+(?:=|Ter|[A-Za-z]{3}))\)")


def _load_run_pipeline():
    spec = importlib.util.spec_from_file_location("run_pipeline", RUN_PIPELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rp = _load_run_pipeline()


# =============================================================================
# SYNTHETIC SELF-TEST -- must pass before real data is touched
# =============================================================================

def run_self_test():
    print("Running synthetic self-test...")

    # 1. HGVS-p extraction from a ClinVar-style Name field.
    name_missense = 'NM_000546.6(TP53):c.215C>G (p.Pro72Arg)'
    name_nonsense = 'NM_000546.6(TP53):c.375G>A (p.Trp125Ter)'
    name_synonymous = 'NM_000546.6(TP53):c.639A>G (p.Pro213=)'
    name_unparseable = 'NM_000546.6(TP53):c.375+1G>A'  # splice, no p. in parens

    for name, expected_consequence in [
        (name_missense, "missense"),
        (name_nonsense, "nonsense"),
        (name_synonymous, "synonymous"),
    ]:
        m = HGVS_P_RE.search(name)
        assert m, f"expected p. match in {name!r}"
        hgvs_p = f"p.{m.group(1)}"
        consequence, position = rp.parse_hgvs_pro(hgvs_p)
        assert consequence == expected_consequence, (
            f"{name!r} -> expected {expected_consequence}, got {consequence}"
        )
        assert position is not None

    m = HGVS_P_RE.search(name_unparseable)
    assert m is None, "unparseable name unexpectedly matched -- regex too loose"

    # 2. q_1 / q_2 heuristics on the parsed consequence, reusing pipeline logic.
    q1 = rp.q1_splicing_heuristic("missense")
    assert q1 == 0.05, f"expected 0.05 floor for missense, got {q1}"
    q2_missense = rp.q2_nmd_gate("missense", 72, rp.PROTEIN_LENGTH["TP53"])
    assert q2_missense == 0.03
    q2_nonsense_early = rp.q2_nmd_gate("nonsense", 10, rp.PROTEIN_LENGTH["TP53"])
    assert q2_nonsense_early == 0.95, "early nonsense should NOT escape NMD"
    q2_nonsense_late = rp.q2_nmd_gate(
        "nonsense", rp.PROTEIN_LENGTH["TP53"] - 5, rp.PROTEIN_LENGTH["TP53"]
    )
    assert q2_nonsense_late == 0.30, "late nonsense should escape NMD"

    # 3. n_missing_transitions / aggregate_distance on a synthetic merged row
    #    with no structural coverage (q_3/q_4 both nan) -- this is the realistic
    #    case for ClinVar VUS outside the 1TUP-covered 94-289 DBD range.
    row_no_structure = {"q_1": 0.05, "q_2": 0.03, "q_3": np.nan, "q_4": np.nan}
    dist, n_missing, action = rp.aggregate_distance(row_no_structure)
    assert n_missing == 2 and action == "flag_undefined" and math.isnan(dist), (
        "VUS outside structural coverage should flag_undefined, not silently "
        "renormalize or zero-fill -- check reweighting_protocol_v1.md compliance"
    )

    row_with_structure = {"q_1": 0.05, "q_2": 0.03, "q_3": 0.6, "q_4": 0.4}
    dist2, n_missing2, action2 = rp.aggregate_distance(row_with_structure)
    assert n_missing2 == 0 and action2 == "complete"

    print("  Self-test PASSED: HGVS-p extraction, q1/q2 heuristics, "
          "missing-transition policy all consistent with run_pipeline.py.\n")


# =============================================================================
# PREFLIGHT -- confirm real ClinVar export schema before referencing columns
# =============================================================================

def resolve_columns(df: pd.DataFrame) -> dict:
    resolved = {}
    missing = []
    for key, aliases in COLUMN_ALIASES.items():
        found = next((a for a in aliases if a in df.columns), None)
        if found is None:
            missing.append(key)
        resolved[key] = found

    if missing:
        raise ValueError(
            f"Could not resolve required column(s) {missing} against any known "
            f"alias.\n\nACTUAL COLUMNS IN {CLINVAR_RAW_PATH.name}:\n"
            f"  {list(df.columns)}\n\n"
            f"Add the correct column name to COLUMN_ALIASES for the missing "
            f"key(s) above and rerun. Not guessing past this point."
        )
    return resolved


# =============================================================================
# REAL-DATA MERGE
# =============================================================================

def load_and_filter_clinvar(cols: dict) -> tuple[pd.DataFrame, dict]:
    # Real export confirmed tab-delimited (.tsv), not comma. sep=None with
    # the python engine auto-detects, so this works for either.
    df = pd.read_csv(CLINVAR_RAW_PATH, sep=None, engine="python")
    resolved = resolve_columns(df)

    gene_col = resolved["gene"]
    type_col = resolved["type"]
    sig_col = resolved["clinical_significance"]
    var_col = resolved["variation"]
    acc_col = resolved["accession"]

    counts = {"raw_rows": len(df)}
    print(f"  Raw ClinVar rows: {len(df)}")
    print(f"  Unique values in '{sig_col}': {sorted(df[sig_col].dropna().unique())[:10]}")
    print(f"  Type breakdown: {df[type_col].value_counts().to_dict()}")

    df = df[df[gene_col].astype(str).str.contains("TP53", na=False)]
    counts["after_gene_filter"] = len(df)

    # "G: Uncertain significance" (Germline-prefixed) confirmed as the real
    # value -- .contains() not == , since the prefix isn't guaranteed stable
    # across export dates.
    df = df[df[sig_col].astype(str).str.lower().str.contains("uncertain significance", na=False)]
    counts["after_significance_filter"] = len(df)
    print(f"  After TP53 + 'uncertain significance' filter: {len(df)}")

    if df.empty:
        raise ValueError(
            f"Zero rows survived the filter. Check the exact string in "
            f"'{sig_col}' printed above -- update the filter string rather "
            f"than loosening it silently."
        )

    non_snv = df[~df[type_col].isin(SUPPORTED_TYPES)]
    counts["excluded_non_snv"] = len(non_snv)
    df = df[df[type_col].isin(SUPPORTED_TYPES)]
    counts["snv_rows"] = len(df)
    print(f"  Excluded {len(non_snv)} non-SNV rows (indel/CNV/deletion/etc, "
          f"out of scope for parse_hgvs_pro): {non_snv[type_col].value_counts().to_dict()}")
    print(f"  SNV rows proceeding to HGVS-p parsing: {len(df)}")

    df = df.rename(columns={var_col: "clinvar_variation", acc_col: "clinvar_accession"})
    return df[["clinvar_variation", "clinvar_accession"]].reset_index(drop=True), counts


def build_vus_rows(clinvar_df: pd.DataFrame, struct_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    counts = {"snv_rows_input": len(clinvar_df), "hgvs_p_parsed": 0, "hgvs_p_unparseable": 0}
    records = []

    for _, row in clinvar_df.iterrows():
        m = HGVS_P_RE.search(str(row["clinvar_variation"]))
        if not m:
            counts["hgvs_p_unparseable"] += 1
            continue
        hgvs_p = f"p.{m.group(1)}"
        consequence, position = rp.parse_hgvs_pro(hgvs_p)
        if consequence is None:
            counts["hgvs_p_unparseable"] += 1
            continue
        counts["hgvs_p_parsed"] += 1

        q1 = rp.q1_splicing_heuristic(consequence)
        q2 = rp.q2_nmd_gate(consequence, position, rp.PROTEIN_LENGTH["TP53"])

        records.append({
            "variant_id": f"clinvar:{row['clinvar_accession']}",
            "gene": "TP53",
            "condition": "clinvar_vus",
            "is_canonical_source": True,
            "source_file": "clinvar_tp53_vus_raw",
            "consequence": consequence,
            "position": position,
            "raw_score": np.nan,  # no functional assay score for ClinVar-only entries
            "q_1": q1,
            "q_2": q2,
        })

    vus_df = pd.DataFrame.from_records(records)
    if vus_df.empty:
        return vus_df, counts

    vus_df = vus_df.merge(
        struct_df[["canonical_position", "q_3", "q_4"]],
        left_on="position", right_on="canonical_position", how="left",
    ).drop(columns=["canonical_position"])

    vus_df["function_class"] = "VUS"  # hard-set: not derived via assign_function_class,
                                       # since there is no functional raw_score to direction-flip
    vus_df["n_missing_transitions"] = vus_df[["q_1", "q_2", "q_3", "q_4"]].isna().sum(axis=1)

    counts["no_structural_coverage"] = int((vus_df["q_3"].isna() & vus_df["q_4"].isna()).sum())
    counts["merged"] = len(vus_df)
    return vus_df[OUTPUT_COLUMNS], counts


def write_report(counts: dict, distance_summary: pd.DataFrame | None):
    lines = ["# ClinVar TP53 VUS Merge Report -- v1\n"]
    lines.append("## Row-level funnel\n")
    for k, v in counts.items():
        lines.append(f"- {k}: {v}")
    if counts.get("total", 0):
        pct_parsed = 100 * counts.get("hgvs_p_parsed", 0) / counts["total"]
        lines.append(f"\nParsed {pct_parsed:.1f}% of raw ClinVar VUS rows to a usable consequence/position.")
    if "no_structural_coverage" in counts and counts.get("merged", 0):
        pct_no_struct = 100 * counts["no_structural_coverage"] / counts["merged"]
        lines.append(
            f"{pct_no_struct:.1f}% of merged VUS rows have no structural coverage "
            f"(outside 1TUP's 94-289 DBD range) -- these will flag_undefined under "
            f"aggregate_distance() per reweighting_protocol_v1.md, not be silently scored."
        )
    if distance_summary is not None:
        lines.append("\n## D(mu) by function_class (post-merge, variant_distance_scores_v2.csv)\n")
        lines.append(distance_summary.to_markdown())
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    run_self_test()

    if not CLINVAR_RAW_PATH.exists():
        print(f"[STOP] {CLINVAR_RAW_PATH.name} not found in {DATA_DIR}.")
        print("Download it from ClinVar's TP53 gene page (filter: Clinical "
              "significance = Uncertain significance, export as CSV) and "
              "place it here before rerunning.")
        return
    if not TP53_STRUCT_PATH.exists():
        print(f"[STOP] {TP53_STRUCT_PATH.name} not found. This should already "
              "exist as a run_pipeline.py output -- not recomputing it here.")
        return
    if not FEATURES_V1_PATH.exists():
        print(f"[STOP] {FEATURES_V1_PATH.name} not found.")
        return

    print("\nLoading and filtering ClinVar export...")
    clinvar_df, filter_counts = load_and_filter_clinvar(COLUMN_ALIASES)

    struct_df = pd.read_csv(TP53_STRUCT_PATH)
    vus_df, parse_counts = build_vus_rows(clinvar_df, struct_df)
    counts = {**filter_counts, **parse_counts}

    if vus_df.empty:
        print("[STOP] No ClinVar VUS rows survived HGVS-p parsing. See counts below.")
        write_report(counts, None)
        print(f"Wrote {REPORT_PATH.name} with the funnel breakdown.")
        return

    v1_df = pd.read_csv(FEATURES_V1_PATH)
    # v1 may be missing function_class for some rows (already known, see
    # function_class_schema_audit_v1.md) -- not touched here, only appended to.
    v2_df = pd.concat([v1_df, vus_df], ignore_index=True)
    v2_df.to_csv(FEATURES_V2_PATH, index=False)
    print(f"\nWrote {FEATURES_V2_PATH.name}: {len(v1_df)} v1 rows + {len(vus_df)} VUS rows = {len(v2_df)} total")

    dist_results = vus_df.apply(
        lambda r: pd.Series(
            rp.aggregate_distance(r), index=["distance_score", "n_missing_transitions", "policy_action"]
        ),
        axis=1,
    )
    vus_scored = pd.concat([vus_df.drop(columns=["n_missing_transitions"]), dist_results], axis=1)
    vus_scored[["variant_id", "gene", "distance_score", "n_missing_transitions", "policy_action", "function_class"]] \
        .to_csv(DISTANCES_V2_PATH, index=False)
    print(f"Wrote {DISTANCES_V2_PATH.name}: {len(vus_scored)} VUS distance scores")

    # NOTE: row_count is deliberately computed on variant_id, not
    # distance_score. flag_undefined rows have distance_score = NaN BY
    # DEFINITION (that's the whole point of the policy) -- aggregating
    # 'count' directly on distance_score would report 0 there and read as
    # "zero flag_undefined rows," which is wrong and was caught during
    # Day 44 testing before shipping.
    summary = vus_scored.groupby("policy_action").agg(
        row_count=("variant_id", "count"),
        mean_dmu=("distance_score", "mean"),
        median_dmu=("distance_score", "median"),
    )
    print("\nVUS D(mu) summary by policy_action:")
    print(summary)

    write_report(counts, summary)
    print(f"\nWrote {REPORT_PATH.name}")


if __name__ == "__main__":
    main()