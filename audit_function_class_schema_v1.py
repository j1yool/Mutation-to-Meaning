"""
Day 44 Block 3, Step 2 — function_class schema audit.

Purpose: determine, from the actual file (not memory or assumption),
whether variant_layer_features_v1.csv contains a ClinVar-style VUS label
suitable for the planned "VUS clusters at intermediate D(mu)" test, or
whether it only contains the functional-assay tri-class label
(benign/intermediate/deleterious) produced by assign_function_class()
in layer_feature_extraction2.py.

Writes results to a named file. No terminal one-liners relied on for
downstream decisions.

Defaults to its own folder as the data directory, per run_pipeline.py's
convention.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
INPUT_CSV = DATA_DIR / "variant_layer_features_v1.csv"
OUTPUT_MD = DATA_DIR / "function_class_schema_audit_v1.md"

CLINVAR_VUS_LABELS = {
    "vus",
    "uncertain significance",
    "uncertain_significance",
    "likely pathogenic",
    "likely_pathogenic",
    "likely benign",
    "likely_benign",
    "pathogenic",
    "benign",  # ambiguous: also a functional-assay label; handled below
}


def audit(input_csv: Path) -> dict:
    if not input_csv.exists():
        raise FileNotFoundError(
            f"Expected input at {input_csv}. This script assumes it sits "
            f"in the same folder as variant_layer_features_v1.csv."
        )

    class_counts_by_gene = defaultdict(Counter)
    missing_fc_by_arm = Counter()  # source_file, to check TP53_68a hypothesis
    total_rows = 0

    with input_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"gene", "function_class", "source_file", "is_canonical_source"}
        missing_cols = required_cols - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(
                f"Expected columns {required_cols} not found in header. "
                f"Actual header: {reader.fieldnames}. Refusing to proceed "
                f"on an unconfirmed schema."
            )

        for row in reader:
            total_rows += 1
            gene = row["gene"]
            fc = row["function_class"].strip()
            class_counts_by_gene[gene][fc if fc else "<blank>"] += 1
            if not fc:
                missing_fc_by_arm[row["source_file"]] += 1

    observed_labels = set()
    for counts in class_counts_by_gene.values():
        observed_labels.update(counts.keys())
    observed_labels.discard("<blank>")

    clinvar_style_present = bool(observed_labels & CLINVAR_VUS_LABELS - {"benign"})
    # 'benign' alone is ambiguous (functional-assay tri-class also uses it),
    # so real ClinVar-style presence requires a tier word beyond 'benign'.
    has_intermediate_only_triclass = observed_labels <= {
        "benign",
        "intermediate",
        "deleterious",
    }

    if has_intermediate_only_triclass and not clinvar_style_present:
        verdict = (
            "NO_CLINVAR_VUS_LABEL — function_class is a functional-assay "
            "tri-class (benign/intermediate/deleterious) from "
            "assign_function_class(raw_score). No ClinVar VUS tier is "
            "present. 'intermediate' is the nearest analog but is not "
            "confirmed equivalent to ClinVar VUS."
        )
    elif clinvar_style_present:
        verdict = (
            "CLINVAR_LABELS_PRESENT — at least one ClinVar-style tier "
            "(beyond the tri-class) was found in function_class."
        )
    else:
        verdict = (
            "UNRECOGNIZED_LABEL_SET — function_class contains values that "
            "are neither the known tri-class nor recognized ClinVar tiers. "
            "Do not proceed to Block 4 scoring until these are identified."
        )

    return {
        "total_rows": total_rows,
        "class_counts_by_gene": class_counts_by_gene,
        "missing_fc_by_arm": missing_fc_by_arm,
        "observed_labels": observed_labels,
        "verdict": verdict,
    }


def write_report(results: dict, output_md: Path) -> None:
    lines = []
    lines.append("# function_class Schema Audit — v1\n")
    lines.append(f"Total rows: {results['total_rows']}\n")
    lines.append("## function_class counts by gene\n")
    lines.append("| gene | function_class | count |")
    lines.append("|---|---|---|")
    for gene, counts in sorted(results["class_counts_by_gene"].items()):
        for label, n in sorted(counts.items()):
            lines.append(f"| {gene} | {label} | {n} |")

    lines.append("\n## Blank function_class rows by source_file (arm)\n")
    lines.append("| source_file | rows with blank function_class |")
    lines.append("|---|---|")
    for arm, n in sorted(results["missing_fc_by_arm"].items()):
        lines.append(f"| {arm} | {n} |")

    lines.append(f"\n## Verdict\n\n{results['verdict']}\n")
    lines.append(
        "\n## Consequence for Day 44 Block 4\n\n"
        "The originally planned VUS-clustering test "
        "('Pathogenic/Likely pathogenic/VUS/Likely benign/Benign') cannot "
        "run against this file as-is — that label set is not present. "
        "Block 4 must either (a) pull ClinVar's own VUS-labeled rows and "
        "merge them in via layer_feature_extraction2.py's confirmed schema, "
        "or (b) explicitly reframe today's test around the tri-class "
        "'intermediate' label, stating plainly that this is a functional-"
        "assay category, not a ClinVar significance tier, before drawing "
        "any conclusion from it.\n"
    )

    output_md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    results = audit(INPUT_CSV)
    write_report(results, OUTPUT_MD)
    print(f"Wrote {OUTPUT_MD}")
    print(f"VERDICT: {results['verdict']}")