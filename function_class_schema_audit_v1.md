# function_class Schema Audit — v1

Total rows: 28715

## function_class counts by gene

| gene | function_class | count |
|---|---|---|
| BRCA1 | benign | 1162 |
| BRCA1 | deleterious | 938 |
| BRCA1 | intermediate | 1793 |
| TP53 | <blank> | 16564 |
| TP53 | benign | 4215 |
| TP53 | deleterious | 1456 |
| TP53 | intermediate | 2587 |

## Blank function_class rows by source_file (arm)

| source_file | rows with blank function_class |
|---|---|
| TP53_68a | 8274 |
| TP53_68b | 16 |
| TP53_68c | 8274 |

## Verdict

NO_CLINVAR_VUS_LABEL — function_class is a functional-assay tri-class (benign/intermediate/deleterious) from assign_function_class(raw_score). No ClinVar VUS tier is present. 'intermediate' is the nearest analog but is not confirmed equivalent to ClinVar VUS.


## Consequence for Day 44 Block 4

The originally planned VUS-clustering test ('Pathogenic/Likely pathogenic/VUS/Likely benign/Benign') cannot run against this file as-is — that label set is not present. Block 4 must either (a) pull ClinVar's own VUS-labeled rows and merge them in via layer_feature_extraction2.py's confirmed schema, or (b) explicitly reframe today's test around the tri-class 'intermediate' label, stating plainly that this is a functional-assay category, not a ClinVar significance tier, before drawing any conclusion from it.
