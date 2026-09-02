"""
mavedb_dataset_fetch.py

STATUS: SKELETON ONLY. Not functional. Do not run.

Purpose: structure for Day 31's data acquisition step -- pulling BRCA1/TP53
functional assay datasets from MaveDB for the Mutation-to-Meaning validation
set. Written the day before acquisition opens (Day 30) so Day 31 starts from
a structured file instead of a blank one. Per phase-boundary discipline, no
network calls, no parsing logic, and no execution happen today.

Datasets targeted tomorrow (see day31_acquisition_plan.md for exact
accessions / search terms):
    - Findlay et al. 2018 (BRCA1 SGE)                  -> Layer 5 readout
    - Starita et al. 2015 (BRCA1 RING domain)           -> Layer 5 readout
    - Kato et al. 2003 (TP53 yeast transactivation)     -> Layer 5 readout
    - Giacomelli et al. 2018 (TP53 CRISPR sat. mutagenesis) -> Layer 5 readout

All four are Layer 5 (Cellular Phenotype) readouts for this initial
validation set -- per the missing-data policy locked in aggregate_metric_v1.md
on Day 30, Layer 5 missingness is NOT expected to be an issue here; that risk
applies later (Days 91+) when extending to ClinVar variants broadly, which
lack functional assay data.
"""

# import requests  # or whatever MaveDB client library is decided on Day 31
# import pandas as pd


def fetch_dataset(accession):
    """
    Retrieve a single MaveDB dataset by its accession/URN.

    Args:
        accession (str): MaveDB accession/URN for the target dataset
            (e.g. the Findlay et al. 2018 BRCA1 SGE score set).

    Returns:
        raw_data: whatever the MaveDB API/client returns for this dataset --
            format (JSON, DataFrame, etc.) to be pinned down Day 31 once the
            actual API response shape is confirmed against real accessions,
            not assumed here.

    TODO (Day 31):
        - Confirm MaveDB API endpoint / authentication requirements (if any)
        - Decide: direct REST call vs. an existing MaveDB Python client
        - Handle rate limiting / retries if the API requires it
        - Do NOT guess the response schema -- fetch one real dataset first,
          inspect it, THEN write the parsing logic in parse_variant_scores
          below. This mirrors the no-debugging-sessions rule: confirm the
          actual shape before writing code against an assumed one.
    """
    raise NotImplementedError("Skeleton only -- implement Day 31 after confirming MaveDB response format.")


def parse_variant_scores(raw_data):
    """
    Convert a raw MaveDB dataset response into a standardized variant-score
    table usable by the rest of the Mutation-to-Meaning pipeline.

    Args:
        raw_data: output of fetch_dataset() for one dataset.

    Returns:
        A structure (likely a DataFrame) with, at minimum:
            - variant identifier (HGVS or equivalent, to be confirmed against
              actual MaveDB output -- do not assume a specific notation here)
            - functional score (raw, as reported by the original assay)
            - score interpretation / classification if provided by the
              dataset (e.g. MaveDB's own functional classification, separate
              from your own Layer 5 mapping below)

    TODO (Day 31):
        - Confirm variant ID format actually returned (HGVS c./p. notation?
          genomic coordinates? something MaveDB-specific?) -- this affects
          how these variants get joined against BRCA1/TP53 ClinVar records
          later, so get it right from real data, not assumption.
        - Decide handling for any within-dataset missing/null scores.
        - Note explicitly whether each of the four target datasets needs its
          own parsing branch (different assays report scores differently --
          e.g. SGE functional scores vs. yeast transactivation percentages
          vs. CRISPR-based fitness scores) or whether one shared parser
          suffices with per-dataset config only. Likely the former; confirm
          against real data before assuming a single shared parser works.
    """
    raise NotImplementedError("Skeleton only -- implement Day 31 after inspecting real dataset structure.")


def map_to_layer5(scores):
    """
    Map a parsed variant-score table onto Layer 5 (Cellular Phenotype) of the
    Mutation-to-Meaning six-layer architecture, per layers_v1.md.

    Args:
        scores: output of parse_variant_scores() for one dataset.

    Returns:
        A structure aligning each variant's functional score to a Layer 5
        preservation probability (p) or equivalent representation consistent
        with the aggregate metric's expected per-layer input format, per
        aggregate_metric_v1.md as finalized Day 30 (post directionality fix
        and missing-data policy lock).

    TODO (Day 31):
        - Confirm the exact input format aggregate_metric_v1.md's corrected
          formula expects for a Layer 5 value (probability in (0,1)? raw
          score requiring a transform first?) -- check the actual
          Day-30-updated doc, do not assume it matches this skeleton's
          docstring.
        - Decide the score-to-probability transform per dataset: each of the
          four assays has a different scale/direction (e.g. SGE functional
          scores are typically bimodal -- functional vs. non-functional --
          while yeast transactivation is often a continuous percentage of
          wild-type activity). A single linear rescaling may not be
          appropriate across all four; confirm against each dataset's
          reported score distribution before choosing a transform.
        - Since all four target datasets ARE this validation set's Layer 5
          readout (per aggregate_metric_v1.md's Day 30 caveat), there should
          be no missing-Layer-5 cases here -- if any variant lacks a score
          after parsing, that's a data issue worth flagging explicitly
          rather than silently applying the missing-data policy.
    """
    raise NotImplementedError("Skeleton only -- implement Day 31 after confirming aggregate metric's expected Layer 5 input format.")


if __name__ == "__main__":
    raise RuntimeError(
        "This is a Day 30 skeleton, not a runnable script. "
        "Do not execute before Day 31 phase boundary -- see forward note."
    )