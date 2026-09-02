"""
filter_alphamissense_tp53.py

Day 58 | Mutation-to-Meaning Distance

Purpose
-------
AlphaMissense_aa_substitutions.tsv.gz is the correct download -- it's
the full genome-wide release (all human proteins, ~216M rows), which is
why it doesn't have "TP53" or "P04637" in its filename. This script
filters it down to TP53 only, producing the file
compute_t2_proxy_v2.py's auto-discovery expects.

Why streaming, not pandas.read_csv directly
--------------------------------------------
Decompressed, this file is roughly 8-10GB across ~216M rows. Loading it
whole into a DataFrame is unnecessary and slow for a simple row filter.
This reads the gzip stream line-by-line with the stdlib csv module,
writes matching rows as they're found, and never holds more than one
row in memory at a time.

Discipline
----------
- Schema is checked against the REAL header row before any filtering
  starts. If the column layout doesn't match what's expected,
  sys.exit() with the real header -- do not guess which column is
  uniprot_id.
- Self-test runs first, against a small synthetic gzipped fixture with
  hand-derivable expected output, before the real (large, slow) file
  is touched.
- Progress is logged periodically during the real run since this will
  take a few minutes -- silence for minutes without feedback looks
  like a hang.

Usage
-----
    python filter_alphamissense_tp53.py --self-test-only
    python filter_alphamissense_tp53.py
    python filter_alphamissense_tp53.py --input <path> --output <path>
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import csv
import gzip
import time
import argparse
import logging
import tempfile
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("filter_alphamissense_tp53.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

TP53_UNIPROT_ID = "P04637"
SEARCH_ROOT = Path(__file__).resolve().parent

# AlphaMissense's documented public release schema. Checked against the
# real header before processing -- not assumed.
REQUIRED_AM_COLS = {"uniprot_id", "protein_variant", "am_pathogenicity", "am_class"}

PROGRESS_LOG_EVERY_N_ROWS = 5_000_000


def filter_tsv_gz(input_path: str, output_path: str, target_uniprot_id: str) -> tuple[int, int]:
    """
    Streams input_path (gzipped TSV), writes rows where the uniprot_id
    column matches target_uniprot_id to output_path (plain TSV, with
    header). Returns (total_rows_scanned, rows_matched).

    Raises via sys.exit on schema mismatch -- checked against the real
    header of input_path, not assumed.
    """
    opener = gzip.open if str(input_path).endswith(".gz") else open

    with opener(input_path, "rt", newline="") as fin:
        # AlphaMissense's public release prepends comment lines (e.g.
        # "# Copyright 2023 DeepMind Technologies Limited") before the
        # real header -- confirmed by the real file's actual first line
        # on the first live run. Skip all leading '#' lines; the first
        # non-comment line is the true header.
        header = None
        comment_lines_skipped = 0
        for line in fin:
            if line.startswith("#"):
                comment_lines_skipped += 1
                continue
            header = next(csv.reader([line], delimiter="\t"))
            break

        if header is None:
            sys.exit(f"FATAL: {input_path} contains only comment lines, no header found.")
        if comment_lines_skipped > 0:
            log.info(f"Skipped {comment_lines_skipped} leading comment line(s) "
                     f"before header.")

        reader = csv.reader(fin, delimiter="\t")

        missing = REQUIRED_AM_COLS - set(header)
        if missing:
            sys.exit(
                f"FATAL: {input_path} is missing expected column(s) {missing}.\n"
                f"REAL HEADER (after skipping {comment_lines_skipped} comment "
                f"line(s)): {header}\n"
                f"AlphaMissense's documented schema is uniprot_id, "
                f"protein_variant, am_pathogenicity, am_class -- if the "
                f"real header uses different names, update REQUIRED_AM_COLS "
                f"and the column-index lookup below explicitly. Do not guess."
            )

        uniprot_idx = header.index("uniprot_id")

        with open(output_path, "w", newline="") as fout:
            writer = csv.writer(fout, delimiter="\t")
            writer.writerow(header)

            total = 0
            matched = 0
            start = time.time()

            for row in reader:
                total += 1
                if row[uniprot_idx] == target_uniprot_id:
                    writer.writerow(row)
                    matched += 1

                if total % PROGRESS_LOG_EVERY_N_ROWS == 0:
                    elapsed = time.time() - start
                    log.info(
                        f"  scanned {total:,} rows "
                        f"({elapsed:.0f}s elapsed, "
                        f"{total/max(elapsed,0.001):,.0f} rows/sec) -- "
                        f"{matched} {target_uniprot_id} matches so far"
                    )

    return total, matched


# ----------------------------------------------------------------------
# SELF-TEST
# ----------------------------------------------------------------------

def run_self_test():
    log.info("=" * 60)
    log.info("SELF-TEST: filter_tsv_gz")
    log.info("=" * 60)

    fixture_data_rows = [
        ["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"],
        ["P04637", "R175H", "0.9912", "likely_pathogenic"],
        ["P38398", "R1699W", "0.8801", "likely_pathogenic"],
        ["P04637", "R248Q", "0.9845", "likely_pathogenic"],
        ["Q9Y6K9", "A100V", "0.1203", "likely_benign"],
        ["P04637", "Y220C", "0.9203", "likely_pathogenic"],
    ]
    expected_matched = 3  # three P04637 rows
    expected_total = 5    # five data rows (header, comments not counted)

    with tempfile.TemporaryDirectory() as tmpdir:
        fixture_gz = Path(tmpdir) / "fixture.tsv.gz"
        fixture_out = Path(tmpdir) / "fixture_filtered.tsv"

        # Mirrors the real file's structure: leading comment lines before
        # the header, confirmed necessary by the real file's actual first
        # line on the first live run ("# Copyright 2023 DeepMind ...").
        with gzip.open(fixture_gz, "wt", newline="") as f:
            f.write("# Copyright 2023 Fake Corp\n")
            f.write("#\n")
            writer = csv.writer(f, delimiter="\t")
            writer.writerows(fixture_data_rows)

        total, matched = filter_tsv_gz(str(fixture_gz), str(fixture_out), TP53_UNIPROT_ID)

        if total != expected_total:
            sys.exit(f"[SELF-TEST FAIL] scanned {total} rows, expected {expected_total}.")
        if matched != expected_matched:
            sys.exit(f"[SELF-TEST FAIL] matched {matched} rows, expected {expected_matched}.")

        with open(fixture_out) as f:
            out_reader = csv.reader(f, delimiter="\t")
            out_header = next(out_reader)
            out_rows = list(out_reader)

        if out_header != fixture_data_rows[0]:
            sys.exit(f"[SELF-TEST FAIL] output header {out_header} != {fixture_data_rows[0]}")
        expected_output_rows = [r for r in fixture_data_rows[1:] if r[0] == TP53_UNIPROT_ID]
        if out_rows != expected_output_rows:
            sys.exit(
                f"[SELF-TEST FAIL] output rows {out_rows} != "
                f"expected {expected_output_rows}"
            )

    log.info("Self-test: PASS (3/3 P04637 rows correctly filtered from "
             "5-row synthetic fixture WITH leading comment lines matching "
             "the real file's structure, header preserved, non-matches excluded)")
    log.info("=" * 60)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def find_input_file(search_root: Path) -> str:
    candidates = list(search_root.rglob("AlphaMissense_aa_substitutions.tsv.gz"))
    if not candidates:
        # case-insensitive fallback
        candidates = [p for p in search_root.rglob("*")
                      if p.name.lower() == "alphamissense_aa_substitutions.tsv.gz"]
    if not candidates:
        sys.exit(
            f"FATAL: could not find AlphaMissense_aa_substitutions.tsv.gz "
            f"under {search_root}.\n"
            f"Download it from:\n"
            f"  https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz\n"
            f"and place it anywhere under this folder, or pass its path "
            f"explicitly via --input."
        )
    if len(candidates) > 1:
        sys.exit(
            f"FATAL: found {len(candidates)} copies:\n"
            + "\n".join(f"  {c}" for c in candidates)
            + "\nPass the correct one explicitly via --input."
        )
    log.info(f"Auto-discovered input file -> {candidates[0]}")
    return str(candidates[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None,
                         help="Path to AlphaMissense_aa_substitutions.tsv.gz. "
                              "Auto-discovered if omitted.")
    parser.add_argument("--output", default=None,
                         help="Output path. Defaults to "
                              "alphamissense_tp53_predictions.tsv next to input.")
    parser.add_argument("--uniprot-id", default=TP53_UNIPROT_ID,
                         help=f"Default: {TP53_UNIPROT_ID} (TP53). Override "
                              f"to filter for a different gene.")
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()

    run_self_test()
    if args.self_test_only:
        log.info("Self-test-only mode: exiting before real file processing.")
        return

    if args.input is None:
        args.input = find_input_file(SEARCH_ROOT)
    if not Path(args.input).exists():
        sys.exit(f"FATAL: input file not found at {args.input}")

    if args.output is None:
        gene_label = "tp53" if args.uniprot_id == TP53_UNIPROT_ID else args.uniprot_id
        args.output = str(Path(args.input).parent / f"alphamissense_{gene_label}_predictions.tsv")

    log.info(f"Filtering {args.input} -> {args.output} "
             f"(uniprot_id == {args.uniprot_id})")
    log.info("This is a ~200M-row genome-wide file -- expect several "
             "minutes. Progress logs every 5M rows scanned.")

    start = time.time()
    total, matched = filter_tsv_gz(args.input, args.output, args.uniprot_id)
    elapsed = time.time() - start

    log.info(f"DONE in {elapsed:.0f}s. Scanned {total:,} total rows, "
             f"matched {matched:,} rows for uniprot_id == {args.uniprot_id}.")
    log.info(f"Output written to {args.output}")

    if matched == 0:
        log.warning(
            f"Zero rows matched uniprot_id == '{args.uniprot_id}'. This "
            f"likely means the column name assumption was wrong even "
            f"though the header check passed (e.g. uniprot_id values use "
            f"a different format than expected) -- inspect the real file's "
            f"first few data rows manually before trusting downstream results."
        )


if __name__ == "__main__":
    main()