"""
acquire_variant_layer_v3.py

Writes variant_layer_features_v3.csv as an explicit supersession of v2.
v2 is never overwritten.

CONFIRMED SCHEMAS (verified against real uploaded files, not assumed):
  - v2 (variant_layer_features_v2.csv): 29,316 rows, 14 columns.
    The 601 ClinVar TP53 VUS rows are ALREADY IN v2, identified by
    source_file == 'clinvar_tp53_vus_raw' (equivalently
    condition == 'clinvar_vus'). Their variant_id column holds VCV
    accessions in the form 'clinvar:VCV004189277'.
  - MaveDB scores files (00000068-a-1, -b-1, -c-1): 3 columns exactly
    -- accession, hgvs_pro, score. accession format:
    'urn:mavedb:00000068-a-1#1'. hgvs_pro format: 'p.Met384=' (synonymous),
    'p.Asp391Glu' (missense), etc.

What this script does:
  1. Loads v2, extracts the 601-row VUS subset by source_file filter
     (no separate VUS file exists -- there never was one).
  2. Strips the 'clinvar:' prefix from variant_id to get bare VCV IDs
     (eutils wants 'VCV004189277', not 'clinvar:VCV004189277').
  3. Queries ClinVar eutils esummary for those 601 VCVs, batched,
     rate-limited, extracts HGVSp where present.
  4. Loads the three local MaveDB scores CSVs directly (no API call --
     you already have these files; hitting the API again would be
     redundant network traffic for data already on disk).
  5. Adds protein_variant to both populations, builds v3 as a strict
     superset of v2 (all v2 columns preserved, protein_variant added,
     existing v2 rows enriched in place -- not duplicated).

Discipline enforced:
  - Self-test with 5 hand-derivable fixtures runs before any network call.
  - Schema is verified against real files at load time; sys.exit() with
    the real column list on any mismatch.
  - One diagnostic maximum per failure point.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import re
import time
import argparse
import logging
from pathlib import Path

import requests
import pandas as pd
import xml.etree.ElementTree as ET

# ----------------------------------------------------------------------
# CONFIG -- confirmed against real files on 2026-08-27
# ----------------------------------------------------------------------

CLINVAR_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CLINVAR_BATCH_SIZE = 200
CLINVAR_RATE_LIMIT_SLEEP = 0.34   # 3 req/sec without API key; 0.11 with key

EXPECTED_V2_ROWS = 29316
EXPECTED_VUS_ROWS = 601
EXPECTED_MAVEDB_ROWS_EACH = 8274

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("acquire_variant_layer_v3.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# STEP 1: extract the 601 VUS rows from v2 (no separate file exists)
# ----------------------------------------------------------------------

def load_v2_and_extract_vus(v2_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not Path(v2_path).exists():
        sys.exit(f"FATAL: v2 file not found at {v2_path}")

    v2 = pd.read_csv(v2_path)

    required_cols = {"source_file", "variant_id"}
    missing = required_cols - set(v2.columns)
    if missing:
        sys.exit(
            f"FATAL: v2 is missing expected column(s) {missing}.\n"
            f"REAL COLUMNS PRESENT: {list(v2.columns)}"
        )

    if len(v2) != EXPECTED_V2_ROWS:
        log.warning(
            f"v2 has {len(v2)} rows, expected {EXPECTED_V2_ROWS} per prior "
            f"confirmed count. Proceeding, but note this discrepancy in "
            f"RESEARCH_LOG.md."
        )

    vus = v2[v2["source_file"] == "clinvar_tp53_vus_raw"].copy()
    if len(vus) != EXPECTED_VUS_ROWS:
        sys.exit(
            f"FATAL: extracted {len(vus)} VUS rows via "
            f"source_file == 'clinvar_tp53_vus_raw', expected exactly "
            f"{EXPECTED_VUS_ROWS}. Do not proceed on a mismatched count -- "
            f"inspect v2's source_file values (real value counts):\n"
            f"{v2['source_file'].value_counts().to_string()}"
        )

    if not vus["variant_id"].str.startswith("clinvar:").all():
        bad = vus[~vus["variant_id"].str.startswith("clinvar:")]["variant_id"].head(5).tolist()
        sys.exit(
            f"FATAL: not all VUS variant_id values start with 'clinvar:'. "
            f"Examples of unexpected format: {bad}"
        )

    vus["vcv_bare"] = vus["variant_id"].str.replace("clinvar:", "", regex=False)
    log.info(f"Extracted {len(vus)} VUS rows from v2, VCV IDs stripped "
             f"to bare form (e.g. {vus['vcv_bare'].iloc[0]})")
    return v2, vus


# ----------------------------------------------------------------------
# STEP 2: ClinVar eutils pull for the 601 VUS rows
# ----------------------------------------------------------------------

def resolve_vcv_to_uid(vcv_bare_ids: list[str], api_key: str | None,
                        sleep_s: float) -> dict[str, str]:
    """
    ClinVar's esummary endpoint requires internal numeric UIDs, not the
    public-facing VCV accession -- confirmed by the FATAL error on the
    first real run (esummary with id=VCV... returned an <ERROR> node
    and zero <DocumentSummary> elements). This resolves VCV -> UID via
    esearch first, batched by OR-joined accession terms with usehistory,
    so this stays at ~4 requests total rather than 601 individual ones.
    """
    batches = [vcv_bare_ids[i:i + CLINVAR_BATCH_SIZE]
               for i in range(0, len(vcv_bare_ids), CLINVAR_BATCH_SIZE)]
    vcv_to_uid: dict[str, str] = {}

    for batch_num, batch in enumerate(batches, 1):
        term = " OR ".join(f"{acc}[All Fields]" for acc in batch)
        params = {
            "db": "clinvar",
            "term": term,
            "retmode": "json",
            "retmax": len(batch) * 2,  # headroom in case of multi-match
        }
        if api_key:
            params["api_key"] = api_key

        try:
            # POST, not GET: 200 OR-joined accession terms produces a URL
            # well beyond server URL-length limits (confirmed by a live
            # 414 Request-URI Too Large on the first real run). NCBI
            # eutils supports POST to the same endpoint for exactly this
            # case -- the query moves to the request body instead.
            resp = requests.post(f"{CLINVAR_EUTILS_BASE}/esearch.fcgi",
                                  data=params, timeout=30)
        except requests.exceptions.RequestException as e:
            sys.exit(
                f"FATAL: esearch request failed on resolve batch "
                f"{batch_num}/{len(batches)}: {e}"
            )
        if resp.status_code != 200:
            sys.exit(
                f"FATAL: esearch returned status {resp.status_code} on "
                f"resolve batch {batch_num}/{len(batches)}.\n"
                f"Response body (first 500 chars):\n{resp.text[:500]}"
            )

        try:
            data = resp.json()
            uid_list = data["esearchresult"]["idlist"]
        except (ValueError, KeyError) as e:
            sys.exit(
                f"FATAL: could not parse esearch JSON on resolve batch "
                f"{batch_num}/{len(batches)}: {e}\n"
                f"Raw response (first 500 chars):\n{resp.text[:500]}"
            )

        if not uid_list:
            log.warning(
                f"esearch resolve batch {batch_num}/{len(batches)} "
                f"returned zero UIDs for {len(batch)} accessions -- "
                f"these will show as missing HGVSp downstream."
            )
        else:
            # Fetch summaries for this batch's UIDs immediately so we can
            # read back the accession field and build an exact mapping,
            # rather than assuming esearch result order matches input order.
            uid_to_acc = _esummary_uid_to_accession(uid_list, api_key)
            for uid, returned_acc in uid_to_acc.items():
                bare = returned_acc.split(".")[0]  # strip version suffix
                if bare in batch:
                    vcv_to_uid[bare] = uid

        time.sleep(sleep_s)
        log.info(f"  resolve batch {batch_num}/{len(batches)}: "
                 f"{len(uid_list)} UIDs found for {len(batch)} accessions")

    unresolved = [v for v in vcv_bare_ids if v not in vcv_to_uid]
    log.info(f"VCV->UID resolution: {len(vcv_to_uid)}/{len(vcv_bare_ids)} resolved, "
             f"{len(unresolved)} unresolved")
    if unresolved:
        Path("clinvar_unresolved_vcv_v1.log").write_text("\n".join(unresolved))
        log.info("Unresolved VCV list written to clinvar_unresolved_vcv_v1.log")

    return vcv_to_uid


def _esummary_uid_to_accession(uids: list[str], api_key: str | None) -> dict[str, str]:
    """Single esummary call for a batch of numeric UIDs; returns uid -> accession."""
    params = {"db": "clinvar", "id": ",".join(uids), "retmode": "xml"}
    if api_key:
        params["api_key"] = api_key

    resp = requests.post(f"{CLINVAR_EUTILS_BASE}/esummary.fcgi", data=params, timeout=30)
    if resp.status_code != 200:
        sys.exit(
            f"FATAL: esummary (accession lookup) returned status "
            f"{resp.status_code}.\nResponse body (first 500 chars):\n"
            f"{resp.text[:500]}"
        )
    root = ET.fromstring(resp.text)
    docsums = root.findall(".//DocumentSummary")
    out = {}
    for doc in docsums:
        uid = doc.get("uid", "UNKNOWN")
        acc = None
        for el in doc.iter():
            if el.text and el.text.strip().startswith("VCV"):
                acc = el.text.strip()
                break
        if acc:
            out[uid] = acc
    return out


def fetch_clinvar_vus_hgvsp(vcv_bare_ids: list[str], api_key: str | None = None) -> pd.DataFrame:
    sleep_s = 0.11 if api_key else CLINVAR_RATE_LIMIT_SLEEP

    log.info("Step 2a: resolving VCV accessions to numeric ClinVar UIDs "
             "(esummary requires UIDs, not accessions)")
    vcv_to_uid = resolve_vcv_to_uid(vcv_bare_ids, api_key, sleep_s)

    if not vcv_to_uid:
        sys.exit(
            "FATAL: zero VCV accessions resolved to UIDs. The esearch "
            "term syntax ('{acc}[All Fields]') may not be matching -- "
            "inspect a raw esearch response manually before adjusting "
            "the query field."
        )

    resolved_uids = list(vcv_to_uid.values())
    uid_to_vcv = {v: k for k, v in vcv_to_uid.items()}  # uid -> bare vcv

    log.info(f"Step 2b: fetching full summaries for {len(resolved_uids)} "
             f"resolved UIDs to extract HGVSp")

    results = []
    missing_hgvsp = []
    batches = [resolved_uids[i:i + CLINVAR_BATCH_SIZE]
               for i in range(0, len(resolved_uids), CLINVAR_BATCH_SIZE)]

    for batch_num, batch in enumerate(batches, 1):
        params = {"db": "clinvar", "id": ",".join(batch), "retmode": "xml"}
        if api_key:
            params["api_key"] = api_key

        try:
            resp = requests.post(f"{CLINVAR_EUTILS_BASE}/esummary.fcgi",
                                  data=params, timeout=30)
        except requests.exceptions.RequestException as e:
            sys.exit(
                f"FATAL: network request to ClinVar eutils failed on batch "
                f"{batch_num}/{len(batches)}: {e}"
            )

        if resp.status_code != 200:
            sys.exit(
                f"FATAL: ClinVar eutils returned status {resp.status_code} "
                f"on batch {batch_num}/{len(batches)}.\n"
                f"Response body (first 500 chars):\n{resp.text[:500]}\n"
                f"If this is a 429, CLINVAR_RATE_LIMIT_SLEEP is too short."
            )

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as e:
            sys.exit(
                f"FATAL: could not parse ClinVar XML on batch "
                f"{batch_num}/{len(batches)}: {e}\n"
                f"Raw response (first 500 chars):\n{resp.text[:500]}"
            )

        docsums = root.findall(".//DocumentSummary")
        if not docsums:
            all_tags = sorted({el.tag for el in root.iter()})
            sys.exit(
                f"FATAL: no <DocumentSummary> elements found in ClinVar "
                f"response for batch {batch_num}.\n"
                f"REAL TOP-LEVEL TAGS PRESENT: {all_tags}\n"
                f"Inspect a raw response manually before adjusting the "
                f"XPath used here."
            )

        for doc in docsums:
            uid = doc.get("uid", "UNKNOWN")
            vcv_bare = uid_to_vcv.get(uid, f"UNKNOWN_UID_{uid}")
            hgvsp = None
            for el in doc.iter():
                if el.text and "p." in el.text and ":" in el.text:
                    hgvsp = el.text.strip()
                    break
            if hgvsp is None:
                missing_hgvsp.append(vcv_bare)
            results.append({"vcv_bare": vcv_bare, "hgvsp_raw": hgvsp})

        time.sleep(sleep_s)
        log.info(f"  batch {batch_num}/{len(batches)} done "
                 f"({len(docsums)} records, "
                 f"{sum(1 for r in results[-len(docsums):] if r['hgvsp_raw'])} with HGVSp)")

    df = pd.DataFrame(results)
    log.info(f"ClinVar pull complete: {len(df)} rows, "
             f"{len(missing_hgvsp)} missing HGVSp "
             f"({len(missing_hgvsp)/max(len(df),1)*100:.1f}%)")
    if missing_hgvsp:
        Path("clinvar_missing_hgvsp_v1.log").write_text("\n".join(missing_hgvsp))
        log.info("Missing-HGVSp VCV list written to clinvar_missing_hgvsp_v1.log")
    return df


# ----------------------------------------------------------------------
# STEP 3: load local MaveDB files (no API call -- files already on disk)
# ----------------------------------------------------------------------

def load_mavedb_local(mavedb_paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in mavedb_paths:
        if not Path(path).exists():
            sys.exit(f"FATAL: MaveDB scores file not found at {path}")
        df = pd.read_csv(path)
        expected_cols = {"accession", "hgvs_pro", "score"}
        if set(df.columns) != expected_cols:
            sys.exit(
                f"FATAL: {path} has unexpected columns.\n"
                f"EXPECTED: {sorted(expected_cols)}\n"
                f"REAL: {list(df.columns)}"
            )
        if len(df) != EXPECTED_MAVEDB_ROWS_EACH:
            log.warning(
                f"{path} has {len(df)} rows, expected "
                f"{EXPECTED_MAVEDB_ROWS_EACH}. Proceeding, note in log."
            )
        df["source_file_mavedb"] = Path(path).stem
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    log.info(f"Loaded {len(combined)} MaveDB rows from {len(mavedb_paths)} local files")
    return combined


# ----------------------------------------------------------------------
# STEP 4: build v3
# ----------------------------------------------------------------------

def normalize_protein_variant(hgvs_raw: str | None) -> str | None:
    """
    Normalizes HGVSp to bare protein_variant form.
    'NP_000537.3:p.Arg175His' -> 'p.Arg175His'
    'p.Met384=' -> 'p.Met384=' (already bare, MaveDB format)
    'c.1182A>C (p.Ter394Cys)' -> 'p.Ter394Cys' (ClinVar combined
        nucleotide+protein descriptor -- confirmed against real Day 58
        output. This has no colon, so it previously passed through
        unchanged and caused 0/601 VUS rows to fail downstream
        notation conversion while MaveDB rows, which are already
        clean HGVSp, converted at 100%. Named cause, fixed here.)
    """
    if hgvs_raw is None or not isinstance(hgvs_raw, str) or hgvs_raw == "":
        return None

    raw = hgvs_raw.strip()

    paren_match = re.search(r"\(p\.[A-Za-z\*]+\d+[A-Za-z\*=]+\)", raw)
    if paren_match:
        raw = paren_match.group(0)[1:-1]  # strip surrounding parens

    if ":" in raw:
        raw = raw.split(":")[-1].strip()
    return raw


def build_v3(v2: pd.DataFrame, vus: pd.DataFrame,
             clinvar_hgvsp: pd.DataFrame, mavedb: pd.DataFrame) -> pd.DataFrame:
    """
    v3 = v2 with protein_variant added:
      - for the 601 VUS rows: from ClinVar HGVSp (enriched in place)
      - for the MaveDB-sourced rows (8,274 x 3 TP53 + 3,893 BRCA1): from
        MaveDB's own hgvs_pro column, matched on accession == variant_id
        (v2's variant_id format confirmed to match MaveDB accession
        format exactly -- both use 'urn:mavedb:...#N')
    No rows are dropped or duplicated. v3 row count == v2 row count.
    """
    v3 = v2.copy()
    if "protein_variant" not in v3.columns:
        v3["protein_variant"] = None

    # -- enrich VUS rows from ClinVar --
    clinvar_hgvsp["protein_variant"] = clinvar_hgvsp["hgvsp_raw"].apply(normalize_protein_variant)
    vcv_to_pv = dict(zip(clinvar_hgvsp["vcv_bare"], clinvar_hgvsp["protein_variant"]))

    vus_mask = v3["source_file"] == "clinvar_tp53_vus_raw"
    v3_vcv_bare = v3.loc[vus_mask, "variant_id"].str.replace("clinvar:", "", regex=False)
    v3.loc[vus_mask, "protein_variant"] = v3_vcv_bare.map(vcv_to_pv)

    n_vus_filled = v3.loc[vus_mask, "protein_variant"].notna().sum()
    log.info(f"VUS rows enriched with protein_variant: {n_vus_filled}/601")

    # -- enrich MaveDB-sourced rows (TP53 68a/b/c) from local hgvs_pro --
    mavedb["protein_variant"] = mavedb["hgvs_pro"].apply(normalize_protein_variant)
    acc_to_pv = dict(zip(mavedb["accession"], mavedb["protein_variant"]))

    mavedb_mask = v3["source_file"].isin(["TP53_68a", "TP53_68b", "TP53_68c"])
    n_matched = v3.loc[mavedb_mask, "variant_id"].isin(acc_to_pv.keys()).sum()
    if n_matched == 0:
        sys.exit(
            f"FATAL: zero v2 variant_id values matched MaveDB accession "
            f"keys. Sample v2 variant_id (mavedb rows): "
            f"{v3.loc[mavedb_mask, 'variant_id'].head(3).tolist()}\n"
            f"Sample MaveDB accession: {mavedb['accession'].head(3).tolist()}\n"
            f"Formats do not align -- fix the join key before proceeding."
        )
    v3.loc[mavedb_mask, "protein_variant"] = v3.loc[mavedb_mask, "variant_id"].map(acc_to_pv)
    log.info(f"MaveDB-sourced rows enriched with protein_variant: "
             f"{n_matched}/{mavedb_mask.sum()}")

    if len(v3) != len(v2):
        sys.exit(
            f"FATAL: v3 row count ({len(v3)}) != v2 row count ({len(v2)}). "
            f"v3 must enrich in place, not add or drop rows. Aborting write."
        )

    return v3


# ----------------------------------------------------------------------
# SELF-TEST
# ----------------------------------------------------------------------

def run_self_test():
    log.info("=" * 60)
    log.info("SELF-TEST: normalize_protein_variant")
    log.info("=" * 60)
    fixtures = [
        ("NP_000537.3:p.Arg175His", "p.Arg175His"),
        ("p.Met384=",                "p.Met384="),
        (None,                        None),
        ("p.Asp391Glu",               "p.Asp391Glu"),
        ("",                           None),
        # Real ClinVar-format fixtures, confirmed against actual Day 58
        # output -- this is the exact bug pattern that caused 0/601 VUS
        # coverage before this fix.
        ("c.1182A>C (p.Ter394Cys)",   "p.Ter394Cys"),
        ("c.1173C>G (p.Asp391Glu)",   "p.Asp391Glu"),
        ("c.524G>A (p.Arg175His)",    "p.Arg175His"),
    ]
    failures = []
    for i, (raw, expected) in enumerate(fixtures, 1):
        actual = normalize_protein_variant(raw)
        status = "PASS" if actual == expected else "FAIL"
        log.info(f"  [{status}] fixture {i}: input={raw!r} "
                 f"expected={expected!r} actual={actual!r}")
        if status == "FAIL":
            failures.append(i)
    if failures:
        sys.exit(f"FATAL: self-test failed on fixture(s) {failures}. "
                  f"Real acquisition NOT started.")
    log.info(f"Self-test: PASS ({len(fixtures)}/{len(fixtures)} synthetic "
             f"fixtures matched expected values, including real ClinVar "
             f"combined-descriptor format)")
    log.info("=" * 60)


# ----------------------------------------------------------------------
# AUTO-DISCOVERY -- lets this run from VS Code's Run button with zero
# configured arguments. Searches the project tree under SEARCH_ROOT for
# each known filename. Explicit --flags always override auto-discovery.
# ----------------------------------------------------------------------

# Script lives in .../MUTATION TO MEANING/tests/ -- search from one level
# up so it covers /data, /code, /tests, etc. Adjust if your layout differs.
SEARCH_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILENAMES = {
    "v2_path": "variant_layer_features_v2.csv",
    "mavedb_a": "urn_mavedb_00000068-a-1_scores.csv",
    "mavedb_b": "urn_mavedb_00000068-b-1_scores.csv",
    "mavedb_c": "urn_mavedb_00000068-c-1_scores.csv",
}


def find_file(filename: str, search_root: Path) -> str:
    matches = list(search_root.rglob(filename))
    if not matches:
        sys.exit(
            f"FATAL: could not find '{filename}' anywhere under "
            f"{search_root}.\n"
            f"Either move the file under that folder, or pass its path "
            f"explicitly with the matching --flag (see --help)."
        )
    if len(matches) > 1:
        sys.exit(
            f"FATAL: found {len(matches)} copies of '{filename}' under "
            f"{search_root}, ambiguous which to use:\n"
            + "\n".join(f"  {m}" for m in matches)
            + f"\nPass the correct one explicitly with the matching --flag."
        )
    log.info(f"Auto-discovered {filename} -> {matches[0]}")
    return str(matches[0])


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-path", default=None,
                         help="Optional. Auto-discovered under the project "
                              "tree if omitted.")
    parser.add_argument("--mavedb-a", default=None, help="Optional. Auto-discovered if omitted.")
    parser.add_argument("--mavedb-b", default=None, help="Optional. Auto-discovered if omitted.")
    parser.add_argument("--mavedb-c", default=None, help="Optional. Auto-discovered if omitted.")
    parser.add_argument("--output", default=None,
                         help="Optional. Defaults to variant_layer_features_v3.csv "
                              "written next to the discovered v2 file.")
    parser.add_argument("--ncbi-api-key", default=None)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()

    # Fill in anything not explicitly passed via auto-discovery.
    if args.v2_path is None:
        args.v2_path = find_file(REQUIRED_FILENAMES["v2_path"], SEARCH_ROOT)
    if args.mavedb_a is None:
        args.mavedb_a = find_file(REQUIRED_FILENAMES["mavedb_a"], SEARCH_ROOT)
    if args.mavedb_b is None:
        args.mavedb_b = find_file(REQUIRED_FILENAMES["mavedb_b"], SEARCH_ROOT)
    if args.mavedb_c is None:
        args.mavedb_c = find_file(REQUIRED_FILENAMES["mavedb_c"], SEARCH_ROOT)
    if args.output is None:
        args.output = str(Path(args.v2_path).parent / "variant_layer_features_v3.csv")
        log.info(f"No --output given, defaulting to {args.output}")

    if Path(args.output).resolve() == Path(args.v2_path).resolve():
        sys.exit("FATAL: --output must not equal --v2-path.")

    run_self_test()
    if args.self_test_only:
        log.info("Self-test-only mode: exiting before network calls.")
        return

    v2, vus = load_v2_and_extract_vus(args.v2_path)
    clinvar_hgvsp = fetch_clinvar_vus_hgvsp(vus["vcv_bare"].tolist(), args.ncbi_api_key)
    mavedb = load_mavedb_local([args.mavedb_a, args.mavedb_b, args.mavedb_c])
    v3 = build_v3(v2, vus, clinvar_hgvsp, mavedb)

    v3.to_csv(args.output, index=False)
    log.info(f"WROTE {args.output}: {len(v3)} rows, {len(v3.columns)} columns")

    n_total_pv = v3["protein_variant"].notna().sum()
    log.info(f"Total protein_variant coverage: {n_total_pv}/{len(v3)} "
             f"({n_total_pv/len(v3)*100:.1f}%)")

    vus_final = v3[v3["source_file"] == "clinvar_tp53_vus_raw"]
    vus_coverage = vus_final["protein_variant"].notna().sum()
    log.info(f"VUS-specific protein_variant coverage: {vus_coverage}/601 "
             f"({vus_coverage/601*100:.1f}%)")


if __name__ == "__main__":
    main()