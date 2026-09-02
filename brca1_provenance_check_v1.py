"""
brca1_provenance_check_v1.py

Day 46, Block 1 — Mutation-to-Meaning Distance

Purpose
-------
variant_distance_scores_v1.csv contains 3,893 fully-scored BRCA1 rows with no
recollection of having run them. Per standing rule, no BRCA1 analysis proceeds
on top of this data until its provenance is named: LEGITIMATE_PRIOR_GROUNDWORK,
ORPHANED_RUN, or INDETERMINATE.

This script runs a synthetic self-test FIRST (an orphan signature is planted
and must be caught) before touching real data. Only if the synthetic test
passes does it run the five real checks and write a verdict.

Usage
-----
    python brca1_provenance_check_v1.py
    python brca1_provenance_check_v1.py --data-dir "C:\\Users\\jamoo\\Downloads\\MUTATION TO MEANING"
    python brca1_provenance_check_v1.py --repo-dir "C:\\Users\\jamoo\\Downloads\\MUTATION TO MEANING" --skip-git

Notes
-----
- Checks 1 (file mtime) and 2 (git log) and 5 (RESEARCH_LOG grep) require this
  script to be run from within Edward's real environment against the real repo
  and RESEARCH_LOG.md. They degrade gracefully (report UNAVAILABLE, not a
  crash) if git or the log file isn't found — an unavailable check is not
  silently treated as a pass; it's logged as such and weighted accordingly in
  the verdict.
- Checks 3 and 4 (schema + policy compliance) run fully offline against the
  two CSVs and are the load-bearing checks in this run.
"""

import os
# Windows threading fix — must precede any numeric imports.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
DISTANCE_SCORES_FILE = "variant_distance_scores_v1.csv"
LAYER_FEATURES_FILE = "variant_layer_features_v1.csv"

CONFIRMED_LAYER_SCHEMA = [
    "variant_id", "gene", "condition", "is_canonical_source", "source_file",
    "consequence", "position", "raw_score", "q_1", "q_2", "q_3", "q_4",
    "function_class", "n_missing_transitions",
]

REWEIGHTING_PROTOCOL_RULE = {
    # n_missing_transitions -> expected policy_action, per reweighting_protocol_v1.md
    # 0 missing -> complete; exactly 1 -> renormalize; 2+ -> flag_undefined; zero-fill never valid.
    "complete_max_missing": 0,
    "renormalize_exact_missing": 1,
    "flag_undefined_min_missing": 2,
}


# ---------------------------------------------------------------------------
# Core checkable logic, factored out so the synthetic test exercises the
# exact same code path as the real run.
# ---------------------------------------------------------------------------

def check_schema(layer_features_path: Path) -> dict:
    df = pd.read_csv(layer_features_path, nrows=5)
    actual_cols = list(df.columns)
    missing = [c for c in CONFIRMED_LAYER_SCHEMA if c not in actual_cols]
    extra = [c for c in actual_cols if c not in CONFIRMED_LAYER_SCHEMA]
    return {
        "check": "schema_match",
        "pass": len(missing) == 0,
        "missing_columns": missing,
        "extra_columns": extra,
        "actual_columns": actual_cols,
    }


def check_source_provenance(layer_features_path: Path, gene: str, expected_source_substring: str) -> dict:
    df = pd.read_csv(layer_features_path)
    sub = df[df["gene"] == gene]
    if len(sub) == 0:
        return {
            "check": "source_provenance",
            "pass": False,
            "reason": f"No rows found for gene={gene} in layer_features file.",
            "n_rows": 0,
        }
    source_files = sub["source_file"].dropna().unique().tolist()
    conditions = sub["condition"].dropna().unique().tolist()
    canonical_vals = sub["is_canonical_source"].unique().tolist()
    source_ok = all(expected_source_substring in str(s) for s in source_files) if source_files else False
    canonical_ok = (canonical_vals == [True]) or (set(canonical_vals) == {True})
    return {
        "check": "source_provenance",
        "pass": bool(source_ok and canonical_ok and len(source_files) > 0),
        "n_rows": int(len(sub)),
        "source_file_values": source_files,
        "condition_values": conditions,
        "is_canonical_source_values": [bool(v) for v in canonical_vals],
    }


def check_policy_compliance(distance_scores_path: Path, gene: str) -> dict:
    df = pd.read_csv(distance_scores_path)
    sub = df[df["gene"] == gene].copy()
    if len(sub) == 0:
        return {"check": "policy_compliance", "pass": False, "reason": f"No rows for gene={gene}.", "n_rows": 0}

    violations = []

    # Rule: n_missing_transitions == 0  -> policy_action must be 'complete'
    zero_missing = sub[sub["n_missing_transitions"] == 0]
    bad_zero = zero_missing[zero_missing["policy_action"] != "complete"]
    if len(bad_zero) > 0:
        violations.append(f"{len(bad_zero)} rows with 0 missing transitions but policy_action != 'complete'")

    # Rule: n_missing_transitions == 1 -> should be 'renormalize' (protocol allows this class to exist)
    exactly_one = sub[sub["n_missing_transitions"] == 1]
    bad_one = exactly_one[exactly_one["policy_action"] != "renormalize"]
    if len(bad_one) > 0:
        violations.append(f"{len(bad_one)} rows with exactly 1 missing transition but policy_action != 'renormalize'")

    # Rule: n_missing_transitions >= 2 -> must be 'flag_undefined'
    two_plus = sub[sub["n_missing_transitions"] >= 2]
    bad_two_plus = two_plus[two_plus["policy_action"] != "flag_undefined"]
    if len(bad_two_plus) > 0:
        violations.append(f"{len(bad_two_plus)} rows with >=2 missing transitions but policy_action != 'flag_undefined'")

    # Rule: 'complete' rows must have a non-null distance_score; flag_undefined rows must NOT.
    complete = sub[sub["policy_action"] == "complete"]
    complete_missing_score = complete["distance_score"].isna().sum()
    if complete_missing_score > 0:
        violations.append(f"{complete_missing_score} 'complete' rows have null distance_score")

    flagged = sub[sub["policy_action"] == "flag_undefined"]
    flagged_has_score = flagged["distance_score"].notna().sum()
    if flagged_has_score > 0:
        violations.append(f"{flagged_has_score} 'flag_undefined' rows unexpectedly carry a distance_score (possible zero-fill leakage, which the protocol explicitly rejects)")

    # No zero-fill evidence check: distance_score of exactly 0.0 among complete rows is suspicious
    # (not proof, but worth flagging) if it appears far more often than a continuous score would predict.
    zero_score_count = int((complete["distance_score"] == 0.0).sum())

    return {
        "check": "policy_compliance",
        "pass": len(violations) == 0,
        "n_rows": int(len(sub)),
        "violations": violations,
        "policy_action_counts": sub["policy_action"].value_counts().to_dict(),
        "function_class_counts_complete": complete["function_class"].value_counts().to_dict(),
        "suspicious_zero_scores_in_complete": zero_score_count,
    }


def check_git_log(repo_dir: Path, filename_patterns: list, keywords: list) -> dict:
    if repo_dir is None or not repo_dir.exists():
        return {"check": "git_log", "pass": None, "status": "UNAVAILABLE", "reason": "repo_dir not provided or does not exist"}
    if shutil.which("git") is None:
        return {"check": "git_log", "pass": None, "status": "UNAVAILABLE", "reason": "git not found on PATH"}
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), "log", "--all", "--oneline", "-i",
             "--grep=" + "|".join(keywords), "-E"],
            capture_output=True, text=True, timeout=30,
        )
        hits = [line for line in result.stdout.splitlines() if line.strip()]
        return {
            "check": "git_log",
            "pass": len(hits) > 0,
            "status": "RAN",
            "matching_commits": hits,
        }
    except Exception as e:
        return {"check": "git_log", "pass": None, "status": "ERROR", "reason": str(e)}


def check_research_log_grep(research_log_path: Path, keywords: list) -> dict:
    if research_log_path is None or not research_log_path.exists():
        return {"check": "research_log_grep", "pass": None, "status": "UNAVAILABLE", "reason": "RESEARCH_LOG.md not found"}
    text = research_log_path.read_text(encoding="utf-8", errors="ignore").lower()
    hits = [kw for kw in keywords if kw.lower() in text]
    return {
        "check": "research_log_grep",
        "pass": len(hits) > 0,
        "status": "RAN",
        "keywords_found": hits,
    }


def check_file_mtimes(distance_scores_path: Path, layer_features_path: Path, reference_date: str = "2026-XX-XX (Day 44 TP53 VUS merge)") -> dict:
    try:
        ds_mtime = datetime.fromtimestamp(distance_scores_path.stat().st_mtime)
        lf_mtime = datetime.fromtimestamp(layer_features_path.stat().st_mtime)
        return {
            "check": "file_mtimes",
            "pass": None,  # informational, not pass/fail on its own
            "status": "RAN",
            "distance_scores_mtime": ds_mtime.isoformat(),
            "layer_features_mtime": lf_mtime.isoformat(),
            "note": f"Compare by hand against {reference_date} — this check is informational only in a sandboxed run; timestamps here reflect upload/copy time, not original creation time, unless run directly against the untouched Downloads folder.",
        }
    except Exception as e:
        return {"check": "file_mtimes", "pass": None, "status": "ERROR", "reason": str(e)}


def run_all_checks(data_dir: Path, repo_dir: Path, research_log_path: Path,
                    gene: str, expected_source_substring: str,
                    skip_git: bool = False) -> dict:
    distance_scores_path = data_dir / DISTANCE_SCORES_FILE
    layer_features_path = data_dir / LAYER_FEATURES_FILE

    results = {}
    results["1_file_mtimes"] = check_file_mtimes(distance_scores_path, layer_features_path)
    results["2_git_log"] = (
        {"check": "git_log", "pass": None, "status": "SKIPPED"} if skip_git
        else check_git_log(repo_dir, [DISTANCE_SCORES_FILE], [gene, "Findlay", "97-0-2", "00000097"])
    )
    results["3_schema"] = check_schema(layer_features_path)
    results["4_policy_compliance"] = check_policy_compliance(distance_scores_path, gene)
    results["4b_source_provenance"] = check_source_provenance(layer_features_path, gene, expected_source_substring)
    results["5_research_log_grep"] = check_research_log_grep(research_log_path, [gene, "Findlay", "97-0-2", "00000097"])
    return results


def determine_verdict(results: dict) -> tuple:
    """
    Returns (verdict, reasoning_lines).
    Verdict in {'LEGITIMATE_PRIOR_GROUNDWORK', 'ORPHANED_RUN', 'INDETERMINATE'}.
    """
    reasoning = []

    schema_ok = results["3_schema"]["pass"]
    policy_ok = results["4_policy_compliance"]["pass"]
    source_ok = results["4b_source_provenance"]["pass"]

    reasoning.append(f"Schema match: {'PASS' if schema_ok else 'FAIL'} — "
                      f"missing={results['3_schema']['missing_columns']}, extra={results['3_schema']['extra_columns']}")
    reasoning.append(f"Policy compliance (reweighting_protocol_v1.md rules): "
                      f"{'PASS' if policy_ok else 'FAIL'} — violations={results['4_policy_compliance'].get('violations')}")
    reasoning.append(f"Source provenance (source_file/is_canonical_source/condition): "
                      f"{'PASS' if source_ok else 'FAIL'} — "
                      f"source_file_values={results['4b_source_provenance'].get('source_file_values')}, "
                      f"condition_values={results['4b_source_provenance'].get('condition_values')}")

    git_status = results["2_git_log"]["status"]
    git_pass = results["2_git_log"].get("pass")
    reasoning.append(f"Git log check: status={git_status}, pass={git_pass}")

    log_status = results["5_research_log_grep"]["status"]
    log_pass = results["5_research_log_grep"].get("pass")
    reasoning.append(f"RESEARCH_LOG.md grep: status={log_status}, pass={log_pass}")

    offline_checks_pass = schema_ok and policy_ok and source_ok
    external_checks_available = (git_status == "RAN") or (log_status == "RAN")
    external_checks_pass = (git_pass is True) or (log_pass is True)
    external_checks_fail = (git_status == "RAN" and git_pass is False) and (log_status == "RAN" and log_pass is False)

    if offline_checks_pass and external_checks_pass:
        verdict = "LEGITIMATE_PRIOR_GROUNDWORK"
        reasoning.append("VERDICT BASIS: offline structural checks pass AND at least one external "
                          "corroboration (git history or RESEARCH_LOG) confirms deliberate prior work.")
    elif not offline_checks_pass:
        verdict = "ORPHANED_RUN"
        reasoning.append("VERDICT BASIS: offline structural checks failed — schema, policy compliance, "
                          "or source provenance broke, which is inconsistent with a clean deliberate run.")
    elif offline_checks_pass and external_checks_available and external_checks_fail:
        verdict = "INDETERMINATE"
        reasoning.append("VERDICT BASIS: data is internally consistent (schema/policy/provenance all pass) "
                          "but no external record (git or log) corroborates the run — could be legitimate "
                          "work done outside the logged flow, or a very clean orphaned run from a script "
                          "that correctly implemented the protocol before being abandoned.")
    else:
        verdict = "INDETERMINATE"
        reasoning.append("VERDICT BASIS: offline checks pass, but external checks (git/log) were UNAVAILABLE "
                          "in this run environment. Re-run this script with --repo-dir and --research-log "
                          "pointed at the real Downloads paths on the actual machine to resolve fully.")

    return verdict, reasoning


# ---------------------------------------------------------------------------
# Synthetic self-test — must pass before real data is touched.
# ---------------------------------------------------------------------------

def run_synthetic_test() -> bool:
    print("Running synthetic self-test...")
    tmp = Path(tempfile.mkdtemp(prefix="brca1_prov_synth_"))
    try:
        # Clean, well-formed synthetic dataset (should read LEGITIMATE-leaning on offline checks)
        n = 20
        layer_rows = []
        dist_rows = []
        for i in range(n):
            missing = 0 if i < 14 else (1 if i < 16 else 2)
            layer_rows.append({
                "variant_id": f"urn:mavedb:SYNTH-1#{i}", "gene": "SYNTHGENE", "condition": "synthetic_condition",
                "is_canonical_source": True, "source_file": "SYNTHGENE_00",
                "consequence": "missense", "position": 100 + i, "raw_score": 0.1 * i,
                "q_1": 0.05, "q_2": 0.02, "q_3": 0.5, "q_4": 0.5,
                "function_class": "benign", "n_missing_transitions": missing,
            })
            policy = "complete" if missing == 0 else ("renormalize" if missing == 1 else "flag_undefined")
            dist_rows.append({
                "variant_id": f"urn:mavedb:SYNTH-1#{i}", "gene": "SYNTHGENE",
                "distance_score": (5.0 + 0.1 * i) if policy == "complete" or policy == "renormalize" else np.nan,
                "n_missing_transitions": missing, "policy_action": policy,
                "function_class": "benign" if policy != "flag_undefined" else np.nan,
            })

        # PLANT AN ORPHAN SIGNATURE: an extra gene block with populated distance
        # scores, a source_file that doesn't correspond to any real assay
        # naming convention (no numeric MaveDB-style suffix, no evidence trail),
        # and a policy violation (flag_undefined row carrying a distance_score
        # — exactly the kind of thing a stale/incomplete run leaves behind).
        for i in range(5):
            layer_rows.append({
                "variant_id": f"orphan#{i}", "gene": "ORPHANGENE", "condition": "unknown",
                "is_canonical_source": True, "source_file": "UNRESOLVED_STALE_PATH",
                "consequence": "missense", "position": 1, "raw_score": 0.0,
                "q_1": 0.05, "q_2": 0.02, "q_3": 0.5, "q_4": 0.5,
                "function_class": "benign", "n_missing_transitions": 2,
            })
            dist_rows.append({
                "variant_id": f"orphan#{i}", "gene": "ORPHANGENE",
                "distance_score": 5.0,  # populated despite 2 missing transitions -> policy violation
                "n_missing_transitions": 2, "policy_action": "flag_undefined",
                "function_class": "benign",
            })

        lf_df = pd.DataFrame(layer_rows)
        ds_df = pd.DataFrame(dist_rows)
        lf_path = tmp / LAYER_FEATURES_FILE
        ds_path = tmp / DISTANCE_SCORES_FILE
        lf_df.to_csv(lf_path, index=False)
        ds_df.to_csv(ds_path, index=False)

        # Check the clean gene: should pass policy compliance and source provenance
        clean_policy = check_policy_compliance(ds_path, "SYNTHGENE")
        clean_source = check_source_provenance(lf_path, "SYNTHGENE", "SYNTHGENE")
        assert clean_policy["pass"] is True, f"Synthetic clean-gene policy check should PASS, got: {clean_policy}"
        assert clean_source["pass"] is True, f"Synthetic clean-gene source check should PASS, got: {clean_source}"

        # Check the planted orphan gene: MUST be caught as a violation
        orphan_policy = check_policy_compliance(ds_path, "ORPHANGENE")
        orphan_source = check_source_provenance(lf_path, "ORPHANGENE", "GENUINE_ASSAY_PREFIX")
        assert orphan_policy["pass"] is False, "Synthetic test FAILED: planted policy violation was not caught."
        assert len(orphan_policy["violations"]) > 0, "Synthetic test FAILED: violations list is empty for planted orphan."
        assert orphan_source["pass"] is False, "Synthetic test FAILED: planted bad source_file was not flagged."

        # Check the verdict logic end-to-end classifies the orphan gene as ORPHANED_RUN
        # when wired through the same aggregate path (schema will pass since columns match).
        schema_result = check_schema(lf_path)
        assert schema_result["pass"] is True, "Synthetic schema check should pass (columns match confirmed schema)."

        fake_results = {
            "1_file_mtimes": {"pass": None, "status": "RAN"},
            "2_git_log": {"pass": False, "status": "RAN", "matching_commits": []},
            "3_schema": schema_result,
            "4_policy_compliance": orphan_policy,
            "4b_source_provenance": orphan_source,
            "5_research_log_grep": {"pass": False, "status": "RAN", "keywords_found": []},
        }
        verdict, _ = determine_verdict(fake_results)
        assert verdict == "ORPHANED_RUN", f"Synthetic test FAILED: expected ORPHANED_RUN, got {verdict}"

        print("Synthetic self-test PASSED: clean data verified clean, planted orphan signature correctly caught, "
              "verdict logic correctly classifies it as ORPHANED_RUN.")
        return True
    except AssertionError as e:
        print(f"SYNTHETIC TEST FAILED: {e}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="BRCA1 data provenance checker (Day 46, Block 1)")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR),
                         help="Directory containing variant_distance_scores_v1.csv and variant_layer_features_v1.csv")
    parser.add_argument("--repo-dir", type=str, default=None,
                         help="Path to the mutation-to-meaning-distance git repo (for git log check)")
    parser.add_argument("--research-log", type=str, default=None,
                         help="Path to RESEARCH_LOG.md (for keyword grep check)")
    parser.add_argument("--gene", type=str, default="BRCA1")
    parser.add_argument("--expected-source-substring", type=str, default="BRCA1_97",
                         help="Substring expected in source_file for a legitimate Findlay-derived BRCA1 run")
    parser.add_argument("--skip-git", action="store_true", help="Skip the git log check")
    parser.add_argument("--out", type=str, default=None, help="Output markdown path")
    args = parser.parse_args()

    # ---- Synthetic test gate ----
    if not run_synthetic_test():
        print("Aborting: synthetic self-test did not pass. Real data was NOT touched.")
        sys.exit(1)

    # ---- Real run ----
    data_dir = Path(args.data_dir)
    repo_dir = Path(args.repo_dir) if args.repo_dir else None
    research_log_path = Path(args.research_log) if args.research_log else None
    out_path = Path(args.out) if args.out else data_dir / "brca1_provenance_findings_v1.md"

    distance_scores_path = data_dir / DISTANCE_SCORES_FILE
    layer_features_path = data_dir / LAYER_FEATURES_FILE
    if not distance_scores_path.exists() or not layer_features_path.exists():
        print(f"ERROR: expected files not found in {data_dir}")
        sys.exit(1)

    print(f"Running real-data provenance checks against {data_dir} ...")
    results = run_all_checks(
        data_dir=data_dir, repo_dir=repo_dir, research_log_path=research_log_path,
        gene=args.gene, expected_source_substring=args.expected_source_substring,
        skip_git=args.skip_git,
    )
    verdict, reasoning = determine_verdict(results)

    # ---- Write findings doc ----
    lines = []
    lines.append(f"VERDICT: {verdict}")
    lines.append("")
    lines.append("# BRCA1 Data Provenance Findings — Day 46, Block 1")
    lines.append("")
    lines.append(f"_Generated {datetime.now().isoformat(timespec='seconds')} by brca1_provenance_check_v1.py_")
    lines.append("")
    lines.append("## Verdict")
    lines.append(f"**{verdict}**")
    lines.append("")
    lines.append("## Reasoning (in order of the five checks)")
    for r in reasoning:
        lines.append(f"- {r}")
    lines.append("")
    lines.append("## Raw check results")
    lines.append("")
    lines.append("### 1. File mtimes (informational)")
    lines.append(f"```\n{results['1_file_mtimes']}\n```")
    lines.append("")
    lines.append("### 2. Git log")
    lines.append(f"```\n{results['2_git_log']}\n```")
    lines.append("")
    lines.append("### 3. Schema match")
    lines.append(f"```\n{results['3_schema']}\n```")
    lines.append("")
    lines.append("### 4. Policy compliance (reweighting_protocol_v1.md)")
    lines.append(f"```\n{results['4_policy_compliance']}\n```")
    lines.append("")
    lines.append("### 4b. Source provenance")
    lines.append(f"```\n{results['4b_source_provenance']}\n```")
    lines.append("")
    lines.append("### 5. RESEARCH_LOG.md grep")
    lines.append(f"```\n{results['5_research_log_grep']}\n```")
    lines.append("")
    lines.append("## What would resolve this further, if INDETERMINATE")
    lines.append("- Re-run with `--repo-dir` pointed at the real `mutation-to-meaning-distance` "
                  "checkout and `--research-log` pointed at the real `RESEARCH_LOG.md` if either "
                  "was unavailable in this run.")
    lines.append("- If git history and the log are both genuinely silent, check for a dated "
                  "output-directory naming convention or a shell history file that might show "
                  "when `run_pipeline.py` was last invoked with BRCA1 inputs.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Findings written to {out_path}")
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()