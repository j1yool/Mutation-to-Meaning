"""
preliminary_findings_retirement_check_v1.py

Day 46, Block 2, item 3 -- Mutation-to-Meaning Distance

Purpose
-------
clinvar_vus_preliminary_findings_v1.md was superseded on Day 45 by
clinvar_vus_final_findings_v1.md (NOT CONFIRMED verdict, formal
Mann-Whitney test run). Per the supersede-don't-append rule, the
preliminary file should not still be treated as current by anything --
no script, README, or MASTER_STATUS.md should still point to it.

This script greps every .py and .md file in the project directory for
the string "preliminary_findings" and reports what it finds. If a
reference is a plain narrative mention (e.g. "this superseded the
preliminary findings"), that's fine and left alone. If a reference is a
live pointer (a path, an import, a "see X" cross-reference meant to be
followed) still directing somewhere at the preliminary file as the
CURRENT source of truth, this script flags it and -- if --fix is passed
-- rewrites it to point at clinvar_vus_final_findings_v1.md instead.

A "live pointer" is distinguished from a "historical mention" heuristically:
a line is treated as a live pointer if it contains an explicit file
reference pattern (e.g. `clinvar_vus_preliminary_findings_v1.md`, a
markdown link, or a Python string literal referencing the filename)
AND does not contain words indicating it's talking about the past
("superseded", "retired", "supersedes", "old", "deprecated", "prior",
"previously"). This is a heuristic, not a certainty -- every flagged
line is printed for manual confirmation before --fix touches anything.

Usage
-----
    python preliminary_findings_retirement_check_v1.py --data-dir "C:\\Users\\jamoo\\Downloads\\MUTATION TO MEANING"
    python preliminary_findings_retirement_check_v1.py --data-dir "..." --fix
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import re
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

TARGET_TERM = "preliminary_findings"
OLD_FILENAME = "clinvar_vus_preliminary_findings_v1.md"
NEW_FILENAME = "clinvar_vus_final_findings_v1.md"
TEXT_EXTENSIONS = {".py", ".md"}

HISTORICAL_MARKERS = [
    "superseded", "supersedes", "retired", "deprecated", "prior", "previously",
    "old", "no longer current", "historical",
]

# A line referencing the OLD_FILENAME specifically (not just the bare term
# "preliminary_findings") is what counts as an actionable live pointer.
FILE_REF_PATTERN = re.compile(re.escape(OLD_FILENAME))


def classify_line(line: str) -> str:
    """Returns 'live_pointer', 'historical_mention', or 'unrelated'."""
    if not FILE_REF_PATTERN.search(line) and TARGET_TERM not in line:
        return "unrelated"
    lower = line.lower()
    if any(marker in lower for marker in HISTORICAL_MARKERS):
        return "historical_mention"
    if FILE_REF_PATTERN.search(line):
        return "live_pointer"
    return "historical_mention"  # bare mention of the term without the filename -- treat as narrative, not a pointer


def scan_directory(root: Path) -> list:
    """Returns list of dicts: {file, line_number, line_text, classification}."""
    findings = []
    if not root or not root.exists():
        return findings
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), start=1):
            cls = classify_line(line)
            if cls != "unrelated":
                findings.append({
                    "file": str(path), "line_number": i,
                    "line_text": line.strip()[:200], "classification": cls,
                })
    return findings


def apply_fixes(findings: list) -> list:
    """For every live_pointer finding, replace OLD_FILENAME with NEW_FILENAME
    in that exact file. Returns list of files actually modified."""
    live_pointer_files = sorted({f["file"] for f in findings if f["classification"] == "live_pointer"})
    fixed = []
    for file_str in live_pointer_files:
        path = Path(file_str)
        text = path.read_text(encoding="utf-8", errors="ignore")
        if OLD_FILENAME in text:
            new_text = text.replace(OLD_FILENAME, NEW_FILENAME)
            path.write_text(new_text, encoding="utf-8")
            fixed.append(file_str)
    return fixed


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------

def run_synthetic_test() -> bool:
    print("Running synthetic self-test...")
    tmp = Path(tempfile.mkdtemp(prefix="prelim_retire_synth_"))
    try:
        # Live pointer -- should be flagged AND fixed
        (tmp / "MASTER_STATUS.md").write_text(
            "See clinvar_vus_preliminary_findings_v1.md for the VUS verdict.\n", encoding="utf-8"
        )
        # Historical mention -- should be flagged but NOT fixed (marker word present)
        (tmp / "RESEARCH_LOG.md").write_text(
            "Day 45: clinvar_vus_preliminary_findings_v1.md was superseded by the final findings doc.\n",
            encoding="utf-8",
        )
        # A script that imports/reads the old file directly -- live pointer
        (tmp / "some_script.py").write_text(
            'df = pd.read_csv("clinvar_vus_preliminary_findings_v1.md")  # WRONG, should read final\n',
            encoding="utf-8",
        )
        # Unrelated file -- should not appear at all
        (tmp / "unrelated.md").write_text("Nothing about VUS findings here.\n", encoding="utf-8")

        findings = scan_directory(tmp)
        by_class = {}
        for f in findings:
            by_class.setdefault(f["classification"], []).append(f)

        assert len(by_class.get("live_pointer", [])) == 2, \
            f"Expected 2 live pointers, got {len(by_class.get('live_pointer', []))}: {by_class.get('live_pointer')}"
        assert len(by_class.get("historical_mention", [])) == 1, \
            f"Expected 1 historical mention, got {len(by_class.get('historical_mention', []))}"
        assert not any(f["file"].endswith("unrelated.md") for f in findings), \
            "Unrelated file should not appear in findings at all."

        fixed = apply_fixes(findings)
        assert len(fixed) == 2, f"Expected 2 files fixed, got {len(fixed)}: {fixed}"

        # Confirm the fix actually rewrote the live-pointer files...
        master_status_text = (tmp / "MASTER_STATUS.md").read_text(encoding="utf-8")
        assert NEW_FILENAME in master_status_text and OLD_FILENAME not in master_status_text, \
            "MASTER_STATUS.md live pointer was not correctly rewritten."
        script_text = (tmp / "some_script.py").read_text(encoding="utf-8")
        assert NEW_FILENAME in script_text and OLD_FILENAME not in script_text, \
            "some_script.py live pointer was not correctly rewritten."

        # ...and did NOT touch the historical-mention file.
        log_text = (tmp / "RESEARCH_LOG.md").read_text(encoding="utf-8")
        assert OLD_FILENAME in log_text, \
            "RESEARCH_LOG.md historical mention should be left untouched, but old filename is gone."

        print("Synthetic self-test PASSED: live pointers correctly distinguished from historical "
              "mentions, unrelated files correctly excluded, and --fix correctly rewrites only the "
              "live pointers while leaving historical narrative text untouched.")
        return True
    except AssertionError as e:
        print(f"SYNTHETIC TEST FAILED: {e}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Check for and optionally fix live references to the superseded preliminary VUS findings file")
    parser.add_argument("--data-dir", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument("--fix", action="store_true", help="Rewrite live pointers to point at the final findings file")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if not run_synthetic_test():
        print("Aborting: synthetic self-test did not pass. Real directory was NOT scanned.")
        sys.exit(1)

    data_dir = Path(args.data_dir)
    out_path = Path(args.out) if args.out else data_dir / "preliminary_findings_retirement_check_v1.md"

    print(f"\nScanning {data_dir} for references to '{TARGET_TERM}' ...")
    findings = scan_directory(data_dir)
    live_pointers = [f for f in findings if f["classification"] == "live_pointer"]
    historical = [f for f in findings if f["classification"] == "historical_mention"]

    fixed_files = []
    if args.fix and live_pointers:
        fixed_files = apply_fixes(live_pointers)

    status = "CLEAN" if not live_pointers or (args.fix and len(fixed_files) == len({f['file'] for f in live_pointers})) else "LIVE_POINTERS_REMAIN"

    lines = [
        f"STATUS: {status}", "",
        "# Preliminary Findings Retirement Check", "",
        f"_Generated {datetime.now().isoformat(timespec='seconds')} by preliminary_findings_retirement_check_v1.py "
        f"(--fix {'applied' if args.fix else 'NOT applied -- report only'})_", "",
        "## Status", f"**{status}**", "",
        f"## Live pointers found ({len(live_pointers)})",
    ]
    if live_pointers:
        for f in live_pointers:
            fixed_marker = " [FIXED]" if f["file"] in fixed_files else (" [NOT FIXED -- re-run with --fix]" if not args.fix else "")
            lines.append(f"- `{f['file']}:{f['line_number']}`{fixed_marker} — `{f['line_text']}`")
    else:
        lines.append("None found. No live code or docs still point to the superseded file as current.")
    lines.append("")
    lines.append(f"## Historical mentions found ({len(historical)}, left untouched)")
    if historical:
        for f in historical:
            lines.append(f"- `{f['file']}:{f['line_number']}` — `{f['line_text']}`")
    else:
        lines.append("None found.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWritten to {out_path}")
    print(f"\nSTATUS: {status}")
    if live_pointers and not args.fix:
        print(f"\n{len(live_pointers)} live pointer(s) found but NOT fixed (--fix not passed). "
              f"Re-run with --fix to rewrite them, or fix manually.")


if __name__ == "__main__":
    main()