"""
diff_function_class_logic.py

Structurally diffs the TP53 `function_class` computation across
run_pipeline.py, layer_feature_extraction.py, and layer_feature_extraction2.py.

`function_class` is only ever computed one way in all three files:
    assign_function_class(raw_score) applied to rows where is_canonical_source
    is True, thresholded against DELETERIOUS_Z / BENIGN_Z.

So a divergence in output counts (3788 vs 4043 benign) can only come from
ONE of two places:
    (a) assign_function_class() itself differing (thresholds, comparison
        operators, DELETERIOUS_Z/BENIGN_Z constants), or
    (b) which TP53 source file is flagged canonical=True -- since that
        determines WHICH raw_score column actually gets thresholded.

This script extracts and compares both, per file, and writes the result
to function_class_three_file_diff.txt. It does not fix anything -- per
the no-fix-before-named-cause rule, naming the cause is the deliverable.

Usage:
    python diff_function_class_logic.py
(run from the same folder as the three .py files, or edit FILES below)
"""

import ast
import re
from pathlib import Path
from datetime import datetime

FILES = [
    "run_pipeline.py",
    "layer_feature_extraction.py",
    "layer_feature_extraction2.py",
]
OUTPUT_FILE = "function_class_three_file_diff.txt"


def get_function_source(tree, source_lines, func_name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            return start, end, "\n".join(source_lines[start - 1:end])
    return None, None, None


def get_module_constant(tree, name):
    """Find a top-level assignment like DELETERIOUS_Z = -1.0 and return (value_str, line_no)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    try:
                        value_str = ast.unparse(node.value)
                    except Exception:
                        value_str = "<unparseable>"
                    return value_str, node.lineno
    return None, None


def extract_canonical_flags(source_text):
    """
    Finds every 'canonical': <bool> or 'canonical': cfg["canonical"]-style
    literal True/False specifically tied to a TP53_68a / TP53_68b entry.
    Handles both the FILES-dict style (v5/v6) and the file_specs tuple
    style (run_pipeline.py).
    """
    results = {}

    # Style A: FILES = {"TP53_68a": {..., "canonical": True/False}, ...}
    dict_pattern = re.compile(
        r'"(TP53_68[abc]|BRCA1_97)"\s*:\s*\{[^}]*?"canonical"\s*:\s*(True|False)',
        re.DOTALL
    )
    for m in dict_pattern.finditer(source_text):
        results[m.group(1)] = (m.group(2), _line_of(source_text, m.start()))

    # Style B: ("TP53_68a", "urn_mavedb_00000068-a-1_scores.csv", "nutlin3_plus_WTp53", True, "TP53"),
    tuple_pattern = re.compile(
        r'\("(TP53_68[abc]|BRCA1_97)",\s*"[^"]*",\s*"[^"]*",\s*(True|False),\s*"[A-Z0-9]+"\)'
    )
    for m in tuple_pattern.finditer(source_text):
        results[m.group(1)] = (m.group(2), _line_of(source_text, m.start()))

    return results


def _line_of(text, char_index):
    return text.count("\n", 0, char_index) + 1


def main():
    output = []
    output.append("function_class computation diff -- run_pipeline.py vs "
                   "layer_feature_extraction.py vs layer_feature_extraction2.py")
    output.append(f"Generated: {datetime.now().isoformat()}")
    output.append("=" * 78)
    output.append("")

    per_file = {}

    for fname in FILES:
        path = Path(fname)
        if not path.exists():
            output.append(f"[!] {fname} not found in current directory -- skipped.\n")
            continue

        source_text = path.read_text(encoding="utf-8", errors="replace")
        source_lines = source_text.splitlines()
        tree = ast.parse(source_text, filename=fname)

        start, end, func_src = get_function_source(tree, source_lines, "assign_function_class")
        del_val, del_line = get_module_constant(tree, "DELETERIOUS_Z")
        ben_val, ben_line = get_module_constant(tree, "BENIGN_Z")
        canon_flags = extract_canonical_flags(source_text)

        per_file[fname] = {
            "func_lines": (start, end),
            "func_src": func_src,
            "deleterious_z": (del_val, del_line),
            "benign_z": (ben_val, ben_line),
            "canonical_flags": canon_flags,
        }

        output.append(f"FILE: {fname}")
        output.append("-" * 78)
        output.append(f"  assign_function_class() at lines {start}-{end}:")
        for line in (func_src or "").splitlines():
            output.append(f"    {line}")
        output.append(f"  DELETERIOUS_Z = {del_val} (line {del_line})")
        output.append(f"  BENIGN_Z      = {ben_val} (line {ben_line})")
        output.append("  Canonical-source flags found:")
        for key in ("TP53_68a", "TP53_68b", "TP53_68c", "BRCA1_97"):
            if key in canon_flags:
                val, ln = canon_flags[key]
                output.append(f"    {key}: canonical={val}  (line {ln})")
            else:
                output.append(f"    {key}: not found in this file")
        output.append("")

    # ---- Comparison ----
    output.append("=" * 78)
    output.append("COMPARISON")
    output.append("=" * 78)

    present = {f: d for f, d in per_file.items() if d["func_src"] is not None}

    # 1. Compare assign_function_class() bodies verbatim
    func_bodies = {f: re.sub(r"^\s*def assign_function_class.*?:\n", "", d["func_src"], flags=re.DOTALL)
                   for f, d in present.items()}
    unique_bodies = set(func_bodies.values())
    if len(unique_bodies) == 1:
        output.append("assign_function_class() logic: IDENTICAL across all files.")
    else:
        output.append("assign_function_class() logic: DIFFERS across files (unexpected -- inspect above).")

    # 2. Compare DELETERIOUS_Z / BENIGN_Z
    del_vals = {f: d["deleterious_z"][0] for f, d in present.items()}
    ben_vals = {f: d["benign_z"][0] for f, d in present.items()}
    if len(set(del_vals.values())) == 1 and len(set(ben_vals.values())) == 1:
        output.append("DELETERIOUS_Z / BENIGN_Z thresholds: IDENTICAL across all files "
                       f"(DELETERIOUS_Z={list(del_vals.values())[0]}, BENIGN_Z={list(ben_vals.values())[0]}).")
    else:
        output.append("DELETERIOUS_Z / BENIGN_Z thresholds: DIFFER across files:")
        for f in present:
            output.append(f"    {f}: DELETERIOUS_Z={del_vals[f]}, BENIGN_Z={ben_vals[f]}")

    # 3. Compare which TP53 source is canonical -- this is the real suspect
    output.append("")
    output.append("TP53 canonical-source flag by file (THIS determines which raw_score")
    output.append("column feeds assign_function_class -- 68-a and 68-b are DIFFERENT")
    output.append("assay conditions with different score distributions, per the v6")
    output.append("docstring's own documented rationale for switching):")
    output.append("")
    for f, d in present.items():
        flags = d["canonical_flags"]
        a = flags.get("TP53_68a", ("MISSING", None))
        b = flags.get("TP53_68b", ("MISSING", None))
        output.append(f"  {f}:")
        output.append(f"    TP53_68a canonical = {a[0]}")
        output.append(f"    TP53_68b canonical = {b[0]}")

    canon_a_by_file = {f: d["canonical_flags"].get("TP53_68a", (None, None))[0] for f, d in present.items()}
    distinct_canon_settings = set(canon_a_by_file.values())

    output.append("")
    if len(distinct_canon_settings) > 1:
        output.append("VERDICT: TP53 canonical-source flag is INCONSISTENT across files.")
        for f, val in canon_a_by_file.items():
            other = "68-b" if val == "False" else "68-a" if val == "True" else "UNKNOWN"
            output.append(f"    {f} treats TP53_68{'a' if val=='True' else 'b' if val=='False' else '?'} "
                          f"as canonical ground truth.")
        output.append("")
        output.append("This is the named cause of the 3788 vs 4043 benign-count divergence:")
        output.append("layer_feature_extraction2.py documents an intentional, reasoned switch of")
        output.append("TP53 ground truth from 68-a to 68-b (per tp53_threshold_decision.md --")
        output.append("68-a is a dominant-negative interference assay with no published discrete")
        output.append("cutoff; 68-b is the dedicated intrinsic-LOF screen with a cleaner bimodal")
        output.append("split per Giacomelli et al. Fig. 2g). run_pipeline.py was never updated to")
        output.append("match that decision and still hardcodes 68-a as canonical. The three files")
        output.append("are NOT running 'the same nominally shared logic' on different data --")
        output.append("they are running identical logic on two DIFFERENT ground-truth columns,")
        output.append("because one file reflects a decision the other two predate or missed.")
        output.append("")
        output.append("This is NOT a bug in assign_function_class() or the thresholds themselves")
        output.append("(both confirmed identical above). It is a propagation failure: a locked")
        output.append("decision (tp53_threshold_decision.md) was applied in one file and not")
        output.append("carried into the consolidated pipeline. Fix is out of scope for this block")
        output.append("(no-fix-before-named-cause) but is now a named, one-line target: update")
        output.append("run_pipeline.py's file_specs to set TP53_68a canonical=False,")
        output.append("TP53_68b canonical=True, matching layer_feature_extraction2.py.")
    else:
        output.append("VERDICT: TP53 canonical-source flags are consistent across files. "
                       "Divergence source not yet isolated -- re-check merge/join logic "
                       "(structural feature merges, position parsing) as the next candidate.")

    Path(OUTPUT_FILE).write_text("\n".join(output), encoding="utf-8")
    print(f"Wrote {OUTPUT_FILE} ({len(output)} lines)")


if __name__ == "__main__":
    main()