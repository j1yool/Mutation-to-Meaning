"""
pooled_class_count_check_v1.py

Day 47, Block 3 — Mutation-to-Meaning.

HONEST LIMITATION, STATED UP FRONT: the exact column names in
variant_layer_features_v1.csv (which transition-score columns exist, how
function_class is spelled, whether a gene/source column exists to split
TP53 vs BRCA1) are not independently confirmed in this session -- only
described in prior summary notes. Per the standing schema rule, this script
does NOT hardcode guessed column names into silent logic. It detects the
real schema at runtime, reports exactly what it finds, and only proceeds
with a computation once a column has been positively identified. If nothing
matching is found, it FATALs with the full column list -- one clear
diagnostic, not a guess that might be wrong.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import sys
from pathlib import Path
import pandas as pd

DATA_FILE = Path("variant_layer_features_v1.csv")
OUT_COUNTS = Path("pooled_class_counts_v1.csv")
OUT_DECISION = Path("reweighting_decision_v1.md")

FLOOR = 30
KNOWN_DEGENERATE_TRANSITION = "T1"  # locked: constant 0.05 stub, excluded from any fit regardless of count


def fatal(msg: str) -> None:
    print("\n" + "=" * 70)
    print("FATAL:", msg)
    print("=" * 70)
    sys.exit(1)


def detect_function_class_column(df: pd.DataFrame) -> str:
    for cand in ("function_class", "functional_class", "class", "label"):
        if cand in df.columns:
            return cand
    fatal(f"No function_class-like column found. Columns present: {list(df.columns)}. "
          f"Cannot determine benign/deleterious/intermediate labels without one -- "
          f"report the actual column name rather than have this guess.")


def detect_gene_column(df: pd.DataFrame) -> str | None:
    for cand in ("gene", "gene_symbol", "source_gene", "variant_gene", "protein"):
        if cand in df.columns:
            return cand
    return None  # not fatal -- pooled count is still computable without a per-gene split


def detect_transition_columns(df: pd.DataFrame) -> dict:
    """
    Look for columns representing q1..q4 (T1..T4 transition scores) under
    several plausible naming schemes. Returns {transition_label: column_name}.
    Does NOT guess a single hardcoded scheme -- checks several patterns and
    reports exactly what matched.
    """
    patterns = [
        (r"^q_([1-4])$", lambda m: f"T{m.group(1)}"),
        (r"^q([1-4])$", lambda m: f"T{m.group(1)}"),
        (r"^q([1-4])_score$", lambda m: f"T{m.group(1)}"),
        (r"^T([1-4])$", lambda m: f"T{m.group(1)}"),
        (r"^T([1-4])_score$", lambda m: f"T{m.group(1)}"),
        (r"^transition_([1-4])$", lambda m: f"T{m.group(1)}"),
        (r"^transition_([1-4])_score$", lambda m: f"T{m.group(1)}"),
    ]
    found = {}
    for col in df.columns:
        for pat, label_fn in patterns:
            m = re.match(pat, col, re.IGNORECASE)
            if m:
                found[label_fn(m)] = col
                break
    return found


def main():
    if not DATA_FILE.exists():
        fatal(f"{DATA_FILE} not found in current directory. Run this from the "
              f"mutation-to-meaning-distance code/ directory, or adjust DATA_FILE path.")

    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {DATA_FILE}: {len(df)} rows, {len(df.columns)} columns.")
    print(f"Columns: {list(df.columns)}")

    if "is_canonical_source" in df.columns:
        n_before = len(df)
        df = df[df["is_canonical_source"]].copy()
        print(f"\nFiltered to is_canonical_source == True: {n_before} -> {len(df)} rows. "
              f"(Locked convention: TP53_68a/68c are non-canonical duplicate conditions "
              f"of the same variants as TP53_68b; pooling without this filter would "
              f"triple-count TP53 variants.)")
    else:
        print("\nNOTE: no is_canonical_source column found -- proceeding without "
              "canonical-source filtering. If this file contains multiple conditions "
              "per variant (e.g. TP53 Giacomelli 68a/68b/68c), counts below may be "
              "inflated by duplicate variants under different conditions.")

    class_col = detect_function_class_column(df)
    print(f"\nUsing '{class_col}' as function_class column.")
    print(f"Value counts:\n{df[class_col].value_counts().to_string()}")

    gene_col = detect_gene_column(df)
    if gene_col:
        print(f"\nUsing '{gene_col}' to split TP53 vs BRCA1. "
              f"Unique values: {df[gene_col].unique().tolist()}")
    else:
        print("\nNo gene/source column found to split TP53 vs BRCA1 individually. "
              "Proceeding with POOLED counts only (this is still sufficient to "
              "answer the Section 8 floor question, which only needs pooled counts).")

    transition_cols = detect_transition_columns(df)
    if not transition_cols:
        fatal(f"No columns matched any expected transition-score naming pattern "
              f"(q1-q4, T1-T4, transition_1-4, with or without _score suffix). "
              f"Columns present: {list(df.columns)}. "
              f"Cannot proceed without knowing which columns hold q_i values -- "
              f"report the actual column list and this will be fixed in one pass.")

    print(f"\nDetected transition columns: {transition_cols}")
    missing_transitions = sorted(set(["T1", "T2", "T3", "T4"]) - set(transition_cols.keys()))
    if missing_transitions:
        print(f"NOTE: transitions {missing_transitions} not found by pattern matching. "
              f"Only {sorted(transition_cols.keys())} will be evaluated.")

    # Per-transition, per-class counts of NON-missing q_i values, pooled.
    # "Missing" = NaN in the transition column for that row (respects locked
    # missing-value policy: flag-undefined rows don't count toward a usable
    # class count; this check operates on already-resolved q_i values, i.e.
    # after any permitted single-missing renormalization has already happened
    # upstream in the pipeline that produced this file).
    rows = []
    for transition_label, col in sorted(transition_cols.items()):
        for cls, group in df.groupby(class_col):
            n_non_missing = group[col].notna().sum()
            if gene_col:
                per_gene = group.groupby(gene_col)[col].apply(lambda s: s.notna().sum())
            rows.append({
                "transition": transition_label,
                "class": cls,
                "pooled_count": n_non_missing,
            })

    counts_df = pd.DataFrame(rows)
    pivot = counts_df.pivot(index="transition", columns="class", values="pooled_count").fillna(0).astype(int)

    print(f"\nPooled non-missing counts per transition x class:\n{pivot.to_string()}")

    verdicts = {}
    for transition_label in sorted(transition_cols.keys()):
        row = pivot.loc[transition_label]
        min_class_count = row.min()
        attemptable = min_class_count >= FLOOR
        if transition_label == KNOWN_DEGENERATE_TRANSITION:
            verdict = "EXCLUDED_DEGENERATE_CONSTANT"
        else:
            verdict = "REWEIGHT_ATTEMPTABLE" if attemptable else "REWEIGHT_BLOCKED"
        verdicts[transition_label] = {
            "min_class_count": int(min_class_count),
            "verdict": verdict,
        }
        print(f"{transition_label}: min class count = {min_class_count}, verdict = {verdict}")

    pivot.to_csv(OUT_COUNTS)
    print(f"\nWrote {OUT_COUNTS}")

    attemptable_transitions = [t for t, v in verdicts.items() if v["verdict"] == "REWEIGHT_ATTEMPTABLE"]

    decision_md = f"""# Reweighting Decision — Day 47, Block 3

## Schema actually found (not assumed)
- function_class column: `{class_col}`
- gene/source split column: `{gene_col if gene_col else "NONE FOUND -- counts are pooled only, not split by gene"}`
- transition columns detected: {transition_cols}
{"- NOTE: transitions " + str(missing_transitions) + " were not found by any expected naming pattern and are excluded from this analysis." if missing_transitions else ""}

## Pooled non-missing counts (TP53 + BRCA1 combined)
{pivot.to_string()}

## Per-transition verdict (floor = {FLOOR} per class, T1 excluded regardless per locked degenerate-constant finding)
{chr(10).join(f"- {t}: min class count = {v['min_class_count']} -> **{v['verdict']}**" for t, v in sorted(verdicts.items()))}

## Overall decision
{"Transition(s) " + ", ".join(attemptable_transitions) + " clear the floor and are attemptable for logistic-regression reweighting -> proceed to Block 4 Branch A." if attemptable_transitions else "No transition (excluding T1) clears the floor -> proceed to Block 4 Branch B (structural coverage impact analysis)."}

## Caveat
This script auto-detected column names rather than assuming them, per the
schema-from-actual-files rule. If the detected columns above don't match
what you expect from the real pipeline, stop and correct the schema
assumptions before trusting this verdict -- do not silently proceed.
"""
    OUT_DECISION.write_text(decision_md)
    print(f"Wrote {OUT_DECISION}")

    print(f"\n{'='*70}")
    print(f"BRANCH DECISION: {'A (reweighting)' if attemptable_transitions else 'B (structural coverage impact)'}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()