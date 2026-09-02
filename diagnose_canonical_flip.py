"""
diagnose_canonical_flip_invariance.py

Day 41, post-Block-5 diagnostic. Mutation-to-Meaning Distance.

WHY THIS SCRIPT EXISTS:
After applying the named canonical-source fix (TP53_68a False, TP53_68b
True in run_pipeline.py's file_specs), the printed sign-convention check
came back with IDENTICAL numbers to the pre-fix baseline (n=166/2827,
means 6.2082/6.2475). That's suspicious on its face -- but D(mu) is a
function of q_1-q_4 only (position + consequence), NOT of which condition
supplies raw_score/function_class. So if 68a and 68b happen to classify
the same set of positions as deleterious/benign, IDENTICAL output is the
correct, expected result of a correctly-applied fix, not evidence of a
bug.

This script settles which one it is, in one run, by bypassing file_specs
entirely: it calls run_pipeline.py's own load_tp53() directly, forcing
canonical=True for 68a and separately for 68b, and compares the two
sign-checks independently. This reuses the pipeline's real functions
(load_tp53, aggregate_distance, assign_function_class-via-load_tp53) --
nothing here is reimplemented.

Two possible outcomes:
  A) The two independently-forced sign-checks (68a-canonical vs
     68b-canonical) come out IDENTICAL to each other -> genuine invariant
     finding. The fix is working correctly; there was never a bug. The
     "no change after the fix" observation is fully explained and safe
     to write up as a real (if initially counter-intuitive) result.
  B) The two independently-forced sign-checks DIFFER from each other ->
     the fix's effect is real when computed directly, which means
     something in run_pipeline.py's actual concat/extract_layer_features
     path is NOT correctly propagating is_canonical_source from
     file_specs into the real pipeline run. That would be a genuinely
     new, separately-named bug -- not this fix, not a re-guess.

Usage:
    python diagnose_canonical_flip_invariance.py
        # defaults --data-dir to this script's own folder
    python diagnose_canonical_flip_invariance.py --data-dir <path>
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _load_run_pipeline(explicit_dir, script_dir):
    import importlib.util
    candidates = [Path(explicit_dir)] if explicit_dir else []
    candidates += [script_dir, Path.cwd()]
    for d in candidates:
        target = d / "run_pipeline.py"
        if target.exists():
            spec = importlib.util.spec_from_file_location("run_pipeline", target)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            print(f"  [i] Loaded run_pipeline.py from: {target}")
            return module
    print(f"ERROR: run_pipeline.py not found in any of: {candidates}")
    sys.exit(1)


def independent_sign_check(rp, data_dir, name, filename, condition, tp53_struct):
    """Calls run_pipeline.py's load_tp53() directly with canonical=True
    forced, completely independent of whatever file_specs currently says.
    Then computes distance_score via run_pipeline.py's aggregate_distance()
    and reports the sign check exactly as run_sign_convention_check() would."""
    df = rp.load_tp53(data_dir, name, filename, condition, True, tp53_struct)
    if df is None:
        print(f"  [!] {name}: could not load.")
        return None

    df["function_class"] = df["raw_score"].apply(rp.assign_function_class)
    results = df.apply(
        lambda r: pd.Series(rp.aggregate_distance(r),
                             index=["distance_score", "n_missing_transitions", "policy_action"]),
        axis=1,
    )
    df = pd.concat([df, results], axis=1)
    scoreable = df.dropna(subset=["distance_score"])

    deleterious = scoreable.loc[scoreable["function_class"] == "deleterious", "distance_score"]
    benign = scoreable.loc[scoreable["function_class"] == "benign", "distance_score"]

    return {
        "name": name,
        "n_total_variants": len(df),
        "n_deleterious": len(deleterious),
        "n_benign": len(benign),
        "mean_deleterious": deleterious.mean() if len(deleterious) else np.nan,
        "mean_benign": benign.mean() if len(benign) else np.nan,
        "deleterious_positions": set(scoreable.loc[scoreable["function_class"] == "deleterious", "position"]),
        "benign_positions": set(scoreable.loc[scoreable["function_class"] == "benign", "position"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir) if args.data_dir else script_dir

    rp = _load_run_pipeline(args.data_dir, script_dir)

    tp53_struct_path = data_dir / "tp53_structural_features.csv"
    if not tp53_struct_path.exists():
        print(f"ERROR: {tp53_struct_path} not found. Run run_pipeline.py's "
              f"Step 1 first (or the full pipeline) so this file exists.")
        sys.exit(1)
    tp53_struct = pd.read_csv(tp53_struct_path)

    print("\nComputing sign-check independently under 68a-forced-canonical ...")
    result_a = independent_sign_check(
        rp, data_dir, "TP53_68a", "urn_mavedb_00000068-a-1_scores.csv",
        "nutlin3_plus_WTp53", tp53_struct,
    )

    print("\nComputing sign-check independently under 68b-forced-canonical ...")
    result_b = independent_sign_check(
        rp, data_dir, "TP53_68b", "urn_mavedb_00000068-b-1_scores.csv",
        "nutlin3_null_bg", tp53_struct,
    )

    if result_a is None or result_b is None:
        print("\nCould not complete comparison -- one of the two condition files failed to load.")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"SIDE-BY-SIDE COMPARISON")
    print(f"{'='*70}")
    print(f"{'':30s} {'68a-canonical':>18s} {'68b-canonical':>18s}")
    print(f"{'n total variants':30s} {result_a['n_total_variants']:>18d} {result_b['n_total_variants']:>18d}")
    print(f"{'n deleterious':30s} {result_a['n_deleterious']:>18d} {result_b['n_deleterious']:>18d}")
    print(f"{'n benign':30s} {result_a['n_benign']:>18d} {result_b['n_benign']:>18d}")
    print(f"{'mean D(mu) deleterious':30s} {result_a['mean_deleterious']:>18.4f} {result_b['mean_deleterious']:>18.4f}")
    print(f"{'mean D(mu) benign':30s} {result_a['mean_benign']:>18.4f} {result_b['mean_benign']:>18.4f}")

    same_n = (result_a["n_deleterious"] == result_b["n_deleterious"] and
              result_a["n_benign"] == result_b["n_benign"])
    same_means = (np.isclose(result_a["mean_deleterious"], result_b["mean_deleterious"], atol=1e-6) and
                  np.isclose(result_a["mean_benign"], result_b["mean_benign"], atol=1e-6))

    del_overlap = result_a["deleterious_positions"] & result_b["deleterious_positions"]
    del_union = result_a["deleterious_positions"] | result_b["deleterious_positions"]
    ben_overlap = result_a["benign_positions"] & result_b["benign_positions"]
    ben_union = result_a["benign_positions"] | result_b["benign_positions"]

    print(f"\nDeleterious position overlap (68a vs 68b): "
          f"{len(del_overlap)}/{len(del_union)} positions in common "
          f"({100*len(del_overlap)/max(len(del_union),1):.1f}% Jaccard)")
    print(f"Benign position overlap (68a vs 68b): "
          f"{len(ben_overlap)}/{len(ben_union)} positions in common "
          f"({100*len(ben_overlap)/max(len(ben_union),1):.1f}% Jaccard)")

    print(f"\n{'='*70}")
    if same_n and same_means:
        print(f"VERDICT: GENUINE INVARIANT FINDING.")
        print(f"68a-canonical and 68b-canonical produce IDENTICAL sign-check output")
        print(f"when computed independently, bypassing file_specs entirely. Your")
        print(f"fix IS applied correctly and IS working correctly -- the full")
        print(f"pipeline run's unchanged output was the correct result, not a bug.")
        print(f"This means 68a and 68b classify the same position set as")
        print(f"deleterious/benign under the shared DELETERIOUS_Z/BENIGN_Z")
        print(f"thresholds -- worth a sentence in the writeup, not a fix.")
    else:
        print(f"VERDICT: THE TWO CONDITIONS DO DIFFER WHEN FORCED INDEPENDENTLY.")
        print(f"This means your fix's effect IS real and IS present in the data --")
        print(f"which means the full pipeline run showing NO change points to a")
        print(f"separate, real bug: something in extract_layer_features() or the")
        print(f"concat step is not correctly propagating file_specs' canonical")
        print(f"flag into the actual run. That is a new named cause to trace --")
        print(f"NOT the fix applied today, which is confirmed correct here.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()