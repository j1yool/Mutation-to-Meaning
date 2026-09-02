import os
import pandas as pd
import numpy as np

REPO_ROOT = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"
LAYER_FEATURES_PATH = os.path.join(REPO_ROOT, "variant_layer_features_v1.csv")
DISTANCE_SCORES_PATH = os.path.join(REPO_ROOT, "variant_distance_scores_v1.csv")

def main():
    results = []

    if not os.path.exists(LAYER_FEATURES_PATH):
        results.append(f"ERROR: {LAYER_FEATURES_PATH} not found. Rerun path_check.py.")
        print("\n".join(results))
        return

    df = pd.read_csv(LAYER_FEATURES_PATH)
    q_cols = ["q_1", "q_2", "q_3", "q_4"]
    q_cols = [c for c in q_cols if c in df.columns]

    df["n_missing"] = df[q_cols].isna().sum(axis=1)

    results.append("=== MISSING-COUNT DISTRIBUTION (per gene) ===")
    for gene in df["gene"].unique() if "gene" in df.columns else [None]:
        sub = df[df["gene"] == gene] if gene else df
        counts = sub["n_missing"].value_counts().sort_index()
        results.append(f"\n{gene if gene else 'ALL'}:")
        for n_missing, count in counts.items():
            results.append(f"  {n_missing} missing: {count} ({count/len(sub)*100:.1f}%)")

    exactly_one = df[df["n_missing"] == 1]
    results.append(f"\n=== 'EXACTLY 1 MISSING' POPULATION (where A vs B policy diverges) ===")
    results.append(f"Total rows with exactly 1 missing q-value: {len(exactly_one)}")
    if "gene" in df.columns:
        results.append(str(exactly_one["gene"].value_counts()))

    if len(exactly_one) == 0:
        results.append(
            "\nCONCLUSION: Zero rows have exactly 1 missing value. "
            "Comparison A (flag-as-undefined for 2+) and Comparison B "
            "(renormalize-for-exactly-1) are therefore IDENTICAL in practice "
            "for this dataset -- there is no case where the renormalize branch "
            "ever fires. The A vs B distinction is currently moot, not unresolved."
        )
    else:
        results.append(
            "\n'Exactly 1 missing' rows exist -- A vs B policies will produce "
            "different D(mu) values for these rows. Comparing below."
        )
        # renormalize logic: reweight remaining 3 q-values to sum as if 4 were present
        def renormalize_row(row):
            present = row[q_cols].dropna()
            if len(present) == 0:
                return np.nan
            return present.mean() * len(q_cols)  # equal-weight renormalization

        exactly_one_copy = exactly_one.copy()
        exactly_one_copy["dmu_flagged_undefined"] = np.nan
        exactly_one_copy["dmu_renormalized"] = exactly_one_copy.apply(renormalize_row, axis=1)

        results.append(exactly_one_copy[["gene", "n_missing", "dmu_renormalized"]].describe().to_string())

    # Cross-check against the actual scored output, if present
    if os.path.exists(DISTANCE_SCORES_PATH):
        scored = pd.read_csv(DISTANCE_SCORES_PATH)
        results.append(f"\n=== CROSS-CHECK: variant_distance_scores_v1.csv ===")
        results.append(f"Rows: {len(scored)}, columns: {list(scored.columns)}")
        if "flag_undefined" in scored.columns:
            results.append(str(scored["flag_undefined"].value_counts()))
    else:
        results.append(f"\nNOTE: {DISTANCE_SCORES_PATH} not found for cross-check.")

    output_path = os.path.join(REPO_ROOT, "zero_fill_propagation_results.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print("\n".join(results))
    print(f"\nWritten to {output_path}")

if __name__ == "__main__":
    main()