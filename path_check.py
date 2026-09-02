import os

REPO_ROOT = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"

TARGET_NAMES = [
    "tp53_dmu_scored.csv",          # original name the search was looking for
    "variant_layer_features_v1.csv", # confirmed real output, Step 2
    "variant_distance_scores_v1.csv" # confirmed real output, Step 3
]

def main():
    results = []
    results.append(f"Searching under: {REPO_ROOT}\n")

    all_files = []
    for dirpath, _, files in os.walk(REPO_ROOT):
        for f in files:
            all_files.append(os.path.join(dirpath, f))

    results.append("=== TARGET FILE RESOLUTION ===")
    for name in TARGET_NAMES:
        matches = [f for f in all_files if os.path.basename(f) == name]
        if matches:
            for m in matches:
                size_kb = os.path.getsize(m) / 1024
                results.append(f"FOUND: {name} -> {m} ({size_kb:.1f} KB)")
        else:
            results.append(f"NOT FOUND: {name}")

    results.append("\n=== ALL CSV FILES IN REPO (for reference) ===")
    csvs = [f for f in all_files if f.lower().endswith(".csv")]
    for c in sorted(csvs):
        size_kb = os.path.getsize(c) / 1024
        results.append(f"{c} ({size_kb:.1f} KB)")

    results.append("\n=== CURRENT WORKING DIRECTORY (relevant if any script uses relative paths) ===")
    results.append(os.getcwd())

    output_path = os.path.join(REPO_ROOT, "path_check_results.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print("\n".join(results))
    print(f"\nWritten to {output_path}")

if __name__ == "__main__":
    main()