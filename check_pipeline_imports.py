import os
import re

REPO_ROOT = r"C:\Users\jamoo\Downloads\MUTATION TO MEANING"

def find_py_files(root):
    out = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.endswith(".py"):
                out.append(os.path.join(dirpath, f))
    return out

def main():
    results = []
    files = find_py_files(REPO_ROOT)

    results.append("=== FILES THAT WRITE ANY .csv (to_csv calls) ===")
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            if ".to_csv(" in line:
                results.append(f"{path} : line {i+1} : {line.strip()}")

    results.append("\n=== ALL FILES CONTAINING 'q1' (any form: q1_, q1[, q1 =, etc) ===")
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            if re.search(r"\bq1\b|\bq1_", line) and "def q1_splicing_heuristic" not in line:
                results.append(f"{path} : line {i+1} : {line.strip()}")

    results.append("\n=== ALL FILES CONTAINING 'splicing' (case-insensitive) ===")
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        if "splicing" in text.lower():
            count = text.lower().count("splicing")
            results.append(f"{path} : {count} occurrence(s)")

    results.append("\n=== ALL .py FILES IN REPO (full inventory, in case something's outside expected names) ===")
    for path in files:
        results.append(path)

    output_path = os.path.join(REPO_ROOT, "t1_producer_trace.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))

    print("\n".join(results))
    print(f"\nWritten to {output_path}")

if __name__ == "__main__":
    main()