import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import subprocess

PATTERNS = ["3301", "3,301", "45 vs", "45vs"]

def search_current_files():
    hits = []
    for root, _, files in os.walk("."):
        if ".git" in root:
            continue
        for f in files:
            if f.endswith((".py", ".md", ".csv")):
                path = os.path.join(root, f)
                try:
                    with open(path, encoding="utf-8", errors="ignore") as fh:
                        for i, line in enumerate(fh, 1):
                            if any(p in line for p in PATTERNS):
                                hits.append(f"{path}:{i}: {line.strip()[:150]}")
                except Exception:
                    pass
    return hits

def search_git_log():
    hits = []
    try:
        out = subprocess.run(
            ["git", "log", "--all", "-p", "--", "*.py", "*.md"],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
            shell=True   # <-- add this
        ).stdout
        lines = out.splitlines()
        for i, line in enumerate(lines):
            if any(p in line for p in PATTERNS):
                commit_context = next(
                    (l for l in lines[max(0, i-30):i] if l.startswith("commit")),
                    "commit unknown"
                )
                hits.append(f"[{commit_context[:47]}] {line.strip()[:150]}")
    except Exception as e:
        hits.append(f"git search failed: {e}")
    return hits

with open("imbalance_source_investigation.md", "w", encoding="utf-8") as out:
    out.write("# Imbalance Source Investigation\n\n## Current files\n")
    current = search_current_files()
    out.write("\n".join(current) if current else "No matches in current files.\n")
    out.write("\n\n## Git history\n")
    history = search_git_log()
    out.write("\n".join(history[:20]) if history else "No matches in git history.\n")

print(f"Current file hits: {len(current)}")
print(f"Git history hits: {len(history)}")
print("Full results written to imbalance_source_investigation.md")