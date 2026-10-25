"""
m2m_archive_name_probe_v1.py -- Day 91 format probe for the archived variant_summary files. Not an analysis.
Reads ONLY AlleleID, Type, Name, GeneSymbol, Assembly and HGVS(p.) (where present) for BRCA1/TP53 rows.
ClinicalSignificance and ReviewStatus are never loaded. Refuses to run unless m2m_reclass_dmu_v1.py is committed,
clean and pushed, and selection_v1.tsv holds a T1 earlier than the CUTOFF_C month and a T0 12+ months before T1.
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HEADER = Path("m2m_reclass_dmu_v1.py")
SEL = Path("data") / "clinvar_archive" / "selection_v1.tsv"
OUTDIR = Path("data") / "clinvar_archive"
WANT = {"AlleleID", "Type", "Name", "GeneSymbol", "Assembly", "HGVS(p.)"}
GENE_RE = r"(?:^|;)(?:BRCA1|TP53)(?:;|$)"
MISSENSE_RE = re.compile(r"\(p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}\)")
CHUNK = 300000


def stop(msg):
    raise SystemExit("HARD STOP: " + msg)


def git(*a):
    r = subprocess.run(["git"] + list(a), capture_output=True, text=True)
    if r.returncode != 0:
        stop("git %s failed: %s" % (" ".join(a), r.stderr.strip()))
    return r.stdout


def month_of(name):
    m = re.search(r"variant_summary[_-]?(\d{4})[-_]?(\d{2})", name)
    if not m:
        stop("cannot read a release month from %s" % name)
    return int(m.group(1)) * 12 + int(m.group(2))


def guard():
    if not HEADER.exists() or HEADER.stat().st_size < 3000:
        stop("%s missing or empty" % HEADER)
    m = re.search(r'^CUTOFF_C\s*=\s*"(\d{4})-(\d{2})-\d{2}"\s*$', HEADER.read_text(encoding="utf-8"), re.M)
    if not m:
        stop("CUTOFF_C is not a date in %s" % HEADER)
    if git("status", "--porcelain", "--", str(HEADER)).strip():
        stop("%s is untracked or has uncommitted changes" % HEADER)
    if int(git("rev-list", "--count", "@{u}..HEAD").strip()) != 0:
        stop("unpushed commits; git push first")
    cm = int(m.group(1)) * 12 + int(m.group(2))
    rows = {}
    with open(SEL, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["role"]] = r
    if set(rows) != {"T0", "T1"}:
        stop("selection_v1.tsv must hold exactly T0 and T1")
    t1, t0 = month_of(rows["T1"]["name"]), month_of(rows["T0"]["name"])
    if not t1 < cm:
        stop("T1 %s is not earlier than the CUTOFF_C month; selection_v1.tsv is stale or wrong" % rows["T1"]["name"])
    if t1 - t0 < 12:
        stop("T0 is less than 12 months before T1")
    print("header commit:", git("log", "-1", "--format=%h %ci", "--", str(HEADER)).strip(), "| CUTOFF_C month ok")
    return rows


def usecols(c):
    return c.lstrip("#") in WANT


def probe(path):
    parts, n_total = [], 0
    for ch in pd.read_csv(path, sep="\t", compression="gzip", usecols=usecols, dtype=str,
                          chunksize=CHUNK, quoting=csv.QUOTE_NONE, on_bad_lines="warn"):
        ch.columns = [c.lstrip("#") for c in ch.columns]
        n_total += len(ch)
        hit = ch[ch["GeneSymbol"].fillna("").str.contains(GENE_RE, regex=True)]
        if len(hit):
            parts.append(hit)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out = ["columns read: %s" % list(d.columns),
           "rows scanned: %d | BRCA1/TP53 rows: %d | distinct AlleleID: %d"
           % (n_total, len(d), d["AlleleID"].nunique() if len(d) else 0)]
    if not len(d):
        return out
    out.append("GeneSymbol counts: %s" % d["GeneSymbol"].value_counts().head(6).to_dict())
    out.append("Assembly counts: %s" % d["Assembly"].value_counts(dropna=False).to_dict())
    out.append("Type counts (top 10): %s" % d["Type"].value_counts().head(10).to_dict())
    has_p = "HGVS(p.)" in d.columns
    out.append("HGVS(p.) column present: %s" % has_p)
    nm = d["Name"].fillna("")
    out.append("Name rows containing '(p.': %d | matching single-residue missense pattern: %d"
               % (int(nm.str.contains(r"\(p\.", regex=True).sum()), int(nm.str.contains(MISSENSE_RE).sum())))
    if has_p:
        out.append("HGVS(p.) non-empty: %d" % int((d["HGVS(p.)"].fillna("") != "").sum()))
    cols = [c for c in ("AlleleID", "Type", "Assembly", "Name", "HGVS(p.)") if c in d.columns]
    for g in ("BRCA1", "TP53"):
        sub = d[d["GeneSymbol"].fillna("").str.contains(r"(?:^|;)%s(?:;|$)" % g, regex=True)]
        out.append("--- %s: first 8 rows ---" % g)
        for _, r in sub.head(8).iterrows():
            out.append("  " + " | ".join(str(r[c]) for c in cols))
        odd = sub[sub["Name"].fillna("").str.contains(r"\(p\.", regex=True) & ~sub["Name"].fillna("").str.contains(MISSENSE_RE)]
        out.append("--- %s: 6 rows with a p. notation that is NOT a single-residue missense ---" % g)
        for _, r in odd.head(6).iterrows():
            out.append("  " + " | ".join(str(r[c]) for c in cols))
    return out


def main():
    rows = guard()
    lines = []
    for role in ("T0", "T1"):
        r = rows[role]
        lines.append("===== %s %s (sha256 %s)" % (role, r["name"], r["sha256"]))
        lines += probe(OUTDIR / r["name"])
    txt = "\n".join(lines)
    Path("m2m_archive_name_probe_v1_out.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print("\nwrote m2m_archive_name_probe_v1_out.txt")


if __name__ == "__main__":
    main()