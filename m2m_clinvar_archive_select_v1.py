"""
m2m_clinvar_archive_select_v1.py -- Day 91 data-acquisition tool. Not an analysis.
No classification value is read by this file; only file names, sizes, sha256 and header rows.

  python m2m_clinvar_archive_select_v1.py --list
      Crawl the ClinVar tab_delimited/archive listing (base page plus one level of subfolders),
      write data\\clinvar_archive\\listing_v1.tsv, print counts and the earliest/latest release.

  python m2m_clinvar_archive_select_v1.py --fetch --cutoff YYYY-MM-DD
      Apply release-selection rule D-R1 from m2m_reclass_dmu_v1.py, download T0 and T1,
      print sha256 and byte counts, print the column names of each file (header row only),
      write data\\clinvar_archive\\selection_v1.tsv.
"""
import argparse
import csv
import gzip
import hashlib
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/archive/"
OUT = Path("data") / "clinvar_archive"
NAME_RE = re.compile(r"variant_summary[_-]?(\d{4})[-_]?(\d{2})(?:[-_]?\d{2})?\.txt\.gz$", re.I)
REQUIRED = ["AlleleID", "ClinicalSignificance", "GeneSymbol", "Assembly", "ReviewStatus", "Name", "Type"]
MIN_GAP_MONTHS = 12
MAX_T0_TRIES = 3


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "m2m-research/1.0"})
    return urllib.request.urlopen(req, timeout=120)


def _hrefs(url):
    with _get(url) as r:
        txt = r.read().decode("utf-8", "replace")
    p = _Links()
    p.feed(txt)
    return p.hrefs


def _clean(h):
    if h.startswith(BASE):
        h = h[len(BASE):]
    if h.startswith(("?", "/", "#", "..", "http")):
        return None
    return h


def crawl():
    top = _hrefs(BASE)
    entries, subdirs = [], []
    for raw in top:
        h = _clean(raw)
        if h is None:
            continue
        if h.endswith("/"):
            subdirs.append(BASE + h)
            continue
        m = NAME_RE.search(h)
        if m:
            entries.append({"name": h.split("/")[-1], "url": BASE + h,
                            "year": int(m.group(1)), "month": int(m.group(2))})
    for sd in subdirs:
        for raw in _hrefs(sd):
            h = raw[len(sd):] if raw.startswith(sd) else raw
            if h.startswith(("?", "/", "#", "..", "http")) or h.endswith("/"):
                continue
            m = NAME_RE.search(h)
            if m:
                entries.append({"name": h.split("/")[-1], "url": sd + h,
                                "year": int(m.group(1)), "month": int(m.group(2))})
    entries.sort(key=lambda e: (e["year"], e["month"], e["name"]))
    return top, subdirs, entries


def check_unique_months(entries):
    seen = {}
    for e in entries:
        k = (e["year"], e["month"])
        if k in seen:
            raise SystemExit("HARD STOP: two files for %04d-%02d: %s and %s" % (k[0], k[1], seen[k], e["name"]))
        seen[k] = e["name"]


def select(entries, cutoff):
    """Pure function. Returns (t1_entry, ordered list of T0 candidates). D-R1."""
    cy, cm = cutoff
    pre = [e for e in entries if (e["year"], e["month"]) < (cy, cm)]
    if not pre:
        return None, []
    t1 = max(pre, key=lambda e: (e["year"], e["month"]))
    t1_idx = t1["year"] * 12 + t1["month"]
    cands = [e for e in entries if t1_idx - (e["year"] * 12 + e["month"]) >= MIN_GAP_MONTHS]
    return t1, cands[:MAX_T0_TRIES]


def read_header(url):
    with _get(url) as r:
        gz = gzip.GzipFile(fileobj=r)
        line = gz.readline().decode("utf-8", "replace").rstrip("\r\n")
    cols = line.split("\t")
    cols[0] = cols[0].lstrip("#")
    return cols


def download(e):
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / e["name"]
    h = hashlib.sha256()
    n = 0
    if dest.exists():
        with open(dest, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
                n += len(b)
        return n, h.hexdigest(), "already present"
    tmp = Path(str(dest) + ".part")
    with _get(e["url"]) as r:
        total = int(r.headers.get("Content-Length", "0") or 0)
        with open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                h.update(b)
                n += len(b)
    if total and n != total:
        raise SystemExit("HARD STOP: %s downloaded %d bytes, Content-Length %d" % (e["name"], n, total))
    tmp.replace(dest)
    return n, h.hexdigest(), "downloaded"


def cmd_list():
    top, subdirs, entries = crawl()
    OUT.mkdir(parents=True, exist_ok=True)
    print("base hrefs: %d | subfolders followed: %d | variant_summary files matched: %d" % (len(top), len(subdirs), len(entries)))
    if not entries:
        print("HARD STOP: no variant_summary file matched. First 40 hrefs:")
        for h in top[:40]:
            print("  ", h)
        sys.exit(2)
    check_unique_months(entries)
    with open(OUT / "listing_v1.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["name", "url", "year", "month"])
        for e in entries:
            w.writerow([e["name"], e["url"], e["year"], e["month"]])
    print("earliest: %s (%04d-%02d)" % (entries[0]["name"], entries[0]["year"], entries[0]["month"]))
    print("latest:   %s (%04d-%02d)" % (entries[-1]["name"], entries[-1]["year"], entries[-1]["month"]))
    print("first 3:", [e["name"] for e in entries[:3]])
    print("last 3: ", [e["name"] for e in entries[-3:]])
    print("wrote", OUT / "listing_v1.tsv")


def cmd_fetch(cutoff_str):
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", cutoff_str)
    if not m:
        raise SystemExit("HARD STOP: --cutoff must be YYYY-MM-DD")
    cutoff = (int(m.group(1)), int(m.group(2)))
    _, _, entries = crawl()
    if not entries:
        raise SystemExit("HARD STOP: listing empty")
    check_unique_months(entries)
    t1, cands = select(entries, cutoff)
    if t1 is None:
        raise SystemExit("D-R1: no release precedes the cutoff month. Comparison NOT run (report this).")
    if not cands:
        raise SystemExit("D-R1: no release at least %d months before T1 (%s). Comparison NOT run (report this)." % (MIN_GAP_MONTHS, t1["name"]))
    t1_cols = read_header(t1["url"])
    miss1 = [c for c in REQUIRED if c not in t1_cols]
    if miss1:
        raise SystemExit("HARD STOP: T1 %s lacks columns %s" % (t1["name"], miss1))
    t0, t0_cols = None, None
    for e in cands:
        cols = read_header(e["url"])
        miss = [c for c in REQUIRED if c not in cols]
        if miss:
            print("T0 candidate %s rejected, missing %s" % (e["name"], miss))
            continue
        t0, t0_cols = e, cols
        break
    if t0 is None:
        raise SystemExit("D-R1: no T0 candidate has the required columns. Comparison NOT run (report this).")
    print("cutoff month: %04d-%02d" % cutoff)
    print("T1 =", t1["name"])
    print("T0 =", t0["name"])
    rows = []
    for role, e, cols in (("T0", t0, t0_cols), ("T1", t1, t1_cols)):
        n, sha, status = download(e)
        print("%s %s: %s | %d bytes | sha256 %s" % (role, e["name"], status, n, sha))
        print("   columns (%d): %s" % (len(cols), cols))
        print("   VariationID present:", "VariationID" in cols)
        rows.append([role, e["name"], e["url"], n, sha, "VariationID" in cols])
    with open(OUT / "selection_v1.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["role", "name", "url", "bytes", "sha256", "has_VariationID"])
        w.writerows(rows)
    print("wrote", OUT / "selection_v1.tsv")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--fetch", action="store_true")
    ap.add_argument("--cutoff")
    a = ap.parse_args()
    if a.list:
        cmd_list()
    else:
        if not a.cutoff:
            raise SystemExit("HARD STOP: --fetch needs --cutoff YYYY-MM-DD")
        cmd_fetch(a.cutoff)


if __name__ == "__main__":
    main()