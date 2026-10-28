"m2m_reclass_fig_dmu_v1.py"
if (Test-Path $f) { throw "$f already exists; stop and paste: Get-Item $f" }
$h = @'
"""
m2m_reclass_fig_dmu_v1.py  (Day 92)  EXPLORATORY figure, no pre-registration (R6).
BRCA1 D(mu) by T1 outcome (reclassified to pathogenic, reclassified to benign, stable), one point per variant.
Reads m2m_reclass_run_v1_variants.tsv and checks each group's median against m2m_reclass_run_v1_table.tsv
(hard stop on mismatch). No test is drawn; the benign group is descriptive only.
Run from the MUTATION TO MEANING folder:  python m2m_reclass_fig_dmu_v1.py
Output: m2m_reclass_fig_dmu_v1.png, m2m_reclass_fig_dmu_v1.pdf
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V, T = "m2m_reclass_run_v1_variants.tsv", "m2m_reclass_run_v1_table.tsv"


def stop(m):
    print("\nHARD STOP: " + m)
    sys.exit(1)


v = pd.read_csv(V, sep="\t")
t = pd.read_csv(T, sep="\t")
v = v[v.gene == "BRCA1"]
print("BRCA1 arms in variants file:", v.arm.value_counts().to_dict())
order = ["RECLASS_PATH", "RECLASS_BEN", "STABLE"]
if set(v.arm) != set(order):
    stop(f"arm labels are {sorted(set(v.arm))}, expected {order}")
tab = t[t.gene == "BRCA1"].set_index("contrast")
exp = {"RECLASS_PATH": (tab.loc["RECLASS_PATH_vs_STABLE", "median_D_arm"], int(tab.loc["RECLASS_PATH_vs_STABLE", "n_arm"]), int(tab.loc["RECLASS_PATH_vs_STABLE", "pos_arm"])),
       "RECLASS_BEN": (tab.loc["RECLASS_BEN_vs_STABLE", "median_D_arm"], int(tab.loc["RECLASS_BEN_vs_STABLE", "n_arm"]), int(tab.loc["RECLASS_BEN_vs_STABLE", "pos_arm"])),
       "STABLE": (tab.loc["RECLASS_PATH_vs_STABLE", "median_D_stable"], int(tab.loc["RECLASS_PATH_vs_STABLE", "n_stable"]), int(tab.loc["RECLASS_PATH_vs_STABLE", "pos_stable"]))}
labels = {"RECLASS_PATH": "Reclassified to\npathogenic", "RECLASS_BEN": "Reclassified to\nbenign", "STABLE": "Stayed uncertain"}
rng = np.random.default_rng(92)
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for i, arm in enumerate(order):
    d = v[v.arm == arm]
    med, n, npos = exp[arm]
    if abs(d.D.median() - med) > 1e-9 or len(d) != n or d.pos.nunique() != npos:
        stop(f"{arm}: file gives median {d.D.median()!r}, n {len(d)}, positions {d.pos.nunique()}; table gives {med!r}, {n}, {npos}")
    print(f"{arm:13s} n={len(d):3d} positions={d.pos.nunique():3d} median D = {d.D.median():.4f} (table {med:.4f})")
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d.D, s=16, alpha=0.65, edgecolor="none")
    ax.hlines(d.D.median(), i - 0.3, i + 0.3, color="black", lw=2)
ax.set_xticks(range(3))
ax.set_xticklabels([f"{labels[a]}\nn = {exp[a][1]} variants,\n{exp[a][2]} positions" for a in order], fontsize=8)
ax.set_ylabel("D(mu), higher = more pathogenic-like")
ax.set_title("BRCA1 VUS at T0 by ClinVar outcome at T1 (exploratory)", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("m2m_reclass_fig_dmu_v1.png", dpi=200)
fig.savefig("m2m_reclass_fig_dmu_v1.pdf")
print("wrote m2m_reclass_fig_dmu_v1.png and m2m_reclass_fig_dmu_v1.pdf")
'@
Set-Content -Path $f -Value $h -Encoding ascii
"lines (expect 53): " + (Get-Content $f).Count
python $f
if ($LASTEXITCODE -ne 0) { throw "figure script stopped; nothing committed" }
$out = @($f,"m2m_reclass_fig_dmu_v1.png","m2m_reclass_fig_dmu_v1.pdf")
foreach ($x in $out) { if (-not (Test-Path $x) -or (Get-Item $x).Length -eq 0) { throw "missing or empty: $x" } }
git add -- $out
$staged = @(git diff --cached --name-only --relative)
if ($staged.Count -ne 3) { git reset -q; throw "unexpected staged files: $staged" }
git diff --cached --stat
git commit -q -m "Day 92: exploratory BRCA1 D(mu) by T1 outcome figure"
git log -1 --format="m2m_commit %h %ci"
git push -q
"origin/main..HEAD:"; git log origin/main..HEAD --oneline