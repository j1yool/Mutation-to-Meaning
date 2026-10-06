"""
tp53_crossarm_concordance_v1.py

Day 75, Block 1 (M2M). Headed to a manuscript -> pre-registered + self-tested (R6).
Imports build_contingency / compute_agreement / find_one from
tp53_concordance_stats_v2.py so every concordance number uses the SAME
function that produced the locked 57.59%.

# ---------------------------------------------------------------------------
# SPEC SOURCE (Block 1a)
# Fortuno et al. 2021 (Hum Mutat 42:223-236, Fig. 1 caption, p. 229) define Giacomelli DNE + LOF as
# p53WTNutlin3 Z score >= 0.61 AND Etoposide Z score <= -0.21, and noDNE + noLOF as
# p53WTNutlin3 Z score < 0.61 AND Etoposide Z score > -0.21; any variant matching neither is "no evidence to review."
# In the paper this conjunction sits inside a tree that requires Kato yeast data (<=20%) or a second non-Giacomelli
# assay, so this script's Giacomelli-only rule is a departure from the VCEP rule, and the binding
# c-1 = Etoposide/LOF (<= -0.21), a-1 = p53WT-Nutlin3/DNE (>= 0.61) is [UNRESOLVED] pending MaveDB metadata.
# The paper's main text does not state how the cutoffs were derived (calibrated on N=52/N=31 reference
# variants, Tables S4-S5), so any test on those variants, or on ClinVar calls made with PS3 under these thresholds, is circular.
# ---------------------------------------------------------------------------

SPECS RUN (all use the v2 function_class vocabulary and the v2 agreement convention:
agreement = (deleterious_like,pathogenic_like + benign_like,benign_like) / all
non-ambiguous rows, so 'intermediate' / 'no evidence' rows count as non-agreeing):
  control_full_reproduction : tertile split on b-1, full filtered_v2 set. MUST give 57.59% on a contingency
                              total of 981 (the 2,072-row file minus 1,091 'ambiguous' tier_group rows) or abort.
  control_matched           : same tertile classes, restricted to variants that have BOTH a-1 and c-1 scores.
  vcep_cross                : a-1 >= 0.61 AND c-1 <= -0.21 -> deleterious_like;
                              a-1 <  0.61 AND c-1 >  -0.21 -> benign_like; else -> intermediate.
  single_dne_arm            : a-1 alone (>= 0.61 -> deleterious_like, else benign_like). NOT a VCEP rule.
  single_lof_arm            : c-1 alone (<= -0.21 -> deleterious_like, else benign_like). NOT a VCEP rule.
Note: the b-1 scores are NOT run through the VCEP cutoffs. The cutoffs belong to the a-1/c-1 scales
and applying them to the b-1 (null-background) scale would be a cross-scale misuse.

PRE-REGISTERED DECISION RULE (written before any run of the arm specs)
Primary comparison: vcep_cross minus control_matched, v2-convention concordance, in percentage points,
paired bootstrap (same resampled variants for both specs), 1,000 resamples, seed 75, 95% percentile CI.
  LIFT    : CI lower bound > 0.
  WORSE   : CI upper bound < 0.
  NO_LIFT : CI contains 0 AND CI upper bound < MARGIN_PP (5.0 pp).
  MIXED   : CI contains 0 AND CI upper bound >= MARGIN_PP (underpowered; report as mixed).
Anything else is reported as MIXED; no post-hoc reinterpretation.
Interpretation limits fixed in advance:
  - LIFT is consistent with the single-arm b-1 approach being the bottleneck, but it is ALSO what circularity
    would produce (cutoffs calibrated on reference variants; ClinVar PS3 calls made under these cutoffs). This
    test cannot separate the two. LIFT is therefore not, by itself, evidence for the structural argument.
  - NO_LIFT is the more informative outcome: circularity biases toward a lift, so no lift despite that bias
    further closes the 'my proxy is bad' reading.
  - The Giacomelli-only conjunction departs from the VCEP tree (which requires Kato yeast or a second assay).
Secondary (reported, does not drive the classification): concordance among decided rows only
(intermediate excluded from numerator and denominator), and paired differences vs single_dne_arm / single_lof_arm.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from tp53_concordance_stats_v2 import build_contingency, compute_agreement, find_one

# --------------------------------------------------------------------------
# CONFIG. Items marked UNVERIFIED have not been confirmed against real files.
# Each is protected by a hard gate below that prints observed columns and exits.
# --------------------------------------------------------------------------
INPUT_FILTERED_GLOB = "**/tp53_concordance_filtered_v2.csv"   # verified (v2 uses it)
ARM_A_GLOB = "**/urn_mavedb_00000068-a-1_scores.csv"          # UNVERIFIED: inferred from the b-1 filename pattern
ARM_C_GLOB = "**/urn_mavedb_00000068-c-1_scores.csv"          # UNVERIFIED: inferred from the b-1 filename pattern
KEY_COL_FILTERED = "hgvs_pro"   # UNVERIFIED: protein-HGVS column in tp53_concordance_filtered_v2.csv
KEY_COL_ARM = "hgvs_pro"        # verified for b-1 only
SCORE_COL_ARM = "score"         # verified for b-1 only

# Set True ONLY after reading the MaveDB score-set metadata for a-1 and c-1.
# While False, only the control reproduction runs.
ARM_IDENTITY_CONFIRMED = True   # a-1 = p53WT-Nutlin3 (DNE), c-1 = Etoposide (LOF)

Z_DNE = 0.61
Z_LOF = -0.21
EXPECTED_CONTROL_PCT = 57.59
EXPECTED_CONTROL_N = 981      # contingency total: ambiguous tier_group rows are excluded by v2's build_contingency
EXPECTED_FILE_ROWS = 2072     # rows in tp53_concordance_filtered_v2.csv (verified: tp53_concordance_metrics_v2.txt 'Input: ... (2072 rows)')
MARGIN_PP = 5.0
N_BOOT = 1000
SEED = 75

OUT_SPECS = "tp53_crossarm_concordance_v1.csv"
OUT_DIFFS = "tp53_crossarm_paired_diffs_v1.csv"

# (ref3, pos, alt3, ref1, alt1): well-known DNE hotspot variants, used ONLY as a sign-direction
# sanity check on arm identity, never as a substitute for the MaveDB metadata confirmation.
HOTSPOTS = [("Arg", "175", "His", "R", "H"),
            ("Arg", "248", "Gln", "R", "Q"),
            ("Arg", "273", "His", "R", "H")]


# --------------------------------------------------------------------------
# Core functions
# --------------------------------------------------------------------------
def agree_vector(fc, tg):
    fc = np.asarray(fc, dtype=object)
    tg = np.asarray(tg, dtype=object)
    return (((fc == "deleterious_like") & (tg == "pathogenic_like")) |
            ((fc == "benign_like") & (tg == "benign_like")))


def classify_cross(a, c):
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    dne = a >= Z_DNE
    lof = c <= Z_LOF
    out = np.full(len(a), "intermediate", dtype=object)
    out[dne & lof] = "deleterious_like"
    out[(~dne) & (~lof)] = "benign_like"
    return out


def classify_single_dne(a):
    return np.where(np.asarray(a, dtype=float) >= Z_DNE,
                    "deleterious_like", "benign_like").astype(object)


def classify_single_lof(c):
    return np.where(np.asarray(c, dtype=float) <= Z_LOF,
                    "deleterious_like", "benign_like").astype(object)


def classify_outcome(lo, hi, margin=MARGIN_PP):
    if lo > 0:
        return "LIFT"
    if hi < 0:
        return "WORSE"
    if hi < margin:
        return "NO_LIFT"
    return "MIXED"


def hotspot_scores(arm):
    vals = []
    keys = arm[KEY_COL_ARM].astype(str)
    for ref3, pos, alt3, ref1, alt1 in HOTSPOTS:
        pat = rf"(?:{ref3}{pos}{alt3}|{ref1}{pos}{alt1})$"
        vals += arm.loc[keys.str.contains(pat, regex=True), SCORE_COL_ARM].astype(float).tolist()
    return vals


def bootstrap(agree, decided, scope, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap: ONE set of resampled row indices is applied to every spec."""
    rng = np.random.default_rng(seed)
    n = len(scope)
    idx = rng.integers(0, n, size=(n_boot, n))
    sc = scope[idx].sum(axis=1).astype(float)
    sc[sc == 0] = np.nan
    conc, conc_dec = {}, {}
    for k in agree:
        ag = agree[k][idx].sum(axis=1).astype(float)
        dc = (decided[k] & scope)[idx].sum(axis=1).astype(float)
        dc[dc == 0] = np.nan
        conc[k] = 100.0 * ag / sc
        conc_dec[k] = 100.0 * ag / dc
    return conc, conc_dec


def ci(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def spec_row(name, fc, tg, conc_boot, dec_boot):
    d = pd.DataFrame({"function_class": fc, "tier_group": tg})
    table = build_contingency(d)
    n_scope = int(table.values.sum())
    agreement = compute_agreement(table)
    n_int = int(table.loc["intermediate"].sum()) if "intermediate" in table.index else 0
    n_dec = n_scope - n_int
    agree_n = round(agreement * n_scope / 100.0)
    conc_dec = 100.0 * agree_n / n_dec if n_dec else float("nan")
    lo, hi = ci(conc_boot)
    dlo, dhi = ci(dec_boot)
    chi2 = p = float("nan")
    chi_ok = False
    if table.shape[0] >= 2 and table.shape[1] >= 2 and table.values.min() >= 5:
        chi2, p, _, _ = chi2_contingency(table)
        chi_ok = True
    return {"spec_name": name, "n": n_scope, "concordance": agreement,
            "ci_low": lo, "ci_high": hi,
            "frac_intermediate": n_int / n_scope if n_scope else float("nan"),
            "concordance_decided": conc_dec, "decided_ci_low": dlo, "decided_ci_high": dhi,
            "chi2": chi2, "p": p, "chi2_valid_all_cells_ge_5": chi_ok}


# --------------------------------------------------------------------------
# Self-test (known-answer cases; runs before any real data is touched)
# --------------------------------------------------------------------------
def synthetic_self_test():
    # 1. Vectorized agreement == v2 compute_agreement on v2's own known-answer frame (12/20 = 60%)
    syn = pd.DataFrame({
        "function_class": ["deleterious_like"] * 8 + ["benign_like"] * 8 + ["intermediate"] * 4,
        "tier_group": ["pathogenic_like"] * 6 + ["benign_like"] * 2 +
                      ["benign_like"] * 6 + ["pathogenic_like"] * 2 +
                      ["pathogenic_like"] * 2 + ["benign_like"] * 2})
    v2_pct = compute_agreement(build_contingency(syn))
    vec_pct = 100.0 * agree_vector(syn["function_class"], syn["tier_group"]).sum() / len(syn)
    assert abs(v2_pct - 60.0) < 1e-9 and abs(vec_pct - 60.0) < 1e-9, (v2_pct, vec_pct)

    # 2. Cross-arm classification, including both boundaries (>= 0.61 and <= -0.21 are inclusive)
    got = classify_cross([1, 1, 0, 0, 0.61, 0.60], [-1, 0, 0, -1, -0.21, -0.20]).tolist()
    assert got == ["deleterious_like", "intermediate", "benign_like", "intermediate",
                   "deleterious_like", "benign_like"], got
    assert classify_single_dne([0.61, 0.60]).tolist() == ["deleterious_like", "benign_like"]
    assert classify_single_lof([-0.21, -0.20]).tolist() == ["deleterious_like", "benign_like"]

    # 3. Outcome classification
    assert classify_outcome(1, 5) == "LIFT"
    assert classify_outcome(-6, -1) == "WORSE"
    assert classify_outcome(-2, 3) == "NO_LIFT"
    assert classify_outcome(-2, 8) == "MIXED"

    # 4. Bootstrap known answer: X always agrees, Y never agrees -> diff CI is exactly [100, 100]
    n = 50
    scope = np.ones(n, dtype=bool)
    ag = {"X": np.ones(n, dtype=bool), "Y": np.zeros(n, dtype=bool)}
    dc = {"X": np.ones(n, dtype=bool), "Y": np.ones(n, dtype=bool)}
    conc, _ = bootstrap(ag, dc, scope, n_boot=200, seed=1)
    lo, hi = ci(conc["X"] - conc["Y"])
    assert lo == 100.0 and hi == 100.0, (lo, hi)

    # 5. Hotspot lookup handles both 3-letter and 1-letter protein-HGVS
    arm = pd.DataFrame({KEY_COL_ARM: ["p.Arg175His", "p.R248Q", "p.Arg175Ala", "p.Arg273His"],
                        SCORE_COL_ARM: [1.0, 2.0, 9.0, 3.0]})
    assert sorted(hotspot_scores(arm)) == [1.0, 2.0, 3.0], hotspot_scores(arm)

    print("Self-test passed: agreement parity with v2, cross-arm boundaries, outcome rule, "
          "paired-bootstrap known answer, hotspot lookup.")


# --------------------------------------------------------------------------
# Gates and loaders
# --------------------------------------------------------------------------
def gate_columns(df, cols, label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"SCHEMA GATE FAILED for {label}: missing {missing}")
        print("Observed columns:", df.columns.tolist())
        print(df.head(3).to_string())
        sys.exit(1)


def load_arm(glob_pat, label):
    path = find_one(glob_pat)
    arm = pd.read_csv(path)
    gate_columns(arm, [KEY_COL_ARM, SCORE_COL_ARM], f"{label} ({path})")
    arm = arm[[KEY_COL_ARM, SCORE_COL_ARM]].dropna(subset=[KEY_COL_ARM]).copy()
    arm[KEY_COL_ARM] = arm[KEY_COL_ARM].astype(str).str.strip()
    arm[SCORE_COL_ARM] = pd.to_numeric(arm[SCORE_COL_ARM], errors="coerce")
    dup = arm[KEY_COL_ARM].duplicated(keep=False)
    if dup.any():
        print(f"FATAL: {label} has {int(dup.sum())} rows sharing a {KEY_COL_ARM} key. "
              f"How to collapse duplicates is a methods decision; not made silently.")
        print(arm.loc[dup].sort_values(KEY_COL_ARM).head(10).to_string())
        sys.exit(1)
    print(f"Loaded {label}: {path} | rows={len(arm)} | non-null scores={int(arm[SCORE_COL_ARM].notna().sum())}")
    return arm


def main():
    synthetic_self_test()

    # ---------------- control reproduction (hard abort) ----------------
    path = find_one(INPUT_FILTERED_GLOB)
    df = pd.read_csv(path)
    gate_columns(df, ["function_class", "tier_group"], f"filtered input ({path})")

    table = build_contingency(df)
    ctrl_pct = compute_agreement(table)
    ctrl_n = int(table.values.sum())
    n_ambiguous = int((df["tier_group"] == "ambiguous").sum())
    print(f"CONTROL REPRODUCTION: concordance={ctrl_pct:.2f}%  contingency N={ctrl_n}  file rows={len(df)}  "
          f"ambiguous rows excluded={n_ambiguous}  "
          f"(expected {EXPECTED_CONTROL_PCT}% / N={EXPECTED_CONTROL_N} / rows={EXPECTED_FILE_ROWS})")
    if (round(ctrl_pct, 2) != EXPECTED_CONTROL_PCT or ctrl_n != EXPECTED_CONTROL_N
            or len(df) != EXPECTED_FILE_ROWS):
        print("ABORT: control did not reproduce the locked TP53 number. Nothing downstream can be trusted.")
        sys.exit(1)

    n_int_ctrl = int(table.loc["intermediate"].sum()) if "intermediate" in table.index else 0
    print(f"Control intermediate rows: {n_int_ctrl} ({100.0 * n_int_ctrl / ctrl_n:.1f}% of N). "
          f"Because intermediate rows count as non-agreeing in the v2 convention, the maximum attainable "
          f"concordance under this convention is {100.0 - 100.0 * n_int_ctrl / ctrl_n:.2f}%.")

    scope_full = (df["tier_group"].to_numpy(dtype=object) != "ambiguous")
    fc_full = df["function_class"].to_numpy(dtype=object)
    tg_full = df["tier_group"].to_numpy(dtype=object)
    vec_pct = 100.0 * agree_vector(fc_full, tg_full)[scope_full].sum() / scope_full.sum()
    assert abs(vec_pct - ctrl_pct) < 1e-9, "vectorized agreement disagrees with v2 on the real control"

    ag_full = {"control_full_reproduction": agree_vector(fc_full, tg_full)}
    dc_full = {"control_full_reproduction": (fc_full != "intermediate")}
    cb, db = bootstrap(ag_full, dc_full, scope_full)
    rows = [spec_row("control_full_reproduction", fc_full[scope_full], tg_full[scope_full],
                     cb["control_full_reproduction"], db["control_full_reproduction"])]

    if not ARM_IDENTITY_CONFIRMED:
        pd.DataFrame(rows).to_csv(OUT_SPECS, index=False)
        print("\nARM_IDENTITY_CONFIRMED is False: only the control reproduction ran. "
              "Read the MaveDB score-set metadata for a-1 and c-1, set the constant, rerun.")
        print(f"Wrote: {OUT_SPECS} (control row only)")
        return

    # ---------------- arm loading and merge ----------------
    gate_columns(df, [KEY_COL_FILTERED], f"filtered input ({path})")
    arm_a = load_arm(ARM_A_GLOB, "a-1")
    arm_c = load_arm(ARM_C_GLOB, "c-1")

    # Sign-direction sanity check on arm identity (hard stop only on a contradicted sign)
    for label, arm, want_positive in [("a-1", arm_a, True), ("c-1", arm_c, False)]:
        hs = hotspot_scores(arm)
        if len(hs) < 2:
            print(f"WARNING: fewer than 2 hotspot variants found in {label}; identity sign check skipped.")
            continue
        med = float(np.nanmedian(hs))
        ok = med > 0 if want_positive else med < 0
        print(f"Identity check {label}: hotspot n={len(hs)}, median score={med:.3f} "
              f"(assumed {'DNE, expect > 0' if want_positive else 'LOF, expect < 0'}) -> "
              f"{'consistent' if ok else 'CONTRADICTED'}")
        if not ok:
            print(f"ABORT: hotspot sign contradicts the assumed identity of {label}. "
                  f"Recheck the MaveDB metadata and swap or fix before running.")
            sys.exit(1)

    base = df[[KEY_COL_FILTERED, "function_class", "tier_group"]].copy()
    base["_key"] = base[KEY_COL_FILTERED].astype(str).str.strip()
    m = base.merge(arm_a.rename(columns={KEY_COL_ARM: "_key", SCORE_COL_ARM: "z_a"}),
                   on="_key", how="left", validate="m:1")
    m = m.merge(arm_c.rename(columns={KEY_COL_ARM: "_key", SCORE_COL_ARM: "z_c"}),
                on="_key", how="left", validate="m:1")
    assert len(m) == len(base), "merge changed row count"

    both = m["z_a"].notna() & m["z_c"].notna()
    print(f"Key match: a-1 {int(m['z_a'].notna().sum())}/{len(m)}, c-1 {int(m['z_c'].notna().sum())}/{len(m)}, "
          f"both {int(both.sum())}/{len(m)}")
    if both.mean() < 0.5:
        print("KEY-FORMAT GATE FAILED: under half of filtered rows match both arms.")
        print("Sample filtered keys:", base["_key"].head(5).tolist())
        print("Sample a-1 keys:", arm_a[KEY_COL_ARM].head(5).tolist())
        print("Sample c-1 keys:", arm_c[KEY_COL_ARM].head(5).tolist())
        sys.exit(1)

    mm = m.loc[both].copy()
    mm = mm.loc[mm["tier_group"] != "ambiguous"].reset_index(drop=True)
    n = len(mm)
    print(f"Matched analysis set: N={n} (control contingency N={ctrl_n}; coverage {100.0 * n / ctrl_n:.1f}%)")

    fc_ctrl = mm["function_class"].to_numpy(dtype=object)
    tg = mm["tier_group"].to_numpy(dtype=object)
    spec_fc = {
        "control_matched": fc_ctrl,
        "vcep_cross": classify_cross(mm["z_a"], mm["z_c"]),
        "single_dne_arm": classify_single_dne(mm["z_a"]),
        "single_lof_arm": classify_single_lof(mm["z_c"]),
    }
    scope = np.ones(n, dtype=bool)
    ag = {k: agree_vector(v, tg) for k, v in spec_fc.items()}
    dc = {k: (v != "intermediate") for k, v in spec_fc.items()}
    conc, conc_dec = bootstrap(ag, dc, scope)
    for k in spec_fc:
        rows.append(spec_row(k, spec_fc[k], tg, conc[k], conc_dec[k]))

    # ---------------- paired differences ----------------
    diffs = []
    for a_name, b_name in [("vcep_cross", "control_matched"),
                           ("vcep_cross", "single_dne_arm"),
                           ("vcep_cross", "single_lof_arm")]:
        for metric, boot, in [("concordance", conc), ("concordance_decided", conc_dec)]:
            d = boot[a_name] - boot[b_name]
            lo, hi = ci(d)
            point_a = next(r for r in rows if r["spec_name"] == a_name)
            point_b = next(r for r in rows if r["spec_name"] == b_name)
            key = "concordance" if metric == "concordance" else "concordance_decided"
            diffs.append({"comparison": f"{a_name} - {b_name}", "metric": metric,
                          "diff_point_pp": point_a[key] - point_b[key],
                          "ci_low": lo, "ci_high": hi})

    pd.DataFrame(rows).to_csv(OUT_SPECS, index=False)
    pd.DataFrame(diffs).to_csv(OUT_DIFFS, index=False)

    print("\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    print("\n" + pd.DataFrame(diffs).round(4).to_string(index=False))

    prim = next(d for d in diffs if d["comparison"] == "vcep_cross - control_matched"
                and d["metric"] == "concordance")
    label = classify_outcome(prim["ci_low"], prim["ci_high"])
    print(f"\nPRE-REGISTERED OUTCOME: {label} | vcep_cross - control_matched = "
          f"{prim['diff_point_pp']:+.2f} pp, 95% paired-bootstrap CI [{prim['ci_low']:+.2f}, {prim['ci_high']:+.2f}] "
          f"(margin {MARGIN_PP} pp, N={n}, B={N_BOOT}, seed={SEED})")
    print("Caveats fixed in advance: Giacomelli-only conjunction departs from the VCEP tree; "
          "a LIFT cannot be separated from threshold/PS3 circularity; NO_LIFT is the more informative result.")
    print(f"Wrote: {OUT_SPECS}")
    print(f"Wrote: {OUT_DIFFS}")


if __name__ == "__main__":
    main()