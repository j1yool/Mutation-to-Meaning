"""
diagnose_missingness_mechanism_v1.py

Day 50 | Mutation-to-Meaning Distance | Block 2

Purpose:
    Diagnose the mechanism behind the observed asymmetric missingness in
    q_3/q_4 (70% dropout in benign class vs. 16% in deleterious class) in
    variant_layer_features_v2.csv.

    This script does NOT attempt to prove MCAR/MAR/MNAR definitively.
    It can only:
      (a) test for class-dependence in missingness (chi-square on M ~ function_class)
      (b) test whether missingness correlates with observed q_1/q_2 values
          within each class (Mann-Whitney U), as a proxy for "does missingness
          track apparent severity even among fully-observed covariates"

    A synthetic self-test MUST pass before the real-data pass runs. The
    self-test explicitly confirms that this diagnostic battery CANNOT
    distinguish true MAR-on-class from true MNAR (missingness driven by the
    unobserved q_3/q_4 value itself) -- if the self-test ever reports that it
    CAN tell these apart, that is a bug in the self-test logic, not a
    discovery, and the script halts before touching real data.

Environment:
    Threading env vars set before any numeric import (Windows requirement).

Schema contract (VERIFIED against real variant_layer_features_v2.csv on
2026-08-17, superseding earlier RESEARCH_LOG description of this file):
    variant_layer_features_v2.csv must contain:
        q_1, q_2, q_3, q_4            (float64, q_3/q_4 may be NaN)
        function_class                 (str, values observed: NaN (16564 rows,
                                        unassigned -- no canonical function call),
                                        'benign' (5377), 'intermediate' (4380),
                                        'deleterious' (2394), 'VUS' (601))
        is_canonical_source             (bool -- native True/False, NOT the
                                        string 'True'/'False' previously
                                        assumed in RESEARCH_LOG. Corrected here
                                        after direct inspection.)
        n_missing_transitions           (int64 -- independent cross-check
                                        column for missingness count per row;
                                        used to validate the M indicator below,
                                        not as a primary signal.)
    This diagnostic's core question (asymmetric benign-vs-deleterious q_3/q_4
    dropout) only concerns rows where function_class is 'benign' or
    'deleterious'. Rows with NaN, 'intermediate', or 'VUS' are reported for
    completeness but excluded from the chi-square / Mann-Whitney tests, which
    are pre-registered to compare benign vs. deleterious specifically.
    No column is guessed. If any required column is absent, the script exits
    with the actual column list and does not proceed.

Outputs:
    missingness_diagnostic_v1.csv
    missingness_mechanism_report_v1.md
"""

import os

# ---------------------------------------------------------------------------
# Threading env vars MUST be set before any numeric library import.
# ---------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import datetime
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REAL_DATA_PATH = "variant_layer_features_v2.csv"
OUTPUT_CSV = "missingness_diagnostic_v1.csv"
OUTPUT_REPORT = "missingness_mechanism_report_v1.md"

REQUIRED_COLUMNS = [
    "q_1", "q_2", "q_3", "q_4", "function_class",
    "is_canonical_source", "n_missing_transitions",
]

# The two classes this diagnostic's core comparison concerns. Other observed
# function_class values (NaN, 'intermediate', 'VUS') are reported but not
# tested here -- the pre-registered question is specifically about the
# benign-vs-deleterious asymmetry.
PRIMARY_CLASSES = ["benign", "deleterious"]

ALPHA = 0.05
RNG_SEED = 20260817  # fixed seed for reproducible synthetic self-test

# ---------------------------------------------------------------------------
# Core diagnostic functions (shared by self-test and real-data pass)
# ---------------------------------------------------------------------------

def validate_schema(df: pd.DataFrame, source_label: str) -> None:
    """FATAL exit with actual column list if required columns are missing.
    No column name is ever guessed or silently coerced."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(
            f"FATAL: schema mismatch in {source_label}.\n"
            f"Missing required columns: {missing}\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"Halting per no-column-guessing rule. Fix schema or update "
            f"REQUIRED_COLUMNS deliberately -- do not coerce."
        )


def build_missingness_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """Construct joint-missingness indicator M for q_3/q_4.

    Per confirmed prior finding, q_3 and q_4 are jointly missing together.
    This function checks that assumption explicitly rather than assuming it.
    Any row where exactly one of q_3/q_4 is missing (XOR case) contradicts
    the prior finding and is a named-cause event -- the script halts with
    the exact count rather than handling it silently.
    """
    q3_missing = df["q_3"].isna()
    q4_missing = df["q_4"].isna()
    xor_missing = q3_missing ^ q4_missing
    xor_count = int(xor_missing.sum())

    if xor_count > 0:
        sys.exit(
            f"FATAL: joint-missingness assumption violated.\n"
            f"{xor_count} row(s) have exactly one of q_3/q_4 missing "
            f"(not jointly missing as previously confirmed).\n"
            f"This contradicts the prior finding recorded in RESEARCH_LOG and "
            f"is a named-cause event requiring investigation before this "
            f"diagnostic can proceed. Halting per no-silent-handling rule.\n"
            f"Sample offending indices: {list(df.index[xor_missing][:10])}"
        )

    df = df.copy()
    df["M"] = (q3_missing & q4_missing).astype(int)
    return df


def run_diagnostic_battery(df: pd.DataFrame) -> dict:
    """Run the full diagnostic battery on a dataframe that already has
    'M' (missingness indicator) and 'function_class' columns.

    Returns a dict of results used both by the self-test (to check
    classification behavior) and the real-data pass (to write outputs).
    """
    results = {}

    # --- Per-class missingness rates with exact counts ---
    per_class = df.groupby("function_class")["M"].agg(["sum", "count"])
    per_class["rate"] = per_class["sum"] / per_class["count"]
    results["per_class_rates"] = per_class

    # --- Chi-square test: M ~ function_class ---
    contingency = pd.crosstab(df["function_class"], df["M"])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        chi2, chi2_p, dof = np.nan, np.nan, np.nan
    else:
        chi2, chi2_p, dof, _ = stats.chi2_contingency(contingency)
    results["chi2_stat"] = chi2
    results["chi2_p"] = chi2_p
    results["chi2_dof"] = dof
    results["contingency"] = contingency

    # --- Within-class Mann-Whitney U: q_1, q_2 (missing-group vs non-missing-group) ---
    # NOTE: q_1/q_2 informativeness is checked and flagged, not assumed. A
    # feature with near-zero variance (e.g. a constant) can produce a
    # trivially non-significant or degenerate test result that should not be
    # read as "no severity signal" -- it means the feature carries no signal
    # at all, full stop. This is surfaced via 'feature_nunique' below rather
    # than silently treating a constant column as an informative covariate.
    mw_results = []
    for cls, sub in df.groupby("function_class"):
        missing_group = sub[sub["M"] == 1]
        observed_group = sub[sub["M"] == 0]
        for feat in ["q_1", "q_2"]:
            a = missing_group[feat].dropna()
            b = observed_group[feat].dropna()
            feat_nunique = df[feat].nunique()
            if len(a) < 2 or len(b) < 2:
                u_stat, p_val = np.nan, np.nan
                note = f"insufficient n (missing_group n={len(a)}, observed_group n={len(b)})"
            elif feat_nunique <= 1:
                u_stat, p_val = np.nan, np.nan
                note = f"feature is constant (nunique={feat_nunique}) -- uninformative, not tested"
            else:
                u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
                note = (
                    f"low-cardinality feature (nunique={feat_nunique}) -- "
                    f"p-value reflects differing proportions across discrete "
                    f"levels, not a continuous severity gradient; see "
                    f"discrete-level crosstab for interpretation"
                    if feat_nunique <= 10 else ""
                )
            mw_results.append({
                "function_class": cls,
                "feature": feat,
                "feature_nunique": feat_nunique,
                "n_missing_group": len(a),
                "n_observed_group": len(b),
                "median_missing_group": a.median() if len(a) else np.nan,
                "median_observed_group": b.median() if len(b) else np.nan,
                "u_stat": u_stat,
                "p_value": p_val,
                "note": note,
            })
    results["mann_whitney"] = pd.DataFrame(mw_results)

    # --- Discrete-level crosstabs for low-cardinality features (nunique<=10) ---
    # This is what actually explains a significant Mann-Whitney on a
    # near-categorical feature: which specific level(s) differ in frequency
    # between the missing-group and observed-group, within each class.
    crosstabs = {}
    for feat in ["q_1", "q_2"]:
        if df[feat].nunique() <= 10 and df[feat].nunique() > 1:
            for cls, sub in df.groupby("function_class"):
                ct = pd.crosstab(sub[feat], sub["M"], normalize="columns")
                ct.columns = ["observed_group_frac", "missing_group_frac"] if list(ct.columns) == [0, 1] else ct.columns
                crosstabs[(feat, cls)] = ct
    results["discrete_crosstabs"] = crosstabs

    return results


def classify_mechanism(results: dict) -> str:
    """Produce an unhedged classification string from battery results.
    Explicitly cannot distinguish MAR-on-class from MNAR -- states this
    limitation directly rather than overclaiming."""
    chi2_p = results["chi2_p"]
    mw = results["mann_whitney"]

    class_dependent = (not np.isnan(chi2_p)) and (chi2_p < ALPHA)
    within_class_signal = ((mw["p_value"] < ALPHA) & mw["p_value"].notna()).any()

    if not class_dependent and not within_class_signal:
        return (
            "No evidence of class-dependent missingness and no within-class "
            "signal detected in observed covariates (q_1/q_2). Consistent "
            "with missingness unrelated to class or observed severity in "
            "this test battery. This does NOT rule out MNAR driven purely "
            "by the unobserved q_3/q_4 value, which cannot be tested directly."
        )
    elif class_dependent and not within_class_signal:
        return (
            "Missingness is class-dependent (chi-square rejects independence "
            "of M and function_class). No within-class signal detected in "
            "observed covariates (q_1/q_2), so no evidence of additional "
            "severity-linked dropout beyond class membership itself. This "
            "pattern is CONSISTENT WITH MAR-on-observed-class. It is "
            "statistically indistinguishable from an MNAR mechanism that "
            "happens to correlate with class but not with q_1/q_2 -- MAR vs. "
            "MNAR cannot be resolved by this test."
        )
    elif class_dependent and within_class_signal:
        return (
            "Missingness is class-dependent AND shows within-class signal on "
            "observed covariates (q_1/q_2): variants missing q_3/q_4 differ "
            "systematically in q_1/q_2 from variants with q_3/q_4 observed, "
            "even within the same function_class. This is evidence AGAINST "
            "simple MAR-on-class-alone and raises concern that dropout tracks "
            "severity in a way that could bias the CONFIRMED verdict's "
            "direction, not just its magnitude. Flagged as priority for "
            "sensitivity analysis before the Day 48 verdict is treated as final."
        )
    else:
        return (
            "No class-dependence detected, but within-class signal on q_1/q_2 "
            "was found. Missingness does not track function_class but does "
            "track observed severity proxies within at least one class. "
            "Mechanism is not simple MCAR; further investigation needed."
        )


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------

def build_synthetic_dataset(rng: np.random.Generator) -> pd.DataFrame:
    """Three-group synthetic dataset:
      (a) MCAR group    : missingness independent of class and q_1/q_2
      (b) MAR-on-class   : missingness probability depends only on function_class
      (c) MNAR group     : missingness probability depends on the TRUE (hidden)
                            q_3 value itself, generated here as ground truth
                            before being masked.

    Groups (b) and (c) are each split further by class to give the chi-square
    test something to detect, and are constructed so that q_1/q_2 carry NO
    independent signal about missingness in (b), forcing the test to rely on
    class alone -- while in (c), missingness depends on the hidden q_3, which
    is deliberately uncorrelated with q_1/q_2 as well. This means the
    Mann-Whitney proxy (q_1/q_2) should show NO within-class signal in either
    (b) or (c) -- confirming the battery cannot distinguish them.
    """
    n_per_class_per_group = 300
    rows = []

    for group_label in ["mcar", "mar_class", "mnar"]:
        for cls in ["benign", "deleterious"]:
            n = n_per_class_per_group
            q1 = rng.normal(0, 1, n)
            q2 = rng.normal(0, 1, n)
            # true hidden q_3 value, independent of q_1/q_2
            true_q3 = rng.normal(0, 1, n)
            true_q4 = rng.normal(0, 1, n)

            if group_label == "mcar":
                miss_prob = np.full(n, 0.3)
            elif group_label == "mar_class":
                # class-dependent, but independent of q1/q2 and independent of true_q3
                miss_prob = np.full(n, 0.70 if cls == "benign" else 0.16)
            else:  # mnar
                # missingness driven by the hidden true_q3 value itself, not by class,
                # not by q1/q2. Use a logistic function of true_q3 so higher true_q3
                # values are more likely to be dropped -- unobservable from q1/q2.
                miss_prob = 1 / (1 + np.exp(-1.5 * true_q3))

            is_missing = rng.random(n) < miss_prob
            q3 = np.where(is_missing, np.nan, true_q3)
            q4 = np.where(is_missing, np.nan, true_q4)

            for i in range(n):
                rows.append({
                    "q_1": q1[i], "q_2": q2[i], "q_3": q3[i], "q_4": q4[i],
                    "function_class": cls,
                    "is_canonical_source": True,
                    "n_missing_transitions": 2 if is_missing[i] else 0,
                    "_synthetic_group": group_label,
                })

    return pd.DataFrame(rows)


def run_self_test() -> None:
    print("=" * 70)
    print("SELF-TEST: synthetic missingness mechanism recovery")
    print("=" * 70)

    rng = np.random.default_rng(RNG_SEED)
    synth = build_synthetic_dataset(rng)
    validate_schema(synth, "synthetic self-test dataset")

    failures = []

    # --- (a) MCAR subset ---
    mcar_df = synth[synth["_synthetic_group"] == "mcar"].drop(columns=["_synthetic_group"])
    mcar_df = build_missingness_indicator(mcar_df)
    mcar_results = run_diagnostic_battery(mcar_df)
    mcar_verdict = classify_mechanism(mcar_results)
    print("\n[MCAR subset] chi2_p =", mcar_results["chi2_p"])
    print("[MCAR subset] verdict snippet:", mcar_verdict[:80])
    if mcar_results["chi2_p"] is not None and not np.isnan(mcar_results["chi2_p"]):
        if mcar_results["chi2_p"] < ALPHA:
            failures.append(
                "MCAR subset incorrectly flagged as class-dependent "
                f"(chi2_p={mcar_results['chi2_p']:.4f} < {ALPHA}). "
                "Expected chi2_p >= alpha for true MCAR."
            )

    # --- (b) MAR-on-class subset ---
    mar_df = synth[synth["_synthetic_group"] == "mar_class"].drop(columns=["_synthetic_group"])
    mar_df = build_missingness_indicator(mar_df)
    mar_results = run_diagnostic_battery(mar_df)
    mar_verdict = classify_mechanism(mar_results)
    print("\n[MAR-on-class subset] chi2_p =", mar_results["chi2_p"])
    print("[MAR-on-class subset] verdict snippet:", mar_verdict[:80])
    if np.isnan(mar_results["chi2_p"]) or mar_results["chi2_p"] >= ALPHA:
        failures.append(
            "MAR-on-class subset FAILED to be flagged as class-dependent "
            f"(chi2_p={mar_results['chi2_p']}). Expected chi2_p < {ALPHA}."
        )
    mar_within_class_signal = (
        (mar_results["mann_whitney"]["p_value"] < ALPHA)
        & mar_results["mann_whitney"]["p_value"].notna()
    ).any()

    # --- (c) MNAR subset ---
    mnar_df = synth[synth["_synthetic_group"] == "mnar"].drop(columns=["_synthetic_group"])
    mnar_df = build_missingness_indicator(mnar_df)
    mnar_results = run_diagnostic_battery(mnar_df)
    mnar_verdict = classify_mechanism(mnar_results)
    print("\n[MNAR subset] chi2_p =", mnar_results["chi2_p"])
    print("[MNAR subset] verdict snippet:", mnar_verdict[:80])
    mnar_within_class_signal = (
        (mnar_results["mann_whitney"]["p_value"] < ALPHA)
        & mnar_results["mann_whitney"]["p_value"].notna()
    ).any()

    # --- Critical check: MAR-on-class and MNAR must be INDISTINGUISHABLE ---
    # Both should show: no within-class q1/q2 signal (since in this construction,
    # true_q3/q4 are independent of q1/q2 in BOTH mar_class and mnar groups),
    # by design. If the battery somehow finds a within-class signal in mnar but
    # not mar_class (or vice versa) in a way that would let us *tell them apart*,
    # that means the test battery has accidentally gained MNAR-detection power
    # it should not have -- which is a self-test design bug, not a discovery.
    if mar_within_class_signal != mnar_within_class_signal:
        failures.append(
            "CRITICAL: MAR-on-class and MNAR subsets produced DIFFERENT "
            "within-class Mann-Whitney signal outcomes "
            f"(mar_class={mar_within_class_signal}, mnar={mnar_within_class_signal}). "
            "This diagnostic battery is supposed to be UNABLE to distinguish "
            "MAR-on-class from MNAR using only observed covariates. A "
            "difference here indicates a flaw in the self-test's synthetic "
            "construction (e.g., true_q3 leaked correlation with q_1/q_2), "
            "NOT a genuine discovery that the battery can detect MNAR. "
            "Halting -- fix synthetic construction before proceeding."
        )

    # Report both verdict texts explicitly note the same limitation language
    mar_notes_indistinguishable = "indistinguishable" in mar_verdict.lower() or "cannot" in mar_verdict.lower()
    if class_dependent_check := (not np.isnan(mar_results["chi2_p"]) and mar_results["chi2_p"] < ALPHA):
        if not mar_notes_indistinguishable:
            failures.append(
                "MAR-on-class verdict text does not explicitly acknowledge "
                "indistinguishability from MNAR. classify_mechanism() must "
                "always state this limitation when class-dependence is found "
                "without within-class signal."
            )

    print("\n" + "=" * 70)
    if failures:
        print("SELF-TEST FAILED:")
        for f in failures:
            print(" -", f)
        sys.exit(
            "\nFATAL: self-test failed. Halting before real-data run. "
            "Fix diagnostic logic or synthetic construction -- do not proceed."
        )
    else:
        print("SELF-TEST PASSED.")
        print("Confirmed: MCAR correctly not flagged as class-dependent.")
        print("Confirmed: MAR-on-class correctly flagged as class-dependent.")
        print("Confirmed: MAR-on-class and MNAR are statistically indistinguishable")
        print("           in this battery, as expected -- the battery cannot claim")
        print("           to detect MNAR, and does not claim to.")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Real-data pass
# ---------------------------------------------------------------------------

def run_real_data_pass() -> None:
    print("=" * 70)
    print("REAL-DATA PASS: variant_layer_features_v2.csv")
    print("=" * 70)

    if not os.path.exists(REAL_DATA_PATH):
        sys.exit(
            f"FATAL: real data file not found at '{REAL_DATA_PATH}'. "
            f"Expected in working directory. Halting -- not proceeding on "
            f"assumed/guessed data."
        )

    df = pd.read_csv(REAL_DATA_PATH)
    validate_schema(df, REAL_DATA_PATH)

    # is_canonical_source confirmed (2026-08-17 direct inspection) as native
    # bool dtype, not the string 'True'/'False' RESEARCH_LOG previously
    # described. Verify dtype directly rather than assuming.
    if df["is_canonical_source"].dtype != bool:
        sys.exit(
            f"FATAL: is_canonical_source has dtype "
            f"{df['is_canonical_source'].dtype}, expected native bool. "
            f"Schema has changed again since 2026-08-17 verification -- "
            f"halting rather than guessing how to coerce."
        )

    # function_class: five values observed in verified schema. NaN and
    # 'intermediate'/'VUS' are expected here, not anomalies -- report their
    # counts but do not treat as a schema violation.
    observed_classes = set(df["function_class"].dropna().unique())
    unexpected_classes = observed_classes - {"benign", "deleterious", "intermediate", "VUS"}
    if unexpected_classes:
        sys.exit(
            f"FATAL: function_class contains values not seen in the "
            f"2026-08-17 schema verification: {unexpected_classes}. "
            f"Halting -- update REQUIRED_COLUMNS/expectations deliberately, "
            f"do not silently include unknown categories in the diagnostic."
        )

    n_unassigned = int(df["function_class"].isna().sum())
    class_counts = df["function_class"].value_counts(dropna=False)
    print(f"\nFull function_class breakdown (informational, not all tested):")
    print(class_counts.to_string())
    print(f"({n_unassigned} rows have no function_class assignment and are "
          f"excluded from the primary chi-square/Mann-Whitney tests below, "
          f"which concern the pre-registered benign-vs-deleterious comparison.)")

    df = build_missingness_indicator(df)

    # Cross-check M against the independent n_missing_transitions column.
    # M=1 (q_3 and q_4 both missing) should correspond to
    # n_missing_transitions >= 2 for every row; any row where M=1 but
    # n_missing_transitions < 2 contradicts the independent count and is a
    # named-cause event, not something to silently ignore.
    cross_check_violation = df[(df["M"] == 1) & (df["n_missing_transitions"] < 2)]
    if len(cross_check_violation) > 0:
        sys.exit(
            f"FATAL: {len(cross_check_violation)} row(s) have M=1 (q_3/q_4 "
            f"jointly missing) but n_missing_transitions < 2, contradicting "
            f"the independent cross-check column. Sample variant_ids: "
            f"{cross_check_violation['variant_id'].head(10).tolist() if 'variant_id' in df.columns else cross_check_violation.index[:10].tolist()}. "
            f"Halting -- named-cause investigation required before proceeding."
        )
    print(f"Cross-check passed: M indicator consistent with n_missing_transitions "
          f"for all {len(df)} rows.")

    # Restrict the primary diagnostic battery to the pre-registered comparison:
    # benign vs. deleterious. Full breakdown above is informational context.
    primary_df = df[df["function_class"].isin(PRIMARY_CLASSES)].copy()
    print(f"\nRunning primary diagnostic battery on {len(primary_df)} rows "
          f"(function_class in {PRIMARY_CLASSES}).")

    results = run_diagnostic_battery(primary_df)
    verdict = classify_mechanism(results)

    # --- Write CSV output ---
    per_class = results["per_class_rates"].reset_index().rename(
        columns={"sum": "n_missing", "count": "n_total", "rate": "missingness_rate"}
    )
    mw = results["mann_whitney"]

    # Combine into one CSV: per-class rates block + mann-whitney block,
    # written as two clearly-labeled sections in a single file per the
    # "combine data updated together into single outputs" preference where
    # reasonable; here kept as one CSV with a 'block' column for clarity.
    per_class["block"] = "per_class_missingness_rate"
    mw["block"] = "mann_whitney_within_class"
    combined = pd.concat([per_class, mw], axis=0, ignore_index=True, sort=False)
    combined.to_csv(OUTPUT_CSV, index=False)

    # --- Write report ---
    xor_note = "None detected (joint-missingness assumption holds)."
    chi2_line = (
        f"chi2 = {results['chi2_stat']:.4f}, dof = {results['chi2_dof']}, "
        f"p = {results['chi2_p']:.6f}"
        if not np.isnan(results["chi2_p"])
        else "chi2 test not computable (degenerate contingency table)"
    )

    mw_lines = []
    for _, row in mw.iterrows():
        if pd.isna(row["p_value"]):
            mw_lines.append(
                f"- {row['function_class']} / {row['feature']}: {row['note']}"
            )
        else:
            note_suffix = f" [{row['note']}]" if row["note"] else ""
            mw_lines.append(
                f"- {row['function_class']} / {row['feature']} "
                f"(nunique={row['feature_nunique']}): "
                f"U = {row['u_stat']:.2f}, p = {row['p_value']:.6f}, "
                f"median(missing group) = {row['median_missing_group']:.4f}, "
                f"median(observed group) = {row['median_observed_group']:.4f}"
                f"{note_suffix}"
            )

    crosstab_lines = []
    for (feat, cls), ct in results.get("discrete_crosstabs", {}).items():
        crosstab_lines.append(f"\n**{feat} level distribution, {cls} class "
                               f"(column-normalized: fraction of each group at each level)**\n")
        crosstab_lines.append(ct.to_string())
        crosstab_lines.append("")
    crosstab_block = "\n".join(crosstab_lines) if crosstab_lines else "(no low-cardinality features to break down)"

    report = f"""# Missingness Mechanism Report — Day 50

{verdict}

## Method

Diagnostic battery applied to `variant_layer_features_v2.csv`, restricted to
rows with function_class in {PRIMARY_CLASSES} (the pre-registered comparison):
1. Joint-missingness indicator M (q_3 and q_4 missing together); XOR cases
   would halt the script -- {xor_note}
2. Chi-square test of independence: M ~ function_class
3. Within-class Mann-Whitney U on q_1 and q_2 (missing-group vs. observed-group),
   as a proxy for whether dropout tracks severity among fully-observed covariates

This battery can detect class-dependence and within-class-observed-covariate
dependence. It CANNOT distinguish MAR-on-class from MNAR driven purely by the
unobserved q_3/q_4 value itself -- that distinction is not testable from this
data and no claim is made otherwise (confirmed in self-test).

## Full function_class breakdown (informational)

{class_counts.to_string()}

{n_unassigned} rows have no function_class assignment (excluded from tests
below). 'intermediate' and 'VUS' rows are also excluded -- this diagnostic
concerns the specific benign-vs-deleterious asymmetry named in the Day 49
open-items tracker, not the full dataset.

## Per-class missingness rates (benign vs. deleterious only)

{per_class[['function_class','n_missing','n_total','missingness_rate']].to_string(index=False)}

Note: rates measured here (see table above) are the exact figures for this
run; the "70% vs 16%" figure in the Day 50 forward note was an approximate
prior reference and is superseded by these measured values.

## Chi-square test (M ~ function_class)

{chi2_line}

## Within-class Mann-Whitney U (q_1, q_2: missing-group vs. observed-group)

{chr(10).join(mw_lines)}

**Caveat on q_1/q_2 as severity proxies:** q_1 is a constant across all rows
(nunique=1) and carries no information -- its non-result is not evidence of
"no severity signal," it is simply an uninformative feature and should not be
weighted in the verdict above. q_2 has only 4 discrete levels (0.02, 0.03,
0.30, 0.95), not a continuous distribution -- the significant p-value
reflects a difference in which discrete level rows fall on between the
missing-group and observed-group, not a smooth severity gradient. See the
discrete-level breakdown below before treating this as confirmed
severity-linked dropout.

## Discrete-level breakdown (q_2)
{crosstab_block}

## Relation to pre-registration

See `missingness_mechanism_prereg_v1.md` (Block 1) for the prediction made
before this diagnostic was run. [Cross-check against that document manually
before finalizing Block 3 onward -- this script does not read the prereg file.]

---
Generated: {datetime.datetime.now().isoformat()}
Self-test status: PASSED (see console log / commit history for this run)
"""

    with open(OUTPUT_REPORT, "w") as f:
        f.write(report)

    print(f"\nWrote {OUTPUT_CSV}")
    print(f"Wrote {OUTPUT_REPORT}")
    print("\nVerdict (first line):")
    print(verdict.split(".")[0] + ".")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_self_test()
    run_real_data_pass()