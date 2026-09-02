"""
test_function_class_fix.py

Synthetic self-test for the corrected assign_function_class() direction fix
(Day 43, per sign_convention_root_cause_v1.md and
giacomelli_arm_mapping_audit_v1.md Section 4).

MUST PASS before assign_function_class() is used on real TP53 data.
Per project rule: no fix before confirmed cause, and no real-data run
before its synthetic self-test passes.

Root cause (giacomelli_arm_mapping_audit_v1.md Section 1.4, Section 4):
  - condition == 'nutlin3_plus_WTp53' (arm 68-a): low raw_score = damaging,
    high raw_score = benign.
  - condition == 'etoposide'          (arm 68-c): same direction as 68-a.
  - condition == 'nutlin3_null_bg'    (arm 68-b, the CANONICAL arm):
    INVERTED -- high raw_score = damaging, low raw_score = benign.

assign_function_class() was applying the 68-a/68-c-style direction
(DELETERIOUS_Z=-1.0 on the low end, BENIGN_Z=0.0 on the high end) to all
three arms uniformly, including the canonical 68-b arm, which silently
swapped deleterious/benign labels for 68-b-sourced rows.

Fix under test: a per-condition direction multiplier is applied to
raw_score BEFORE the existing (unchanged) DELETERIOUS_Z / BENIGN_Z
thresholds are evaluated. Only the canonical 68-b condition gets
direction = -1; the other two arms are unchanged (direction = 1) and
must still classify exactly as they did pre-fix.

This file hardcodes the synthetic dataset and the expected labels as
literal values (not generated), so they can be eyeballed against the
audit doc's stated direction before the test itself is trusted.
"""

import importlib.util
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Import assign_function_class() from the live run_pipeline.py via
# spec_from_file_location (the established import pattern for this project
# under PowerShell -- NOT sys.path manipulation).
# ---------------------------------------------------------------------------

PIPELINE_PATH = Path(__file__).resolve().parent.parent / "run_pipeline.py"

def _load_pipeline_module():
    if not PIPELINE_PATH.exists():
        print(f"FAIL: run_pipeline.py not found at {PIPELINE_PATH}")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("run_pipeline", PIPELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic dataset: 9 rows, 3 per condition, spanning deleterious /
# intermediate / benign under EACH condition's own (correct) direction.
#
# Threshold constants under test (confirmed live in run_pipeline.py,
# Section 2 of giacomelli_arm_mapping_audit_v1.md):
#     DELETERIOUS_Z = -1.0
#     BENIGN_Z      =  0.0
#
# For 'nutlin3_plus_WTp53' and 'etoposide' (direction = +1, unchanged):
#     raw_score <= -1.0            -> deleterious
#     -1.0 < raw_score < 0.0       -> intermediate
#     raw_score >= 0.0             -> benign
#
# For 'nutlin3_null_bg' (direction = -1, THE FIX):
#     adjusted = raw_score * -1
#     raw_score >=  1.0  (adjusted <= -1.0)  -> deleterious
#     -1.0 < adjusted < 0.0 i.e. 0.0 < raw_score < 1.0 -> intermediate
#     raw_score <=  0.0  (adjusted >= 0.0)   -> benign
# ---------------------------------------------------------------------------

# (condition, raw_score, expected_function_class)
SYNTHETIC_ROWS = [
    # --- nutlin3_plus_WTp53 (68-a): direction unchanged, low=del/high=benign ---
    ("nutlin3_plus_WTp53", -3.000, "deleterious"),   # well below -1.0
    ("nutlin3_plus_WTp53", -0.500, "intermediate"),  # between -1.0 and 0.0
    ("nutlin3_plus_WTp53",  2.844, "benign"),        # observed arm max, Section 1.3

    # --- etoposide (68-c): direction unchanged, low=del/high=benign ---
    ("etoposide", -3.944, "deleterious"),            # observed arm min, Section 1.3
    ("etoposide", -0.700, "intermediate"),
    ("etoposide",  2.533, "benign"),                 # observed arm max, Section 1.3

    # --- nutlin3_null_bg (68-b, CANONICAL): direction INVERTED, high=del/low=benign ---
    ("nutlin3_null_bg",  1.114, "deleterious"),       # nonsense-variant median score, Section 1.4
    ("nutlin3_null_bg",  0.500, "intermediate"),      # 0.0 < raw < 1.0 -> intermediate under fix
    ("nutlin3_null_bg", -0.254, "benign"),            # synonymous-variant median score, Section 1.4
]


def run_test():
    module = _load_pipeline_module()

    if not hasattr(module, "assign_function_class"):
        print("FAIL: run_pipeline.py has no assign_function_class() -- "
              "cannot test a function that does not exist yet.")
        sys.exit(1)

    failures = []
    for condition, raw_score, expected in SYNTHETIC_ROWS:
        try:
            actual = module.assign_function_class(raw_score, condition)
        except TypeError as e:
            print("FAIL: assign_function_class() rejected (raw_score, condition) "
                  f"call signature -- fix not yet wired to accept condition. ({e})")
            sys.exit(1)

        status = "OK" if actual == expected else "MISMATCH"
        print(f"  [{status}] condition={condition!r:22} raw_score={raw_score:>7.3f}  "
              f"expected={expected:12}  actual={actual}")
        if actual != expected:
            failures.append((condition, raw_score, expected, actual))

    print()
    if failures:
        print(f"FAIL: {len(failures)}/{len(SYNTHETIC_ROWS)} synthetic labels did not "
              f"match corrected direction.")
        for condition, raw_score, expected, actual in failures:
            print(f"  - condition={condition}, raw_score={raw_score}: "
                  f"expected {expected}, got {actual}")
        sys.exit(1)
    else:
        print(f"PASS: all {len(SYNTHETIC_ROWS)} synthetic labels match corrected direction")
        sys.exit(0)


if __name__ == "__main__":
    run_test()