"""
Day 44 Block 3, Step 1 -- post-fix synthetic sanity gate.

Tests aggregate_distance() and s_i() from run_pipeline.py directly, using
their CONFIRMED signatures (read from the actual file, not memory):

    s_i(q, o_max=O_MAX) -> float | nan
    aggregate_distance(row) -> (distance_score, n_missing, policy_action)
        row must support row[c] for c in Q_COLS = ["q_1","q_2","q_3","q_4"]

compute_burial() and compute_proximity() are deliberately NOT tested here:
they consume CA-coordinate dicts from structural files upstream of q_3/q_4,
not the D(mu) aggregation/missing-value policy this gate checks.

This must pass before any real-data scoring (Block 4) runs, per standing
rule: synthetic self-test before real data, every time.
"""

import importlib.util
import math
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RUN_PIPELINE_PATH = DATA_DIR / "run_pipeline.py"


def _load_run_pipeline():
    spec = importlib.util.spec_from_file_location("run_pipeline", RUN_PIPELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rp = _load_run_pipeline()


def make_row(q1, q2, q3, q4):
    return {"q_1": q1, "q_2": q2, "q_3": q3, "q_4": q4}


def test_deleterious_synthetic_variants_produce_longer_dmu():
    # High q (close to 1.0) across all four transitions -- maximal information
    # loss at every layer, i.e. maximally deleterious by construction.
    deleterious_rows = [
        make_row(0.95, 0.90, 0.92, 0.88),
        make_row(1.00, 0.85, 0.80, 0.90),
        make_row(0.88, 0.95, 0.91, 0.93),
    ]
    scores = []
    for row in deleterious_rows:
        dist, n_missing, action = rp.aggregate_distance(row)
        assert action == "complete", f"expected complete, got {action}"
        assert n_missing == 0
        scores.append(dist)

    benign_rows = [
        make_row(0.02, 0.01, 0.03, 0.02),
        make_row(0.00, 0.05, 0.01, 0.00),
        make_row(0.04, 0.02, 0.02, 0.03),
    ]
    benign_scores = []
    for row in benign_rows:
        dist, n_missing, action = rp.aggregate_distance(row)
        assert action == "complete"
        assert n_missing == 0
        benign_scores.append(dist)

    mean_del = sum(scores) / len(scores)
    mean_ben = sum(benign_scores) / len(benign_scores)
    assert mean_del > mean_ben, (
        f"SIGN CONVENTION FAIL: deleterious mean D(mu)={mean_del:.4f} "
        f"not > benign mean D(mu)={mean_ben:.4f}"
    )
    print(f"  deleterious mean D(mu) = {mean_del:.4f}")
    print(f"  benign mean D(mu)      = {mean_ben:.4f}")
    print("  PASS: deleterious > benign")


def test_two_missing_transitions_flags_undefined():
    row = make_row(0.5, 0.5, float("nan"), float("nan"))
    dist, n_missing, action = rp.aggregate_distance(row)
    assert n_missing == 2, f"expected n_missing=2, got {n_missing}"
    assert action == "flag_undefined", f"expected flag_undefined, got {action}"
    assert math.isnan(dist), f"expected nan distance_score, got {dist}"
    print(f"  PASS: 2 missing -> flag_undefined, distance_score=nan")


def test_one_missing_transition_renormalizes():
    q1, q2, q3 = 0.5, 0.3, 0.6
    row = make_row(q1, q2, q3, float("nan"))
    dist, n_missing, action = rp.aggregate_distance(row)
    assert n_missing == 1, f"expected n_missing=1, got {n_missing}"
    assert action == "renormalize", f"expected renormalize, got {action}"

    # Hand-computed expected value using the SAME s_i() the pipeline uses.
    s1, s2, s3 = rp.s_i(q1), rp.s_i(q2), rp.s_i(q3)
    avg = (s1 + s2 + s3) / 3
    expected = avg * len(rp.Q_COLS)
    assert math.isclose(dist, expected, rel_tol=1e-9), (
        f"renormalize math mismatch: got {dist}, expected {expected}"
    )
    print(f"  PASS: 1 missing -> renormalize, distance_score={dist:.4f} "
          f"(expected {expected:.4f})")


def test_zero_missing_sums_all_four():
    q1, q2, q3, q4 = 0.4, 0.2, 0.7, 0.5
    row = make_row(q1, q2, q3, q4)
    dist, n_missing, action = rp.aggregate_distance(row)
    assert n_missing == 0
    assert action == "complete"
    expected = sum(rp.s_i(q) for q in (q1, q2, q3, q4))
    assert math.isclose(dist, expected, rel_tol=1e-9), (
        f"complete-case math mismatch: got {dist}, expected {expected}"
    )
    print(f"  PASS: 0 missing -> complete, distance_score={dist:.4f} "
          f"(expected {expected:.4f})")


if __name__ == "__main__":
    tests = [
        test_deleterious_synthetic_variants_produce_longer_dmu,
        test_two_missing_transitions_flags_undefined,
        test_one_missing_transition_renormalizes,
        test_zero_missing_sums_all_four,
    ]
    for t in tests:
        print(f"\n{t.__name__}")
        t()
    print("\nALL SYNTHETIC SANITY TESTS PASSED.")