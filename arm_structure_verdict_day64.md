# Arm Structure Verdict — Day 64

Giacomelli arm-a sign convention remains unresolved: Day 63 did not address it. The `[UNRESOLVED — Day48v2]` flag stands open.

## Basis for this verdict

The Day 63 M2M entry is a retrospective (Days 1–63), written after a logging lapse, not a real-time log. Its only sign-convention content is a **restatement** of the Day 50 arm-b result:

> "Giacomelli arm-b sign convention confirmed clean (positive_is_damaging, ρ = 0.3126, p = 7.5×10⁻⁹⁴ for q_3 vs. raw_score); arm b (TP53_68b) locked as the sole canonical TP53 source, arms a/c excluded as non-canonical."

This restates Day 50's arm-b figures verbatim (ρ, p, direction convention) and adds a scoping decision — arm-b is canonical, arm-a and arm-c are excluded from downstream use. It does not report a ρ value, a direction convention, or a dataset slice for arm-a. "Excluded as non-canonical" is a decision about which arm the pipeline draws on; it is not a claim about what arm-a's sign means.

No other content in the Day 63 entry touches arm-a. The window's actual work — q_2 degeneracy/q_2_v2, Day 47 weight locking, BRCA1 sign-convention PASS, Day 45 VUS NOT CONFIRMED verdict, Day 59–62 VUS rescoring, Day 61 t2proxy-gap lock — is K562-adjacent, BRCA1-adjacent, and VUS-rescoring content. This matches the second branch named in today's gating question: the M2M block was pre-empted and never reached arm-a.

## What "resolved with Day-50 rigor" would require, and is still missing

- An arm-a-specific ρ (or equivalent statistic) against a named variable pair, analogous to "ρ=0.3126 for q_3 vs. raw_score."
- An explicit direction convention for arm-a (e.g., confirmation of whether arm-a is `positive_is_damaging` like arm-b, or inverted, or structurally different given arm-a's distinct assay background).
- An explicit dataset slice identifier for arm-a, analogous to `TP53_68b`.

None of these exist in the record reviewed for this verdict.

## Status

`[UNRESOLVED — Day48v2]` — OPEN. Not closed by Day 63. No new information changes this as of Day 64.
