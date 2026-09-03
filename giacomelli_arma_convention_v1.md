# Giacomelli Arm-A Sign Convention — v1

Giacomelli arm-a sign convention is confirmed: **low = damaging, high = benign**, matching arm-c and opposite arm-b's confirmed inverted convention. `[UNRESOLVED — Day48v2]` is closed as of this document.

## Method note (deviation from Day 50, stated plainly)

Day 50 closed arm-b using a Pearson correlation (ρ=0.3126, p=7.5×10⁻⁹⁴, q_3 vs. raw_score). No document in the current working set reruns that identical procedure for arm-a. What closes arm-a here is the `arm_mapping_sign_convention_audit_v1.md` (Day 41) anchor test instead: nonsense/truncating variants (unambiguously LOF by construction) vs. synonymous variants (unambiguously benign by construction), compared directly on raw score. This is a different statistic than a correlation coefficient, and I'm not reporting a ρ for arm-a against a known-pathogenic set because no such number exists in the source document — doing so would be fabrication. What does exist:

- **Anchor test (arm-a specific, n=413 nonsense / n=394 synonymous, out of 8,258 valid `68-a-1` scores):** nonsense mean = −0.414, median = −0.264; synonymous mean = +0.062, median = +0.050. Nonsense (damaging-by-construction) scores lower than synonymous (benign-by-construction) scores → **low = damaging, high = benign**.
- **Cross-arm correlations that do exist and involve arm-a:** ρ(a,b) = +0.540, ρ(a,c) = −0.575 (n=8,258 shared variants). The positive a↔b and negative a↔c correlations are consistent with arm-b running on the opposite sign convention from arm-a and arm-c — which is the same conclusion the anchor test reaches independently.

Both lines of evidence agree, from the same source document, so I'm treating this as closed rather than partially closed. But the exact-ρ-against-known-pathogenic-calls form of evidence specified in the Path B instructions doesn't exist for arm-a and I'm not generating it here.

## Resolved convention table (all three arms, for completeness)

| Arm | Condition | Direction | Evidence |
|---|---|---|---|
| `68-a-1` | WT background + nutlin-3 | low = damaging, high = benign | nonsense/synonymous anchor |
| `68-b-1` | NULL background + nutlin-3 | **high = damaging, low = benign (inverted)** | nonsense/synonymous anchor + Day 50 ρ=0.3126 |
| `68-c-1` | NULL background + etoposide | low = damaging, high = benign | nonsense/synonymous anchor |

## Status

`[UNRESOLVED — Day48v2]` — **CLOSED**. Arm-a follows the same convention as arm-c (low = damaging, high = benign), opposite arm-b.

---

## Flag surfaced while closing this — not itself part of Day48v2, do not conflate

The same Day 41 audit that closes arm-a also diagnoses a separate, more consequential bug: `assign_function_class()` in `run_pipeline.py` applies `DELETERIOUS_Z=-1.0` / `BENIGN_Z=0.0` under the **`-a`/`-c` direction** (low=deleterious) to **arm-b scores**, even though arm-b is the sole canonical source (`68-b` → `canonical=True`) and arm-b runs on the *opposite* direction. Concretely: nonsense variants in arm-b (median score = +1.114) clear `BENIGN_Z=0.0` and are labeled `"benign"`. The audit names this as the direct, upstream explanation for the Day 40 TP53 D(μ) FAIL — the ground-truth labels feeding the deleterious/benign comparison are partly backwards before T4 ever runs.

This bug is diagnosed at the file/line level in the audit but explicitly **not fixed** there, per diagnostic-before-correction. I'm not touching `run_pipeline.py` in this session either, for the same reason — and because that's a fix, not the arm-a closure task this document was scoped to do.

**Why this matters for Day 65 planning specifically:** `brca1_t1t4_design_v1.md`'s T4 section says Findlay's function score "should ease direct reuse of whatever T4 term-construction logic was locked for TP53." That reuse target — `assign_function_class()` — is the exact function this audit shows is mislabeling a meaningful subset of canonical TP53 ground truth. Closing arm-a today satisfies the letter of `[UNRESOLVED — Day48v2]`, but it doesn't make the TP53 T4 labeling logic sound to reuse. Recommend this bug get its own diagnostic-before-correction cycle (a separate session, per the same rule) before Day 65 treats BRCA1 as unblocked on the strength of arm-a closing alone.
