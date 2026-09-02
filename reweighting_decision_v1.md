# Reweighting Decision — Day 47, Block 3

## Schema actually found (not assumed)
- function_class column: `function_class`
- gene/source split column: `gene`
- transition columns detected: {'T1': 'q_1', 'T2': 'q_2', 'T3': 'q_3', 'T4': 'q_4'}


## Pooled non-missing counts (TP53 + BRCA1 combined)
class       benign  deleterious  intermediate
transition                                   
T1            5377         2394          4380
T2            5084         2133          3844
T3            2080         1869          2760
T4            2080         1869          2760

## Per-transition verdict (floor = 30 per class, T1 excluded regardless per locked degenerate-constant finding)
- T1: min class count = 2394 -> **EXCLUDED_DEGENERATE_CONSTANT**
- T2: min class count = 2133 -> **REWEIGHT_ATTEMPTABLE**
- T3: min class count = 1869 -> **REWEIGHT_ATTEMPTABLE**
- T4: min class count = 1869 -> **REWEIGHT_ATTEMPTABLE**

## Overall decision
Transition(s) T2, T3, T4 clear the floor and are attemptable for logistic-regression reweighting -> proceed to Block 4 Branch A.

## Caveat
This script auto-detected column names rather than assuming them, per the
schema-from-actual-files rule. If the detected columns above don't match
what you expect from the real pipeline, stop and correct the schema
assumptions before trusting this verdict -- do not silently proceed.
