DISPOSITION: SOURCE_UNRECOVERABLE

# p=0.511 Source Reconciliation — Disposition

_Generated 2026-08-13T12:15:18 by find_p511_source_v1.py_

## Disposition
**SOURCE_UNRECOVERABLE**

## Summary
```
{'n_filesystem_hits': 0, 'n_git_history_hits': 0, 'n_orphan_duplicates': 0, 'git_search_complete': True}
```

## Closure
Search was exhaustive: current files in both project roots (filesystem grep), full git history including deleted files (pickaxe search, `-S` across `--all`) in both repos, and orphan-duplicate check under the Downloads root all returned no match for "0.511" in any form searched.

**Closed as: unresolved due to execution problem (source script never committed or already garbage-collected outside git's reflog window), not unresolved due to genuine ambiguity.** The p=0.511 figure in `sign_convention_audit_v1.md` stands as reported, but the exact test statistic behind it cannot be independently reconstructed from any recoverable artifact. Both Mann-Whitney U and Welch's t-test are reported side-by-side going forward (as `recompute_dmu_tetramer_subset.py` already does) so this ambiguity cannot recur.