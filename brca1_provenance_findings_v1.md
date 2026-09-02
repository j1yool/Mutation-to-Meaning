VERDICT: INDETERMINATE

# BRCA1 Data Provenance Findings — Day 46, Block 1

_Generated 2026-08-13T11:51:48 by brca1_provenance_check_v1.py_

## Verdict
**INDETERMINATE**

## Reasoning (in order of the five checks)
- Schema match: PASS — missing=[], extra=[]
- Policy compliance (reweighting_protocol_v1.md rules): PASS — violations=[]
- Source provenance (source_file/is_canonical_source/condition): PASS — source_file_values=['BRCA1_97'], condition_values=['SGE_function_and_RNA']
- Git log check: status=UNAVAILABLE, pass=None
- RESEARCH_LOG.md grep: status=UNAVAILABLE, pass=None
- VERDICT BASIS: offline checks pass, but external checks (git/log) were UNAVAILABLE in this run environment. Re-run this script with --repo-dir and --research-log pointed at the real Downloads paths on the actual machine to resolve fully.

## Raw check results

### 1. File mtimes (informational)
```
{'check': 'file_mtimes', 'pass': None, 'status': 'RAN', 'distance_scores_mtime': '2026-08-10T18:16:43.627323', 'layer_features_mtime': '2026-08-10T18:16:32.440109', 'note': 'Compare by hand against 2026-XX-XX (Day 44 TP53 VUS merge) — this check is informational only in a sandboxed run; timestamps here reflect upload/copy time, not original creation time, unless run directly against the untouched Downloads folder.'}
```

### 2. Git log
```
{'check': 'git_log', 'pass': None, 'status': 'UNAVAILABLE', 'reason': 'repo_dir not provided or does not exist'}
```

### 3. Schema match
```
{'check': 'schema_match', 'pass': True, 'missing_columns': [], 'extra_columns': [], 'actual_columns': ['variant_id', 'gene', 'condition', 'is_canonical_source', 'source_file', 'consequence', 'position', 'raw_score', 'q_1', 'q_2', 'q_3', 'q_4', 'function_class', 'n_missing_transitions']}
```

### 4. Policy compliance (reweighting_protocol_v1.md)
```
{'check': 'policy_compliance', 'pass': True, 'n_rows': 3893, 'violations': [], 'policy_action_counts': {'complete': 2600, 'flag_undefined': 1293}, 'function_class_counts_complete': {'intermediate': 1153, 'benign': 798, 'deleterious': 649}, 'suspicious_zero_scores_in_complete': 0}
```

### 4b. Source provenance
```
{'check': 'source_provenance', 'pass': True, 'n_rows': 3893, 'source_file_values': ['BRCA1_97'], 'condition_values': ['SGE_function_and_RNA'], 'is_canonical_source_values': [True]}
```

### 5. RESEARCH_LOG.md grep
```
{'check': 'research_log_grep', 'pass': None, 'status': 'UNAVAILABLE', 'reason': 'RESEARCH_LOG.md not found'}
```

## What would resolve this further, if INDETERMINATE
- Re-run with `--repo-dir` pointed at the real `mutation-to-meaning-distance` checkout and `--research-log` pointed at the real `RESEARCH_LOG.md` if either was unavailable in this run.
- If git history and the log are both genuinely silent, check for a dated output-directory naming convention or a shell history file that might show when `run_pipeline.py` was last invoked with BRCA1 inputs.
