# Pre-Registration Protocol Specification (`protocol.seedcheck.json`)

## Why Lock Before Running?
Post-hoc seed shopping turns noise into fake breakthroughs: run ten seeds, keep the three that worked, drop the two that diverged with `NaN`, or switch the headline metric from `val_loss` to `f1`. Seed of Doubt blocks this by sealing the exact evaluation contract before execution.

## Canonical SHA-256 `protocol_hash`
`seedcheck plan` hashes a canonical JSON object (sorted keys, compact separators) over these locked fields:

- `schema_version` (`"1.0"`)
- `protocol_id` and `name`
- `seeds` (unique integer list, e.g. `[42, 101, 202, 303, 404]`)
- `metric` and `direction` (`"higher"` or `"lower"`)
- `baseline_cmd` and `candidate_cmd`
- `fixed_split` (`true` / `false`)
- `max_runs` and `timeout_sec`
- `failure_policy` (`"record_and_continue"`, `"abort_on_crash"`, or `"fail_comparison"`)
- `lucky_seed` (anchor seed checked for rank-flip mirages, default `42`)

## Tamper & Amendment Detection (`PROTOCOL_AMENDED`)
Every `seedcheck run` and `seedcheck compare --protocol ...` call verifies:

1. **Hash Match**: Recomputes SHA-256 over the canonical fields and compares with stored `protocol_hash`. Any manual edit to `seeds`, `metric`, `direction`, `commands`, or `max_runs` triggers `PROTOCOL_AMENDED` (`FAIL`).
2. **CLI Override Guard**: Passing `--seeds`, `--metric`, `--direction`, `--baseline-cmd`, or `--candidate-cmd` that conflicts with a sealed `--protocol` triggers `PROTOCOL_AMENDED`.
3. **Seed Completeness**: In `compare --protocol ...`, missing pre-registered seeds or unscheduled extra seeds in the runs ledger trigger `PROTOCOL_AMENDED`.

## Five-State Taxonomy & Trial Outcomes
- **Audit Taxonomy**: `PASS`, `FAIL`, `WARNING`, `NOT_RUN`, `UNKNOWN`.
- **Per-Seed Outcomes**: `OK`, `FAILED_NONZERO`, `TIMEOUT`, `NAN_METRIC`, `MISSING_METRIC`. Crashed or non-finite runs are never omitted from denominator counts or reports.
