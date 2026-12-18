# Current study aggregate evidence

- `test_metrics.csv`: 48 independently verified model/style results. `cer`/`wer` are **fractions**, not percentages. Seed 42 is primary, 43 replication.
- `style_means.csv`: 24 within-seed equal-weight means of the two corpus rates.
- `two_seed_means.csv`: descriptive per-style means over target seeds, not pooled edits, ensembles or confidence intervals.
- `development_two_seeds.csv`: development ledger; columns explicitly marked percent.
- `checkpoint_inventory.csv`: selected steps and experiment-recorded model/config hashes, no private paths.
- `metric_audit.csv`: recomputed aggregates for all 48 prediction files; no prediction text.
- `bootstrap_s42.csv`: pointwise paired group-bootstrap differences/intervals in percentage points. The fraction below zero is a bootstrap diagnostic, not a p-value.
- `row54_recurrence_counts.csv`: numeric recurrence diagnostics, with full reference/prediction text removed.
- `provenance.json`: source summary hashes and audit scope.

Scores and full errors are retained, including repetition. No outlier-adjusted ranking is provided. See [findings](../../docs/FINDINGS.md), [protocol](../protocol.json), and [commands](../../RUN_COMMANDS.md). Existing root `results/` tone/vowel artifacts are historical and outside the present paper.
