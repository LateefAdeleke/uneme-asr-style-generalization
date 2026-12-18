# Current validation and analysis commands

Run from this repository root. No training or model download is needed for aggregate validation.

```bash
python -m unittest discover -s tests -v
python study/tools/validate_results.py
```

## Independent prediction verification (authorized private files required)

Use the original evaluator's output directory, containing `summary.json`, `balanced_summary.json`, `frozen_protocol.json`, and all 24 `*_metrics.json`/`*_predictions.jsonl` pairs. These files are **not** in this public repository.

```bash
python study/tools/audit_predictions.py --results-dir /private/seed42 --seed 42 --output /private/audit42
python study/tools/audit_predictions.py --results-dir /private/seed43 --seed 43 --primary-dir /private/seed42 --output /private/audit43
```

The audit recomputes corpus edit ratios, checks all references/row indices, reproduces the style means, and writes aggregate repetition counts without copying prediction text into its report. Official inputs are hashed and never modified. Detector flags require inspection; no acoustic cause or outlier-adjusted ranking is inferred.

## Primary paired group bootstrap

To regenerate the two public SVG figures from aggregate CSVs only:

```bash
python -m pip install -r requirements-analysis.txt
python study/tools/plot_results.py
```

The test matrix shows both seeds separately. The stability figure compares development and test CER for mixed training; it does not treat the different partitions as paired utterances.

```bash
python -m pip install -r requirements-analysis.txt
python study/tools/paired_bootstrap.py --results-dir /private/seed42 --manifests-dir /private/style_controlled --output /private/bootstrap
```

This repeats the published two shortlisted mixed-model comparisons with 20,000 draws and RNG seed 20261218. It samples frozen utterance groups within session × group-style-presence strata, shares group multiplicities across models/styles, recomputes corpus CER/WER, and averages style rates equally. It requires the exact frozen test manifest hashes. These pointwise percentile intervals condition on primary weights and observed sessions, not training-seed variability. The code preserves the original stratum insertion order for reproduction.

## Model training/evaluation

Use the separate [ASR toolkit](https://github.com/LateefAdeleke/ASR), the saved experiment configs and checkpoints, and the frozen manifests. [Study protocol](study/protocol.json) and [reproducibility notes](docs/REPRODUCIBILITY.md) document requirements. This snapshot does not fabricate missing toolkit configs, checkpoints, data permissions or a training commit. Do not run the historical split exporter to create a substitute benchmark.

## Historical pilot commands

[Archived run commands](docs/legacy/RUN_COMMANDS.md) describe the legacy code only. Its config, decoder defaults, selection objectives and split regimes differ from the current study. The old backend's smoke test is not a reproduction of the reported paper scores.
