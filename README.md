# Uneme ASR: composition, adaptation and style generalization

Which training strategy best supports a small documentation corpus containing naturalistic discourse and careful repetitions? The current study holds Whisper-small's backbone fixed and compares target composition, Yoruba audio adaptation, and shared vocabulary/FOCUS initialization.

**Seed 42 is the primary test result; seed 43 is target-training replication.** Four strategies × three Uneme training compositions × two evaluation styles × two seeds give 48 test evaluations. Source checkpoints and shared initialization remain fixed across target seeds; this is not full-pipeline replication.

## Main results

Each value below is an equal-weight mean of naturalistic and constrained corpus error rates, not a pooled rate or utterance average. Lower is better.

| Mixed Uneme training | Primary 42 CER | Replication 43 CER | Primary 42 WER | Replication 43 WER |
|---|---:|---:|---:|---:|
| Original tokenizer: direct | 39.8912% | 38.1572% | 83.78% | 83.62% |
| Original tokenizer: Yoruba sequential | 39.9994% | 37.6760% | 85.61% | 83.90% |
| Shared FOCUS: direct | 41.1953% | 37.4517% | 86.64% | 81.80% |
| Shared FOCUS: Yoruba sequential | 35.7588% | 36.0979% | 80.28% | 80.11% |

Shared FOCUS sequential mixed training has the lowest style-mean CER and WER among the 12 conditions **in both seeds**. Some finer rankings vary: in seed 43, constrained-only shared FOCUS sequential has lower constrained CER than mixed (29.6380% versus 29.8804%). Shared FOCUS direct mixed reverses its mean-CER ordering against original direct mixed. No universal benefit of mixing or vocabulary replacement is claimed.

![Style-stratified test matrix](study/figures/style_stratified_test_matrix.svg)

![Development-to-test stability](study/figures/development_test_stability.svg)

## Current evidence and reproduction

- [Experiment design and fixed recipes](README_EXPERIMENTS.md)
- [Machine-readable protocol](study/protocol.json)
- [Verified aggregate results and audits](study/results/README.md)
- [Evaluation and analysis commands](RUN_COMMANDS.md)
- [Interpretation, uncertainty and repetition](docs/FINDINGS.md)
- [Data access and governance](docs/DATA_ACCESS.md)
- [Repository and experiment provenance](docs/REPRODUCIBILITY.md)

Current model training/evaluation used the separate [ASR toolkit](https://github.com/LateefAdeleke/ASR). This repository contains only the latest study's protocol, aggregate evidence, figures, and analysis tools. It does not yet bundle the exact training-time toolkit checkout or executable training configurations; see [reproducibility requirements](docs/REPRODUCIBILITY.md).

## Repository contents

- `study/protocol.json`: recorded experiment settings and frozen test-manifest hashes.
- `study/results/`: both seeds' aggregate results, means, audit counts and bootstrap intervals.
- `study/figures/`: the test matrix and development-to-test stability figure.
- `study/tools/`: result validation, prediction audits, paired bootstrap and figure generation.
- `tests/`: tests for the current analysis tools.
- `docs/`: findings, data access and reproducibility.

## Fixed Uneme partitions

| Style | Training manifest | Eligible training audio | Development | Test |
|---|---:|---:|---:|---:|
| Naturalistic | 3,201 | 3,201 | 402 | 398 |
| Constrained: careful repetitions | 1,707 | 1,705 | 215 | 210 |
| Mixed union | 4,908 | 4,906 | 617 | 608 |

Grouping uses session and original timestamp boundaries, with one frozen assignment shared across conditions. Speakers and sessions overlap across partitions: **this is not unseen-speaker/session evaluation**. Mixed rows are unions, not extra data. Two over-30-second constrained training clips are filtered; all test recordings and full errors are retained. Read speech is not included in the current constrained subset.

The source stage uses a 200-hour cleaned **NaijaVoices Yoruba** subset (202,334 training rows; 998 fixed development rows), not the legacy Common Voice pilot. All tokenizer/FOCUS text comes from training transcripts only.

## Validation without training or private data

```bash
python -m unittest discover -s tests -v
python study/tools/validate_results.py
```

The public repository includes code and aggregate evidence only. It does not release Uneme recordings, transcripts, saved predictions, model weights, or the current manuscript. Consent/approval/access arrangements and the exact experimental toolkit revision remain author responsibilities; no permissions or revision hashes are invented here.
