# Reproducibility and provenance

The current paper used [LateefAdeleke/ASR](https://github.com/LateefAdeleke/ASR), not this repository's older pilot backend. Its exact experiment commit/revision is unresolved. This repository's new commit must not be cited as that training revision. Reproduction requires the actual toolkit checkout, saved configurations, selected checkpoint weights/processors, and authorized frozen data.

`study/protocol.json` records known settings and the remaining revision field as null. `study/results/checkpoint_inventory.csv` records selected steps and experiment-recorded hashes, without absolute machine paths. Those hashes identify experiment records; the downloaded prediction audit does not freshly hash remote weights. `study/results/provenance.json` hashes the verified source summaries. Bootstrap records concern primary seed 42 only; two-seed means are descriptive arithmetic rate means, not ensembles.

The public audit and bootstrap tools can check authorized local copies without training or altering their inputs. Their reports deliberately omit prediction/reference text. Broad dependency ranges in requirements-analysis.txt are convenience requirements, not a claim to reproduce the original training environment. No source data, credentials, private paths, manuscript or checkpoints are bundled.

Legacy E1–E12, Common Voice, CTC, tone/vowel outputs and earlier split exporters remain historical. Their scores must not be merged with the current 48-cell evidence. Existing results are preserved rather than relabeled as current. The current comparison concerns a fixed Whisper-small backbone, not a new architecture or general superiority of a language family.
