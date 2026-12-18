# Reproducibility and provenance

The current paper used [LateefAdeleke/ASR](https://github.com/LateefAdeleke/ASR).

`study/protocol.json` records known settings and the remaining revision field as null. `study/results/checkpoint_inventory.csv` records selected steps and experiment-recorded hashes, without absolute machine paths. Those hashes identify experiment records; the downloaded prediction audit does not freshly hash remote weights. `study/results/provenance.json` hashes the verified source summaries. Bootstrap records concern primary seed 42 only; two-seed means are descriptive arithmetic rate means, not ensembles.

The public audit and bootstrap tools can check authorized local copies without training or altering their inputs. Their reports deliberately omit prediction/reference text. Broad dependency ranges in requirements-analysis.txt are convenience requirements, No source data, credentials, private paths, manuscript or checkpoints are bundled.

The current comparison concerns a fixed Whisper-small backbone.
