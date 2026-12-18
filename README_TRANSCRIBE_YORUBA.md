# Yoruba transcription helper: legacy utility

`scripts/transcribe_yoruba_checkpoint.py` is retained for historical transcription. Its default checkpoint path and Common Voice pilot configuration do not identify the source checkpoint used in the current paper. No current CER is assigned to that default.

For the current study, original-tokenizer Yoruba 200h source selection is step 8,000 (14.5721% development CER / 37.28% WER); shared-FOCUS source selection is step 2,700 (16.1850% / 41.31%). Different tokenizers and generations must use their corresponding saved processors/configurations. See [recorded protocol](study/protocol.json). Model weights are not released here.

Historical usage is preserved in the [archived transcription guide](docs/legacy/README_TRANSCRIBE_YORUBA.md). Using this utility is a separate inference action, not the frozen study evaluation recipe.
