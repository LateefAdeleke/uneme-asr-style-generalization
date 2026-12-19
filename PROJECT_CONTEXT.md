# Current project context

Current evidence is the two-seed Whisper-small composition/adaptation study in `study/`, using the separate LateefAdeleke/ASR toolkit. `study/protocol.json` is the recorded study specification.

Private frozen manifests live under `data/metadata/style_controlled/`: naturalistic, constrained and mixed `*_train.csv`, `*_dev.csv`, `*_test.csv`. They are not distributed. Read paths from `audio_path`. Apply only the recorded audio override when using the original toolkit configuration.

Naturalistic is discourse; constrained is careful repetitions only. Speakers/sessions overlap; groups are defined by exact original session/timestamp boundaries. Seed 42 is primary, 43 replication. Own-style development CER selects individual models; balanced development CER selects mixed models. Both test styles are primary reporting components. Official scores, full predictions and repetition errors remain intact.
