# Current study experiment design

Both speech styles are primary evaluation components of the latest study.

## Research questions

1. Target style composition: How do naturalistic-only, constrained-only, and mixed Uneme training compare on each speaking style, and when does mixing support broad coverage versus hurting style specialization?
2. Source-language transfer and scaling: When does sequential or joint training with Yoruba speech improve Uneme recognition over direct fine-tuning, and how does source-language recognition accuracy relate to downstream target transfer?
3. Vocabulary and embedding interaction: How does shared Yoruba–Uneme FOCUS initialization (Dobler and de Melo, 2023) interact with direct versus sequential Yoruba audio adaptation across target compositions?
4. Style stratification and error auditing: What cross-style tradeoffs, dev-to-test shifts, and concentrated generation failures emerge under style-stratified evaluation that aggregate scores conceal?

## Four independent initialization paths

| Identifier | Starting point for Uneme training | Additional audio stage |
|---|---|---|
| `original_direct` | Original Whisper-small weights/tokenizer | None |
| `original_transfer` | Yoruba 200h adapted original-tokenizer checkpoint, source step 8,000 | Yoruba → Uneme |
| `sharedfocus_direct` | Shared FOCUS weights/tokenizer, with zero extra audio training | None |
| `sharedfocus_transfer` | Shared FOCUS Yoruba 200h checkpoint, source step 2,700 | Yoruba → Uneme |

Each path trains separate naturalistic, constrained and mixed target models for seeds 42/43. Every development-selected checkpoint is evaluated on **both** test styles. Opposite-style evaluation does not retrain or reselect a checkpoint. Seed 42 remains primary. See [protocol.json](study/protocol.json) for parameters, manifest hashes and the historical stopping exception, and [checkpoint inventory](study/results/checkpoint_inventory.csv) for all selected steps and recorded hashes.

## Selection and decoding

Individual-style training selects on own-style development CER; mixed training selects on the equal-weight mean of the two development CERs. Target peak LR is `2e-5`; max budget 10,000 steps; evaluation/saving every 100; batch 30 with accumulation 2; dropout/attention/activation dropout and time/feature masks each 0.05. Patience is 10, except original direct naturalistic seed 42 actually used 100; a retrospective patience-10 replay retains step 2,000. 

Frozen inference uses batch 16, one beam, total decoder length 225 and BF16. Checkpoint token IDs and suppression settings are retained. Test inspection does not change selection, exclusions or decoding.

## Vocabulary and preprocessing

Original vocabulary: 51,865 tokens. Shared FOCUS: 4,096 learned BPE pieces plus 1,608 inherited special tokens (5,704 total). The shared corpus contains 202,334 Yoruba training transcripts and 4,908 mixed Uneme training transcripts, once each; no development/test text. The same shared initialization is used for all target compositions. Two Uneme training audio rows later excluded by duration remain part of this training-text corpus.

Both paths lowercase and use NFC while retaining punctuation/diacritics. Shared FOCUS additionally maps NBSP to space. Language prefix `yo` and transcribe task are configured throughout, including Uneme. Tokenization, embedding initialization, parameter count, text access and this normalization difference are coupled; this is a recipe comparison, not an isolated vocabulary-size intervention.

## Scope and controls

The held-out units are timestamp groups, not speakers/sessions. Mixed training contains more target audio than either individual style. Source checkpoint selection steps and optimization exposure differ.  

