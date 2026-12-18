# Current study experiment design

The current protocol replaces the older E1–E12 pilot framing. Both speech styles are primary evaluation components, not separate primary/auxiliary benchmarks.

## Research questions

1. How does naturalistic-only, careful-only or mixed target training affect each test style?
2. When does a Yoruba audio stage improve direct Uneme fine-tuning?
3. How does shared Yoruba–Uneme vocabulary/FOCUS initialization interact with audio adaptation?
4. What do style-specific scores, uncertainty and prediction audits reveal beyond an aggregate?

## Four independent initialization paths

| Identifier | Starting point for Uneme training | Additional audio stage |
|---|---|---|
| `original_direct` | Original Whisper-small weights/tokenizer | None |
| `original_transfer` | Yoruba 200h adapted original-tokenizer checkpoint, source step 8,000 | Yoruba → Uneme |
| `sharedfocus_direct` | Shared FOCUS weights/tokenizer, with zero extra audio training | None |
| `sharedfocus_transfer` | Shared FOCUS Yoruba 200h checkpoint, source step 2,700 | Yoruba → Uneme |

Each path trains separate naturalistic, constrained and mixed target models for seeds 42/43. Every development-selected checkpoint is evaluated on **both** test styles. Opposite-style evaluation does not retrain or reselect a checkpoint. Seed 42 remains primary. See [protocol.json](study/protocol.json) for parameters, manifest hashes and the historical stopping exception, and [checkpoint inventory](study/results/checkpoint_inventory.csv) for all selected steps and recorded hashes.

## Selection and decoding

Individual-style training selects on own-style development CER; mixed training selects on the equal-weight mean of the two development CERs. Target peak LR is `2e-5`; max budget 10,000 steps; evaluation/saving every 100; batch 30 with accumulation 2; dropout/attention/activation dropout and time/feature masks each 0.05. Patience is 10, except original direct naturalistic seed 42 actually used 100; a retrospective patience-10 replay retains step 2,000. It is not relabeled as executed with patience 10.

Frozen inference uses batch 16, one beam, total decoder length 225 and BF16. Checkpoint token IDs and suppression settings are retained. A fixed token limit is not an equal character budget across tokenizers. Test inspection does not change selection, exclusions or decoding.

## Vocabulary and preprocessing

Original vocabulary: 51,865 tokens. Shared FOCUS: 4,096 learned BPE pieces plus 1,608 inherited special tokens (5,704 total). The shared corpus contains 202,334 Yoruba training transcripts and 4,908 mixed Uneme training transcripts, once each; no development/test text. The same shared initialization is used for all target compositions. Two Uneme training audio rows later excluded by duration remain part of this training-text corpus.

Both paths lowercase and use NFC while retaining punctuation/diacritics. Shared FOCUS additionally maps NBSP to space. Language prefix `yo` and transcribe task are configured throughout, including Uneme. Tokenization, embedding initialization, parameter count, text access and this normalization difference are coupled; this is a recipe comparison, not an isolated vocabulary-size intervention.

## Scope and controls

The held-out units are timestamp groups, not speakers/sessions. Mixed training contains more target audio than either individual style. Source checkpoint selection steps and optimization exposure differ. Yoruba is the only source language in the present paper. Joint training and source scaling are exploratory development evidence; no joint test ranking or shared-FOCUS joint result is claimed. Edoid pooling and legacy tone/vowel/CTC outputs are outside this paper's main evidence.

Archived experiment plans: [legacy README_EXPERIMENTS](docs/legacy/README_EXPERIMENTS.md). Legacy registry values are preserved rather than silently rewritten to pretend the pilot backend produced these results.
