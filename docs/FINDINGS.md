# Verified findings and limits

Seed 42 remains primary; seed 43 replicates target training with the same source/initialization stages. All 48 model/style CER/WER pairs and 24 within-seed style means were independently reproduced from saved predictions; references and row order match across checkpoints and seeds. Official scores are unchanged.

## Replication and variation

Shared FOCUS sequential mixed has the lowest style-mean CER/WER among all 12 conditions in each seed: 35.7588% / 80.28% in seed 42; 36.0979% / 80.11% in seed 43. Its mean-CER advantage over original direct mixed is 4.1324 and 2.0593 percentage points, respectively.

It does not win every style-specific comparison: constrained-only shared FOCUS sequential has lower constrained CER in seed 43 (29.6380% versus mixed 29.8804%). Shared FOCUS direct mixed reverses its mean-CER ranking against original direct mixed. Original sequential mixed also changes from no mean-CER improvement to improvement. All paths' mixed models have lower style-mean CER than their single-style models, but not always lower mean WER: shared FOCUS direct seed-42 mixed has 86.64%, versus 86.50% for constrained-only.

## Uncertainty

The group-aware paired bootstrap uses 444 test groups (164 containing both styles), 15 sessions, 20 session/style-presence strata and two singleton strata. Primary shared FOCUS sequential mixed minus original direct mixed mean-CER difference is -4.1324 pp, pointwise 95% percentile interval [-7.6040, -1.8930]. Against shared FOCUS direct mixed it is -5.4365 pp, interval [-14.8528, -0.3855]. Some individual-style intervals include zero. These are post-hoc, unadjusted, fixed-checkpoint intervals, not confidence intervals for two-seed means or unseen-speaker performance. See [all intervals](../study/results/bootstrap_s42.csv).

## Repetition and ordinary errors

On constrained test row 54, primary shared FOCUS direct naturalistic-only and mixed outputs contain 69 and 68 occurrences of one repeated English phrase. Seed 43 contains one and zero occurrences and only 20 and 14 character edits, compared with 554 and 550 in seed 42. The specific long loop did not recur. A different long repetition occurs in seed-43 direct naturalistic-only on naturalistic row 8: 315 prediction characters versus 19 reference characters, 298 edits, 2.4519 points of test CER and 5.35% of that model's test edits.

For primary mixed, row 54 contributes 8.8882 points to **test CER**, whereas the development-to-test difference is 9.1143 points. The row count includes all its errors, not an isolated repetition-only excess. Their ratio or difference does not estimate a causal share/residual of distribution shift. No row is excluded or metric corrected. The phrase scan is not exhaustive or a prevalence estimate. Ordinary-error examples were checked for diacritic, spacing-only and character-omission discrepancies; textual observations do not establish tone perception, morphology, acoustic causes or token-limit truncation.

## Interpretation

The combined recipe's overall ranking replicates, not universal effects of each component. Mixed contains more audio. FOCUS changes vocabulary, embeddings, dimensions, text access and NBSP normalization. Source stages differ in selected step and exposure; the decoder token budget is not a common character budget. Only Yoruba is studied as a source. Two target seeds do not quantify full-pipeline or cross-project generalization. High WER also precludes an unattended-transcription usability claim.
