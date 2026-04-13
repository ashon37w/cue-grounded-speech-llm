# Experiment Matrix

- Required baselines: raw_backbone, plain_lora, transcript_only, audio_text_no_cue, audio_text_with_cue
- Required slices: prosody, overlap, repair
- Required ablations: remove cue, remove transcript dropout, per-cue-family isolation, discrete vs continuous cue representation if MVP is positive
- Required checks: cue masking, transcript corruption sensitivity, cross-speaker generalization
