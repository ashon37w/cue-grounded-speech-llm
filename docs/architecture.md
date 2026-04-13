# Architecture

1. Convert public data and challenge samples into one canonical JSONL schema.
2. Extract or attach prosody, overlap, and repair cues.
3. Build prompts with optional transcripts and cue tokens.
4. Train LoRA-based cue-grounded variants with transcript dropout.
5. Compare against raw, plain-LoRA, transcript-only, and no-cue baselines.
6. Emit reports, plots, and paper-facing analysis.
