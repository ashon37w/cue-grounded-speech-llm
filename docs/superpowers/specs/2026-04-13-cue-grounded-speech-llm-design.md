# Cue-Grounded Speech LLM Design Spec

**Source baseline:** distilled from `C:\Users\Administrator\Documents\speech_llm_research_story_plan.md`

**Status:** approved-by-input assumption. The user-provided idea doc is treated as the accepted design baseline unless implementation reveals a hard contradiction.

## Problem Statement

Build a resource-feasible end-to-end Speech LLM research repo that improves use of genuinely speech-dependent cues rather than redoing full speech pretraining or building a massive custom corpus.

The paper should answer one concrete question:

> Can a lightweight cue-grounding method make an end-to-end Speech LLM rely more on prosody, overlap, and self-repair signals instead of transcript shortcuts?

## Research Story

### Problem

Current speech-capable LLMs often underuse speech phenomena that matter for spoken interaction:

- prosody
- overlap and turn-taking
- disfluency and self-repair

### Gap

Existing work usually emphasizes one of these:

- generic audio instruction tuning
- larger pretraining
- benchmark-only diagnostics
- transcript-heavy supervision that allows shortcut learning

What is missing is a lightweight, auditable method that is small-team feasible and can demonstrate actual reliance on speech cues.

### Hypothesis

If a speech-capable backbone receives explicit cue grounding and training pressure against transcript shortcuts, then:

1. performance improves on speech-dependent tasks
2. gains persist under transcript ambiguity
3. the method works with lightweight adaptation rather than full finetuning

## Recommended Scope

### In Scope

- one primary backbone: default `Qwen2-Audio-7B-Instruct`
- one secondary lightweight baseline: default `MiniCPM-o 2.6` or another stable small audio-capable model
- three cue slices:
  - prosody
  - overlap / turn-taking
  - repair / disfluency
- one lightweight method family:
  - cue tokens first
  - cue embeddings second only if justified
- one small challenge set
- strong transcript-only and audio-without-cue baselines

### Out of Scope

- full pretraining
- rebuilding ASR or TTS stacks from scratch
- large multilingual benchmark construction
- speech generation as a first-phase goal
- a general spoken agent project

## Recommended Method Baseline

### Primary Method

Add a **cue-grounding adapter** on top of an existing end-to-end Speech LLM.

The first implementation should use:

- discrete cue tokens
- LoRA or adapter tuning
- transcript dropout or transcript corruption
- short-answer or classification tasks instead of long open generation

### Cue Families

#### Prosody cues

- final pitch rise or fall
- pause position and pause length
- local prominence
- speaking rate
- phrase boundary strength

#### Overlap cues

- overlap onset and duration
- interruption timing
- user onset during assistant speech
- backchannel likelihood

#### Repair cues

- hesitation markers
- restart span
- repetition span
- self-correction onset
- filled pause likelihood

### Cue Representation Order

1. discrete cue tokens
2. continuous cue embeddings
3. deeper fusion modules only after MVP works

## Data Strategy

### Training Data

Use three layers:

1. public datasets for scale
2. light automatic synthesis for targeted coverage
3. a small challenge set for the paper hook

### Challenge Set

The challenge set is deliberately small and sharp.

First paper target:

- 1500 to 3000 examples total
- 500 to 1000 per slice

Required properties:

- transcript ambiguity is common
- labels depend on speech cues
- cues are explicitly annotated or recoverable
- samples are easy to review and analyze

### Fallback

If challenge-set construction becomes the bottleneck, downgrade the paper story from “new benchmark” to:

> a cue-grounded adaptation framework plus a compact diagnostic suite over public benchmarks and a small manually curated set

## Model and Training Strategy

### MVP Model Policy

- freeze most of the backbone
- train only:
  - cue projection / cue encoder
  - LoRA modules
  - optional small classification head

### Task Format

Prefer:

- classification
- constrained short answer

Do not start with:

- long free-form generation
- multi-turn agent behavior

### Anti-Shortcut Strategy

The method must include an explicit anti-shortcut mechanism:

- transcript dropout
- transcript corruption or partial masking
- pairs that keep transcript fixed while cue labels differ

## Baselines

Required baselines:

- raw backbone
- plain LoRA / instruction tuning
- transcript-only
- audio plus transcript without explicit cue grounding

Optional shallow-feature baseline:

- cue features plus MLP or XGBoost

## Evaluation Logic

The evaluation must answer all three:

1. Did performance improve?
2. Is the gain actually from speech?
3. Does general speech ability remain stable?

### Required evaluation slices

- prosody
- overlap
- repair

### Required ablations

- remove cue grounding
- per-slice cue removal
- remove transcript dropout
- discrete versus continuous cue representation
- text-only versus audio+text versus audio+text+cue

### Required anti-artifact checks

- cue masking
- audio perturbation
- transcript-only ceiling
- cross-speaker or cross-style generalization

## Engineering Direction

Implement a greenfield Python repo with these major modules:

- model loading and prompting
- dataset conversion and schema validation
- cue extraction
- challenge-set builder
- LoRA training
- evaluation and ablation runners
- analysis and paper assets

The pipeline must be manifest-driven so model backbones, datasets, and cue extractors can be swapped without rewriting the core task logic.

## Success Criteria

The project is ready to become a paper draft when it has:

- a stable inference baseline
- a canonical JSONL schema
- a first challenge set with quality checks
- all four key baselines
- at least one positive cue-grounded result on one slice
- ablations showing that the gain weakens when cue information is removed

## Primary Risks and Responses

- If challenge-set growth is slow, keep the set small and move the paper emphasis to method plus diagnostic analysis.
- If cue tokens do not help, try continuous cue embeddings before considering deeper fusion.
- If transcript-only is too strong, increase transcript corruption and purify the speech-dependent subset.
- If single-GPU training is unstable, shrink input length, keep classification tasks only, and stay with LoRA.

## Implementation Handoff

The implementation plan should:

- assume a new repo root named `cue-grounded-speech-llm/`
- prioritize MVP before paper-complete work
- split work by repo scaffold, data, cue extraction, training, evaluation, and reporting
- preserve one unified method across all three cue slices rather than turning them into separate projects
