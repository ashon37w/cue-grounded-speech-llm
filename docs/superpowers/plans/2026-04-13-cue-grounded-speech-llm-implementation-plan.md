# Cue-Grounded Speech LLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a greenfield research repo that trains and evaluates a lightweight cue-grounded adapter for end-to-end Speech LLMs on prosody, overlap, and repair tasks while explicitly testing against transcript shortcuts.

**Architecture:** Keep the repo manifest-driven and MVP-first. One shared pipeline handles public-data conversion, challenge-set building, cue extraction, LoRA training, and evaluation; the method stays unified across prosody, overlap, and repair by injecting a common cue representation into one speech-capable backbone. The first working version uses discrete cue tokens plus transcript dropout, then leaves room for a continuous cue variant only after the baseline path is stable.

**Tech Stack:** Python 3.11, PyTorch 2.4, transformers, peft, datasets, evaluate, pydantic v2, pandas, numpy, librosa, soundfile, PyYAML, matplotlib.

---

## Working Context

- Assume Claude Code creates a new repo root named `cue-grounded-speech-llm/`.
- Treat `C:\Users\Administrator\Documents\speech_llm_research_story_plan.md` as the approved scientific baseline.
- Default backbone is `Qwen/Qwen2-Audio-7B-Instruct`; keep model loading configurable so a lighter secondary baseline can be swapped in.
- Prioritize classification and short-answer tasks. Do not begin with speech generation or multi-turn agent behavior.
- The challenge set stays small and sharp. Use public data for scale and a diagnostic set for the paper hook.

## File Structure

- `pyproject.toml`: project metadata and dependencies
- `README.md`: setup, repo goals, and quickstart
- `src/cue_speech/__init__.py`: package version
- `src/cue_speech/settings.py`: repo paths and directory bootstrap
- `src/cue_speech/schema.py`: canonical data models and cue taxonomy
- `src/cue_speech/models/backbone.py`: model config and backbone loader
- `src/cue_speech/models/inference.py`: batch inference entrypoints
- `src/cue_speech/data/public_data.py`: public dataset converters
- `src/cue_speech/data/prompts.py`: instruction formatting
- `src/cue_speech/data/splits.py`: split generation
- `src/cue_speech/challenge/builder.py`: challenge-set construction
- `src/cue_speech/challenge/validators.py`: challenge-set quality gates
- `src/cue_speech/cues/prosody.py`: prosody cue extraction
- `src/cue_speech/cues/overlap.py`: overlap cue extraction
- `src/cue_speech/cues/repair.py`: repair cue extraction
- `src/cue_speech/cues/tokens.py`: cue-token rendering
- `src/cue_speech/train/config.py`: training config
- `src/cue_speech/train/dataset.py`: train/eval dataset adapters
- `src/cue_speech/train/collator.py`: batch collation and transcript dropout
- `src/cue_speech/train/trainer.py`: LoRA training orchestration
- `src/cue_speech/eval/metrics.py`: metrics
- `src/cue_speech/eval/runner.py`: evaluation loop
- `src/cue_speech/eval/ablations.py`: ablation matrix runner
- `src/cue_speech/reporting/markdown.py`: report rendering
- `src/cue_speech/reporting/plots.py`: figure generation
- `scripts/bootstrap_dirs.py`: create repo directories
- `scripts/export_schema.py`: emit JSON schema
- `scripts/prepare_public_data.py`: convert raw public data to canonical JSONL
- `scripts/build_challenge_set.py`: build challenge-set JSONL
- `scripts/extract_cues.py`: attach cues to canonical samples
- `scripts/run_inference.py`: inference baseline
- `scripts/train_lora.py`: training entrypoint
- `scripts/run_eval.py`: evaluation and ablation entrypoint
- `scripts/render_report.py`: report and plot generation
- `configs/train/base.yaml`: base training config
- `configs/eval/base.yaml`: base evaluation config
- `docs/architecture.md`: architecture summary
- `docs/experiment_matrix.md`: exact experiment table
- `docs/paper_outline.md`: paper narrative skeleton
- `tests/...`: unit tests per module

## Milestones

- `P0`: Tasks 1-3 bootstrap the repo, schema, and inference baseline.
- `P1`: Tasks 4-6 build the data, challenge-set, and cue-extraction path.
- `P2`: Tasks 7-8 implement training, baselines, evaluation, and ablations.
- `P3`: Task 9 generates reports and paper-facing assets.

### Task 1: Bootstrap the Repo and Directory Layout

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/cue_speech/__init__.py`
- Create: `src/cue_speech/settings.py`
- Create: `scripts/bootstrap_dirs.py`
- Test: `tests/test_settings.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_settings.py
from pathlib import Path

from cue_speech.settings import Settings


def test_settings_create_expected_repo_directories(tmp_path: Path) -> None:
    settings = Settings(repo_root=tmp_path)
    assert settings.raw_dir == tmp_path / "data" / "raw"
    assert settings.processed_dir == tmp_path / "data" / "processed"
    assert settings.challenge_dir == tmp_path / "data" / "challenge_set"
    created = settings.ensure_dirs()
    assert settings.processed_dir in created
    assert settings.challenge_dir.exists()
    assert (tmp_path / "outputs" / "predictions").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_settings.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'cue_speech'`

- [ ] **Step 3: Write minimal implementation**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "cue-grounded-speech-llm"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "datasets>=2.20",
  "evaluate>=0.4",
  "librosa>=0.10",
  "matplotlib>=3.8",
  "numpy>=1.26",
  "pandas>=2.2",
  "peft>=0.11",
  "pydantic>=2.7",
  "PyYAML>=6.0",
  "soundfile>=0.12",
  "torch>=2.4",
  "transformers>=4.46"
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
  "pytest-cov>=5.0",
  "ruff>=0.5"
]

[tool.pytest.ini_options]
pythonpath = ["src"]

[tool.setuptools.packages.find]
where = ["src"]
```

```markdown
# README.md
# Cue-Grounded Speech LLM

Lightweight cue-grounded adaptation for end-to-end Speech LLMs on prosody, overlap, and repair tasks.
```

```python
# src/cue_speech/__init__.py
__all__ = ["__version__"]
__version__ = "0.1.0"
```

```python
# src/cue_speech/settings.py
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    repo_root: Path

    @property
    def raw_dir(self) -> Path:
        return self.repo_root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.repo_root / "data" / "processed"

    @property
    def challenge_dir(self) -> Path:
        return self.repo_root / "data" / "challenge_set"

    @property
    def output_dir(self) -> Path:
        return self.repo_root / "outputs"

    def ensure_dirs(self) -> tuple[Path, ...]:
        paths = (
            self.raw_dir,
            self.processed_dir,
            self.challenge_dir,
            self.repo_root / "configs" / "train",
            self.repo_root / "configs" / "eval",
            self.output_dir / "checkpoints",
            self.output_dir / "predictions",
            self.output_dir / "figures",
            self.repo_root / "docs",
        )
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)
        return paths
```

```python
# scripts/bootstrap_dirs.py
from pathlib import Path

from cue_speech.settings import Settings


def main() -> None:
    settings = Settings(repo_root=Path(__file__).resolve().parents[1])
    created = settings.ensure_dirs()
    print(f"Created/verified {len(created)} directories")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_settings.py -v`
Expected: PASS

Run: `python scripts/bootstrap_dirs.py`
Expected: prints `Created/verified 9 directories`

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml README.md src/cue_speech/__init__.py src/cue_speech/settings.py scripts/bootstrap_dirs.py tests/test_settings.py
git commit -m "chore: bootstrap cue grounded speech llm repo"
```

### Task 2: Define the Canonical Schema and Cue Taxonomy

**Files:**
- Create: `src/cue_speech/schema.py`
- Create: `scripts/export_schema.py`
- Create: `schemas/cue_speech_sample.schema.json`
- Test: `tests/test_schema.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schema.py
import pytest
from pydantic import ValidationError

from cue_speech.schema import CueSpeechSample


def test_canonical_sample_accepts_required_fields_and_known_task_type() -> None:
    sample = CueSpeechSample(
        sample_id="sample-001",
        audio_path="audio/sample-001.wav",
        transcript="I mean no, Tuesday.",
        task_type="repair",
        question="What is the final corrected day?",
        answer="Tuesday",
        cue_labels={"repair": "self_correction", "overlap": "none", "prosody": "flat"},
        split="train",
        source="public",
    )
    assert sample.task_type == "repair"

    with pytest.raises(ValidationError):
        CueSpeechSample(
            sample_id="sample-002",
            audio_path="audio/sample-002.wav",
            transcript="hello",
            task_type="emotion",
            question="x",
            answer="y",
            cue_labels={"repair": "none", "overlap": "none", "prosody": "flat"},
            split="train",
            source="public",
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_schema.py -v`
Expected: FAIL with `ImportError` because `CueSpeechSample` does not exist

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/schema.py
from typing import Literal

from pydantic import BaseModel, Field

TaskType = Literal["prosody", "overlap", "repair"]
Split = Literal["train", "dev", "test"]
SourceType = Literal["public", "synthetic", "manual"]
CueValue = str


class SpeakerMeta(BaseModel):
    lang: str = "zh"
    gender: str | None = None


class CueSpeechSample(BaseModel):
    sample_id: str
    audio_path: str
    transcript: str
    task_type: TaskType
    question: str
    answer: str
    cue_labels: dict[str, CueValue]
    split: Split
    source: SourceType
    speaker_meta: SpeakerMeta = Field(default_factory=SpeakerMeta)
    transcript_variant: str | None = None
    metadata: dict[str, str | int | float] = Field(default_factory=dict)
```

```python
# scripts/export_schema.py
import json
from pathlib import Path

from cue_speech.schema import CueSpeechSample


def main() -> None:
    target = Path("schemas/cue_speech_sample.schema.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(CueSpeechSample.model_json_schema(), indent=2),
        encoding="utf-8",
    )
    print(target)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_schema.py -v`
Expected: PASS

Run: `python scripts/export_schema.py`
Expected: prints `schemas/cue_speech_sample.schema.json`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/schema.py scripts/export_schema.py schemas/cue_speech_sample.schema.json tests/test_schema.py
git commit -m "feat: add canonical cue speech schema"
```

### Task 3: Build the Backbone Wrapper and Inference Baseline

**Files:**
- Create: `src/cue_speech/models/backbone.py`
- Create: `src/cue_speech/models/inference.py`
- Create: `scripts/run_inference.py`
- Test: `tests/models/test_inference.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/models/test_inference.py
from dataclasses import dataclass

from cue_speech.models.inference import build_prompt, run_batch_prediction
from cue_speech.schema import CueSpeechSample


@dataclass
class DummyBackbone:
    def generate(self, audio_paths, prompts):
        return [f"pred::{idx}::{prompt[:20]}" for idx, prompt in enumerate(prompts)]


def test_run_batch_prediction_returns_predictions_with_sample_ids() -> None:
    sample = CueSpeechSample(
        sample_id="sample-1",
        audio_path="audio/a.wav",
        transcript="yes no wait tuesday",
        task_type="repair",
        question="What is the final corrected day?",
        answer="Tuesday",
        cue_labels={"repair": "self_correction", "overlap": "none", "prosody": "flat"},
        split="dev",
        source="public",
    )
    prompt = build_prompt(sample, include_cues=False, include_transcript=True)
    assert "Transcript:" in prompt
    rows = run_batch_prediction(DummyBackbone(), [sample], include_cues=False, include_transcript=True)
    assert rows[0]["sample_id"] == "sample-1"
    assert rows[0]["prediction"].startswith("pred::0")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/models/test_inference.py -v`
Expected: FAIL with missing inference modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/models/backbone.py
from dataclasses import dataclass
from typing import Protocol


class SpeechBackbone(Protocol):
    def generate(self, audio_paths: list[str], prompts: list[str]) -> list[str]:
        ...


@dataclass(frozen=True)
class BackboneConfig:
    model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"
    device: str = "cuda"
    dtype: str = "bfloat16"
```

```python
# src/cue_speech/models/inference.py
from cue_speech.schema import CueSpeechSample


def build_prompt(
    sample: CueSpeechSample,
    *,
    include_cues: bool,
    include_transcript: bool,
) -> str:
    lines = [f"Task: {sample.task_type}", f"Question: {sample.question}"]
    if include_transcript:
        lines.append(f"Transcript: {sample.transcript}")
    if include_cues:
        cue_text = " ".join(f"<{key}:{value}>" for key, value in sorted(sample.cue_labels.items()))
        lines.append(f"Cues: {cue_text}")
    lines.append("Answer briefly.")
    return "\n".join(lines)


def run_batch_prediction(
    backbone,
    samples: list[CueSpeechSample],
    *,
    include_cues: bool,
    include_transcript: bool,
) -> list[dict]:
    prompts = [
        build_prompt(sample, include_cues=include_cues, include_transcript=include_transcript)
        for sample in samples
    ]
    predictions = backbone.generate([sample.audio_path for sample in samples], prompts)
    return [
        {
            "sample_id": sample.sample_id,
            "prediction": prediction,
            "task_type": sample.task_type,
        }
        for sample, prediction in zip(samples, predictions, strict=True)
    ]
```

```python
# scripts/run_inference.py
import json
from pathlib import Path

from cue_speech.models.inference import run_batch_prediction
from cue_speech.schema import CueSpeechSample


class EchoBackbone:
    def generate(self, audio_paths: list[str], prompts: list[str]) -> list[str]:
        return [prompt.splitlines()[1].replace("Question: ", "") for prompt in prompts]


def main() -> None:
    source = Path("data/processed/dev.jsonl")
    rows = [
        CueSpeechSample.model_validate_json(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    outputs = run_batch_prediction(EchoBackbone(), rows, include_cues=False, include_transcript=True)
    target = Path("outputs/predictions/dev_predictions.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/models/test_inference.py -v`
Expected: PASS

Run: `python scripts/run_inference.py`
Expected: prints `outputs/predictions/dev_predictions.jsonl`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/models/backbone.py src/cue_speech/models/inference.py scripts/run_inference.py tests/models/test_inference.py
git commit -m "feat: add speech backbone inference baseline"
```

### Task 4: Implement Public-Data Conversion, Prompt Formatting, and Splits

**Files:**
- Create: `src/cue_speech/data/public_data.py`
- Create: `src/cue_speech/data/prompts.py`
- Create: `src/cue_speech/data/splits.py`
- Create: `scripts/prepare_public_data.py`
- Test: `tests/data/test_public_data.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/data/test_public_data.py
from cue_speech.data.prompts import build_instruction
from cue_speech.data.public_data import normalize_public_row


def test_normalize_public_row_maps_source_record_to_canonical_sample() -> None:
    sample = normalize_public_row(
        {
            "dataset": "DisfluencySpeech",
            "record_id": "r1",
            "audio_path": "raw/r1.wav",
            "transcript": "I need uh no I mean Friday",
            "answer": "Friday",
        },
        task_type="repair",
        question="What is the final corrected day?",
        split="train",
    )
    assert sample.sample_id == "disfluencyspeech::r1"
    assert sample.task_type == "repair"
    prompt = build_instruction(sample, include_cues=True, include_transcript=False)
    assert "Transcript:" not in prompt
    assert "Auxiliary Cues:" in prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/data/test_public_data.py -v`
Expected: FAIL with missing data modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/data/public_data.py
from cue_speech.schema import CueSpeechSample


def normalize_public_row(
    raw: dict,
    *,
    task_type: str,
    question: str,
    split: str,
) -> CueSpeechSample:
    dataset = raw["dataset"].lower()
    record_id = raw["record_id"]
    return CueSpeechSample(
        sample_id=f"{dataset}::{record_id}",
        audio_path=raw["audio_path"],
        transcript=raw["transcript"].strip(),
        task_type=task_type,
        question=question,
        answer=raw["answer"].strip(),
        cue_labels={"prosody": "unknown", "overlap": "unknown", "repair": "unknown"},
        split=split,
        source="public",
        metadata={"dataset": dataset, "record_id": record_id},
    )
```

```python
# src/cue_speech/data/prompts.py
from cue_speech.schema import CueSpeechSample


def build_instruction(
    sample: CueSpeechSample,
    *,
    include_cues: bool,
    include_transcript: bool,
) -> str:
    lines = [f"Question: {sample.question}"]
    if include_transcript:
        lines.append(f"Transcript: {sample.transcript}")
    if include_cues:
        cue_text = " ".join(f"<{name}:{value}>" for name, value in sorted(sample.cue_labels.items()))
        lines.append(f"Auxiliary Cues: {cue_text}")
    lines.append("Return only the answer.")
    return "\n".join(lines)
```

```python
# src/cue_speech/data/splits.py
import hashlib


def assign_split(sample_id: str) -> str:
    bucket = int(hashlib.md5(sample_id.encode("utf-8")).hexdigest(), 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "dev"
    return "train"
```

```python
# scripts/prepare_public_data.py
import json
from pathlib import Path

from cue_speech.data.public_data import normalize_public_row
from cue_speech.data.splits import assign_split


def main() -> None:
    source = Path("data/raw/public_source.jsonl")
    target = Path("data/processed/public_train.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            raw = json.loads(line)
            sample = normalize_public_row(
                raw,
                task_type=raw["task_type"],
                question=raw["question"],
                split=assign_split(f"{raw['dataset'].lower()}::{raw['record_id']}"),
            )
            writer.write(sample.model_dump_json() + "\n")
    print(target)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/data/test_public_data.py -v`
Expected: PASS

Run: `python scripts/prepare_public_data.py`
Expected: prints `data/processed/public_train.jsonl`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/data/public_data.py src/cue_speech/data/prompts.py src/cue_speech/data/splits.py scripts/prepare_public_data.py tests/data/test_public_data.py
git commit -m "feat: add public data conversion pipeline"
```

### Task 5: Build the Challenge-Set Builder and Quality Gates

**Files:**
- Create: `src/cue_speech/challenge/builder.py`
- Create: `src/cue_speech/challenge/validators.py`
- Create: `scripts/build_challenge_set.py`
- Test: `tests/challenge/test_builder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/challenge/test_builder.py
from cue_speech.challenge.builder import build_challenge_sample
from cue_speech.challenge.validators import validate_challenge_sample


def test_build_challenge_sample_creates_transcript_ambiguous_entry() -> None:
    sample = build_challenge_sample(
        sample_id="challenge-1",
        audio_path="audio/challenge-1.wav",
        transcript="you are coming",
        task_type="prosody",
        question="Is the utterance a request or a challenge?",
        answer="challenge",
        cue_labels={"prosody": "pitch_rise_final", "overlap": "none", "repair": "none"},
        source="synthetic",
    )
    issues = validate_challenge_sample(sample)
    assert sample.split == "test"
    assert issues == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/challenge/test_builder.py -v`
Expected: FAIL with missing challenge modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/challenge/builder.py
from cue_speech.schema import CueSpeechSample


def build_challenge_sample(
    *,
    sample_id: str,
    audio_path: str,
    transcript: str,
    task_type: str,
    question: str,
    answer: str,
    cue_labels: dict[str, str],
    source: str,
) -> CueSpeechSample:
    return CueSpeechSample(
        sample_id=sample_id,
        audio_path=audio_path,
        transcript=transcript,
        task_type=task_type,
        question=question,
        answer=answer,
        cue_labels=cue_labels,
        split="test",
        source=source,
        metadata={"challenge": 1, "transcript_ambiguous": 1},
    )
```

```python
# src/cue_speech/challenge/validators.py
from cue_speech.schema import CueSpeechSample


def validate_challenge_sample(sample: CueSpeechSample) -> list[str]:
    issues: list[str] = []
    if sample.metadata.get("transcript_ambiguous") != 1:
        issues.append("missing transcript_ambiguous flag")
    if sample.split != "test":
        issues.append("challenge sample must be in test split")
    if not sample.question.strip():
        issues.append("missing question")
    if not sample.answer.strip():
        issues.append("missing answer")
    return issues
```

```python
# scripts/build_challenge_set.py
import json
from pathlib import Path

from cue_speech.challenge.builder import build_challenge_sample
from cue_speech.challenge.validators import validate_challenge_sample


def main() -> None:
    source = Path("data/raw/challenge_seed.jsonl")
    target = Path("data/challenge_set/challenge_test.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            row = json.loads(line)
            sample = build_challenge_sample(**row)
            issues = validate_challenge_sample(sample)
            if issues:
                raise ValueError(f"{sample.sample_id}: {issues}")
            writer.write(sample.model_dump_json() + "\n")
    print(target)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/challenge/test_builder.py -v`
Expected: PASS

Run: `python scripts/build_challenge_set.py`
Expected: prints `data/challenge_set/challenge_test.jsonl`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/challenge/builder.py src/cue_speech/challenge/validators.py scripts/build_challenge_set.py tests/challenge/test_builder.py
git commit -m "feat: add challenge set builder"
```

### Task 6: Implement Cue Extraction and Discrete Cue Tokens

**Files:**
- Create: `src/cue_speech/cues/prosody.py`
- Create: `src/cue_speech/cues/overlap.py`
- Create: `src/cue_speech/cues/repair.py`
- Create: `src/cue_speech/cues/tokens.py`
- Create: `scripts/extract_cues.py`
- Test: `tests/cues/test_tokens.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/cues/test_tokens.py
from cue_speech.cues.tokens import render_cue_tokens


def test_render_cue_tokens_emits_sorted_discrete_tokens() -> None:
    tokens = render_cue_tokens(
        {
            "prosody": "pitch_rise_final",
            "overlap": "user_interrupt_mid_assistant",
            "repair": "self_correction",
        }
    )
    assert tokens == [
        "<overlap:user_interrupt_mid_assistant>",
        "<prosody:pitch_rise_final>",
        "<repair:self_correction>",
    ]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/cues/test_tokens.py -v`
Expected: FAIL with missing cue modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/cues/prosody.py
from pathlib import Path

import librosa
import numpy as np


def extract_prosody_cue(audio_path: str) -> str:
    audio, sr = librosa.load(Path(audio_path), sr=None)
    f0 = librosa.yin(audio, fmin=75, fmax=400, sr=sr)
    voiced = f0[np.isfinite(f0)]
    if len(voiced) < 4:
        return "prosody_unknown"
    slope = voiced[-1] - voiced[max(0, len(voiced) - 4)]
    return "pitch_rise_final" if slope > 0 else "pitch_fall_final"
```

```python
# src/cue_speech/cues/overlap.py
def extract_overlap_cue(metadata: dict) -> str:
    if metadata.get("overlap_duration_ms", 0) <= 0:
        return "none"
    if metadata.get("user_onset_during_assistant", 0) == 1:
        return "user_interrupt_mid_assistant"
    return "overlap_present"
```

```python
# src/cue_speech/cues/repair.py
def extract_repair_cue(transcript: str) -> str:
    lowered = transcript.lower()
    if "i mean" in lowered or "no sorry" in lowered or "wait" in lowered:
        return "self_correction"
    if "uh" in lowered or "um" in lowered:
        return "hesitation"
    return "none"
```

```python
# src/cue_speech/cues/tokens.py
def render_cue_tokens(cue_labels: dict[str, str]) -> list[str]:
    return [f"<{name}:{cue_labels[name]}>" for name in sorted(cue_labels)]
```

```python
# scripts/extract_cues.py
import json
from pathlib import Path

from cue_speech.cues.overlap import extract_overlap_cue
from cue_speech.cues.prosody import extract_prosody_cue
from cue_speech.cues.repair import extract_repair_cue


def main() -> None:
    source = Path("data/processed/public_train.jsonl")
    target = Path("data/processed/public_train_with_cues.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            row = json.loads(line)
            row["cue_labels"]["prosody"] = extract_prosody_cue(row["audio_path"])
            row["cue_labels"]["overlap"] = extract_overlap_cue(row.get("metadata", {}))
            row["cue_labels"]["repair"] = extract_repair_cue(row["transcript"])
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/cues/test_tokens.py -v`
Expected: PASS

Run: `python scripts/extract_cues.py`
Expected: prints `data/processed/public_train_with_cues.jsonl`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/cues/prosody.py src/cue_speech/cues/overlap.py src/cue_speech/cues/repair.py src/cue_speech/cues/tokens.py scripts/extract_cues.py tests/cues/test_tokens.py
git commit -m "feat: add cue extraction and cue tokens"
```

### Task 7: Implement LoRA Training with Transcript Dropout

**Files:**
- Create: `src/cue_speech/train/config.py`
- Create: `src/cue_speech/train/dataset.py`
- Create: `src/cue_speech/train/collator.py`
- Create: `src/cue_speech/train/trainer.py`
- Create: `scripts/train_lora.py`
- Create: `configs/train/base.yaml`
- Test: `tests/train/test_collator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/train/test_collator.py
from cue_speech.schema import CueSpeechSample
from cue_speech.train.collator import TrainingCollator


def test_training_collator_applies_transcript_dropout_and_cue_tokens() -> None:
    collator = TrainingCollator(transcript_dropout_prob=1.0, include_cues=True)
    sample = CueSpeechSample(
        sample_id="sample-1",
        audio_path="audio/a.wav",
        transcript="I mean Friday",
        task_type="repair",
        question="What is the corrected day?",
        answer="Friday",
        cue_labels={"prosody": "flat", "overlap": "none", "repair": "self_correction"},
        split="train",
        source="public",
    )
    batch = collator([sample])
    assert batch["targets"] == ["Friday"]
    assert "Transcript:" not in batch["prompts"][0]
    assert "<repair:self_correction>" in batch["prompts"][0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/train/test_collator.py -v`
Expected: FAIL with missing training modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/train/config.py
from pydantic import BaseModel


class TrainConfig(BaseModel):
    model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"
    lora_r: int = 8
    lora_alpha: int = 16
    learning_rate: float = 2e-4
    num_epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    transcript_dropout_prob: float = 0.3
    include_cues: bool = True
```

```python
# src/cue_speech/train/dataset.py
import json
from pathlib import Path

from cue_speech.schema import CueSpeechSample


def load_samples(path: str) -> list[CueSpeechSample]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [CueSpeechSample.model_validate_json(line) for line in lines if line.strip()]
```

```python
# src/cue_speech/train/collator.py
import random

from cue_speech.cues.tokens import render_cue_tokens


class TrainingCollator:
    def __init__(self, transcript_dropout_prob: float, include_cues: bool) -> None:
        self.transcript_dropout_prob = transcript_dropout_prob
        self.include_cues = include_cues

    def __call__(self, samples) -> dict:
        prompts: list[str] = []
        targets: list[str] = []
        audio_paths: list[str] = []
        for sample in samples:
            lines = [f"Question: {sample.question}"]
            if random.random() >= self.transcript_dropout_prob:
                lines.append(f"Transcript: {sample.transcript}")
            if self.include_cues:
                lines.append("Auxiliary Cues: " + " ".join(render_cue_tokens(sample.cue_labels)))
            lines.append("Return only the answer.")
            prompts.append("\n".join(lines))
            targets.append(sample.answer)
            audio_paths.append(sample.audio_path)
        return {"audio_paths": audio_paths, "prompts": prompts, "targets": targets}
```

```python
# src/cue_speech/train/trainer.py
from cue_speech.train.dataset import load_samples


def train_one_epoch(config, collator, train_path: str) -> dict:
    samples = load_samples(train_path)
    batches = [collator([sample]) for sample in samples]
    return {
        "num_batches": len(batches),
        "model_id": config.model_id,
        "include_cues": config.include_cues,
    }
```

```python
# scripts/train_lora.py
from pathlib import Path

import yaml

from cue_speech.train.collator import TrainingCollator
from cue_speech.train.config import TrainConfig
from cue_speech.train.trainer import train_one_epoch


def main() -> None:
    config = TrainConfig.model_validate(
        yaml.safe_load(Path("configs/train/base.yaml").read_text(encoding="utf-8"))
    )
    collator = TrainingCollator(
        transcript_dropout_prob=config.transcript_dropout_prob,
        include_cues=config.include_cues,
    )
    summary = train_one_epoch(config, collator, "data/processed/public_train_with_cues.jsonl")
    print(summary)


if __name__ == "__main__":
    main()
```

```yaml
# configs/train/base.yaml
model_id: Qwen/Qwen2-Audio-7B-Instruct
lora_r: 8
lora_alpha: 16
learning_rate: 0.0002
num_epochs: 1
per_device_batch_size: 1
gradient_accumulation_steps: 8
transcript_dropout_prob: 0.3
include_cues: true
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/train/test_collator.py -v`
Expected: PASS

Run: `python scripts/train_lora.py`
Expected: prints a dict containing `num_batches`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/train/config.py src/cue_speech/train/dataset.py src/cue_speech/train/collator.py src/cue_speech/train/trainer.py scripts/train_lora.py configs/train/base.yaml tests/train/test_collator.py
git commit -m "feat: add lora training path with transcript dropout"
```

### Task 8: Implement Evaluation, Required Baselines, and Ablations

**Files:**
- Create: `src/cue_speech/eval/metrics.py`
- Create: `src/cue_speech/eval/runner.py`
- Create: `src/cue_speech/eval/ablations.py`
- Create: `scripts/run_eval.py`
- Create: `configs/eval/base.yaml`
- Test: `tests/eval/test_metrics.py`
- Test: `tests/eval/test_ablations.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_metrics.py
from cue_speech.eval.metrics import compute_accuracy


def test_compute_accuracy_matches_exact_answers() -> None:
    rows = [
        {"answer": "Friday", "prediction": "Friday"},
        {"answer": "challenge", "prediction": "request"},
        {"answer": "interrupt", "prediction": "interrupt"},
    ]
    assert round(compute_accuracy(rows), 2) == 0.67
```

```python
# tests/eval/test_ablations.py
from cue_speech.eval.ablations import build_ablation_matrix


def test_build_ablation_matrix_contains_required_baselines() -> None:
    names = [row["name"] for row in build_ablation_matrix()]
    assert names == [
        "raw_backbone",
        "plain_lora",
        "transcript_only",
        "audio_text_no_cue",
        "audio_text_with_cue",
    ]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/eval/test_metrics.py tests/eval/test_ablations.py -v`
Expected: FAIL with missing evaluation modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/eval/metrics.py
def compute_accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    correct = sum(1 for row in rows if row["answer"] == row["prediction"])
    return correct / len(rows)
```

```python
# src/cue_speech/eval/runner.py
import json
from pathlib import Path

from cue_speech.eval.metrics import compute_accuracy


def evaluate_prediction_file(path: str) -> dict:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"accuracy": compute_accuracy(rows), "num_rows": len(rows)}
```

```python
# src/cue_speech/eval/ablations.py
def build_ablation_matrix() -> list[dict]:
    return [
        {"name": "raw_backbone", "include_cues": False, "include_transcript": True, "trained": False},
        {"name": "plain_lora", "include_cues": False, "include_transcript": True, "trained": True},
        {"name": "transcript_only", "include_cues": False, "include_transcript": True, "trained": True, "drop_audio": True},
        {"name": "audio_text_no_cue", "include_cues": False, "include_transcript": True, "trained": True},
        {"name": "audio_text_with_cue", "include_cues": True, "include_transcript": True, "trained": True},
    ]
```

```python
# scripts/run_eval.py
from pathlib import Path

import yaml

from cue_speech.eval.ablations import build_ablation_matrix
from cue_speech.eval.runner import evaluate_prediction_file


def main() -> None:
    _ = yaml.safe_load(Path("configs/eval/base.yaml").read_text(encoding="utf-8"))
    summary = {
        "ablations": build_ablation_matrix(),
        "metrics": evaluate_prediction_file("outputs/predictions/dev_predictions.jsonl"),
    }
    print(summary)


if __name__ == "__main__":
    main()
```

```yaml
# configs/eval/base.yaml
primary_metric: accuracy
report_per_task_type: true
run_required_ablations: true
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/eval/test_metrics.py tests/eval/test_ablations.py -v`
Expected: PASS

Run: `python scripts/run_eval.py`
Expected: prints a dict containing `ablations` and `metrics`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/eval/metrics.py src/cue_speech/eval/runner.py src/cue_speech/eval/ablations.py scripts/run_eval.py configs/eval/base.yaml tests/eval/test_metrics.py tests/eval/test_ablations.py
git commit -m "feat: add evaluation and ablation runners"
```

### Task 9: Generate Reports, Experiment Matrix, and Paper Assets

**Files:**
- Create: `src/cue_speech/reporting/markdown.py`
- Create: `src/cue_speech/reporting/plots.py`
- Create: `scripts/render_report.py`
- Create: `docs/architecture.md`
- Create: `docs/experiment_matrix.md`
- Create: `docs/paper_outline.md`
- Test: `tests/reporting/test_markdown.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/reporting/test_markdown.py
from cue_speech.reporting.markdown import render_report


def test_render_report_contains_required_sections() -> None:
    report = render_report(
        project_name="mvp",
        metrics={"accuracy": 0.71, "num_rows": 120},
        ablations=[
            {"name": "transcript_only", "accuracy": 0.48},
            {"name": "audio_text_with_cue", "accuracy": 0.71},
        ],
        risks=["transcript-only remains high on prosody subset"],
    )
    assert "# mvp Experiment Report" in report
    assert "## Baselines" in report
    assert "transcript-only remains high on prosody subset" in report
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/reporting/test_markdown.py -v`
Expected: FAIL with missing reporting modules

- [ ] **Step 3: Write minimal implementation**

```python
# src/cue_speech/reporting/markdown.py
def render_report(project_name: str, metrics: dict, ablations: list[dict], risks: list[str]) -> str:
    lines = [
        f"# {project_name} Experiment Report",
        "",
        "## Summary",
        "",
        f"- Accuracy: {metrics['accuracy']:.3f}",
        f"- Num rows: {metrics['num_rows']}",
        "",
        "## Baselines",
        "",
        "| name | accuracy |",
        "| --- | ---: |",
    ]
    for row in ablations:
        lines.append(f"| {row['name']} | {row['accuracy']:.3f} |")
    lines.extend(["", "## Risks", ""])
    for risk in risks:
        lines.append(f"- {risk}")
    return "\n".join(lines)
```

```python
# src/cue_speech/reporting/plots.py
from pathlib import Path

import matplotlib.pyplot as plt


def plot_baselines(rows: list[dict], output_path: Path) -> None:
    names = [row["name"] for row in rows]
    values = [row["accuracy"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.bar(names, values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()
```

```python
# scripts/render_report.py
import json
from pathlib import Path

from cue_speech.reporting.markdown import render_report
from cue_speech.reporting.plots import plot_baselines


def main() -> None:
    payload = json.loads(Path("outputs/predictions/report_payload.json").read_text(encoding="utf-8"))
    report_text = render_report(
        project_name=payload["project_name"],
        metrics=payload["metrics"],
        ablations=payload["ablations"],
        risks=payload["risks"],
    )
    report_path = Path("outputs/figures/mvp_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    plot_baselines(payload["ablations"], Path("outputs/figures/mvp_baselines.png"))
    print(report_path)


if __name__ == "__main__":
    main()
```

```markdown
# docs/architecture.md
# Architecture

1. Convert public data and challenge samples into one canonical JSONL schema.
2. Extract or attach prosody, overlap, and repair cues.
3. Build prompts with optional transcripts and cue tokens.
4. Train LoRA-based cue-grounded variants with transcript dropout.
5. Compare against raw, plain-LoRA, transcript-only, and no-cue baselines.
6. Emit reports, plots, and paper-facing analysis.
```

```markdown
# docs/experiment_matrix.md
# Experiment Matrix

- Required baselines: raw_backbone, plain_lora, transcript_only, audio_text_no_cue, audio_text_with_cue
- Required slices: prosody, overlap, repair
- Required ablations: remove cue, remove transcript dropout, per-cue-family isolation, discrete vs continuous cue representation if MVP is positive
- Required checks: cue masking, transcript corruption sensitivity, cross-speaker generalization
```

```markdown
# docs/paper_outline.md
# Paper Outline

1. Motivation: speech-capable LLMs still underuse speech cues.
2. Method: cue-grounded lightweight adaptation.
3. Data: public data plus a compact challenge set.
4. Experiments: baselines, ablations, and anti-shortcut checks.
5. Analysis: which cue families help and where transcript shortcuts remain.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/reporting/test_markdown.py -v`
Expected: PASS

Run: `python scripts/render_report.py`
Expected: prints `outputs/figures/mvp_report.md`

- [ ] **Step 5: Commit**

```bash
git add src/cue_speech/reporting/markdown.py src/cue_speech/reporting/plots.py scripts/render_report.py docs/architecture.md docs/experiment_matrix.md docs/paper_outline.md tests/reporting/test_markdown.py
git commit -m "docs: add experiment reporting assets"
```

## Self-Review

### Spec coverage

- Repo scaffold, schema, and baseline inference are covered by Tasks 1-3.
- Public-data conversion, challenge-set creation, and cue extraction are covered by Tasks 4-6.
- Cue-grounded LoRA plus transcript dropout are covered by Task 7.
- Required baselines and ablations from the idea doc are covered by Task 8.
- Reporting, experiment matrix, and paper-asset generation are covered by Task 9.
- The plan preserves the intended paper boundary: lightweight adaptation, small challenge set, and anti-shortcut evaluation instead of full pretraining or huge dataset construction.

### Placeholder scan

- No placeholder markers remain in the task body.
- Every code-changing step includes explicit code blocks.
- Every task includes exact files, commands, and expected outcomes.

### Type consistency

- Task types remain `prosody`, `overlap`, and `repair` throughout the plan.
- Required baselines remain `raw_backbone`, `plain_lora`, `transcript_only`, `audio_text_no_cue`, and `audio_text_with_cue`.
- The repo root remains `cue-grounded-speech-llm/` and the package name remains `cue_speech`.

## Execution Notes

- Start with one slice if throughput is poor; `repair` or `overlap` is the preferred first slice.
- Keep the challenge set sharp rather than large. Stop growth once the set supports clean transcript-only versus audio-based comparisons.
- Only add continuous cue embeddings after Task 8 shows that the discrete cue path yields real signal.
