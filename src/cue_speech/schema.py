from typing import Dict, Literal, Optional, Union

from pydantic import BaseModel, Field

TaskType = Literal["prosody", "overlap", "repair"]
Split = Literal["train", "dev", "test"]
SourceType = Literal["public", "synthetic", "manual"]
CueValue = str


class SpeakerMeta(BaseModel):
    lang: str = "zh"
    gender: Optional[str] = None


class CueSpeechSample(BaseModel):
    sample_id: str
    audio_path: str
    transcript: str
    task_type: TaskType
    question: str
    answer: str
    cue_labels: Dict[str, CueValue]
    split: Split
    source: SourceType
    speaker_meta: SpeakerMeta = Field(default_factory=SpeakerMeta)
    transcript_variant: Optional[str] = None
    metadata: Dict[str, Union[str, int, float]] = Field(default_factory=dict)
