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
