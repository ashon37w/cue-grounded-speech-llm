from dataclasses import dataclass, field
from typing import Protocol, Optional


class SpeechBackbone(Protocol):
    def generate(self, audio_paths: list[str], prompts: list[str]) -> list[str]:
        ...


@dataclass(frozen=True)
class BackboneConfig:
    """Configuration for speech model backbone."""

    model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"
    device: str = "cuda"
    dtype: str = "bfloat16"
    lora_r: int = field(default=8, compare=False)
    lora_alpha: int = field(default=16, compare=False)
    use_8bit: bool = field(default=False, compare=False)
    use_4bit: bool = field(default=False, compare=False)
