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
