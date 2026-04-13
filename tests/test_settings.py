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
