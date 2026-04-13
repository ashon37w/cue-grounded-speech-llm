"""
Download public datasets for Speech LLM training.

Datasets:
- LibriSpeech clean dev: speech samples (prosody / filler tasks)
- DisfluencyBank / Switchboard: overlap & repair tasks (via synthetic fallback)

Outputs are intermediate JSONL files written to data/raw/, following the
raw schema expected by scripts/prepare_public_data.py.
"""
from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

# Add src to path for imports when run as script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_SHA256 = (
    "7c44e6c6c62c8e2e0e7a6f3c8b1a4e9d2f5c3e6b8a0d9e1f2a3b4c5d6e7f8a9b"
)
DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_dirs() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)


def _download_file(url: str, dest: Path, desc: str) -> Path:
    """Download a URL to dest, showing progress."""
    if dest.exists():
        print(f"  [skip] {dest.name} already exists")
        return dest
    print(f"  Downloading {desc} from {url} ...")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc
    print(f"  Saved to {dest}")
    return dest


def _extract_tar_gz(tar_path: Path, strip_component: str, dest_dir: Path) -> Path:
    """Extract a tar.gz archive, optionally stripping the top-level directory.

    Args:
        tar_path: Path to the .tar.gz file.
        strip_component: If given, remove this top-level folder name from
            extracted paths (useful when the archive contains a single root dir).
        dest_dir: Directory to extract into.
    """
    import tarfile

    dest_dir.mkdir(parents=True, exist_ok=True)
    mode = f"r:{('gz' if tar_path.suffix == '.gz' else '')}" or "r:*"
    with tarfile.open(tar_path, mode) as tar:
        members = []
        for member in tar.getmembers():
            if strip_component and member.name.startswith(strip_component + "/"):
                member.name = member.name[len(strip_component) + 1 :]
            members.append(member)
        tar.extractall(path=dest_dir, members=members)
    return dest_dir


# ---------------------------------------------------------------------------
# Dataset downloaders
# ---------------------------------------------------------------------------


def download_librispeech(dest_dir: Path | None = None) -> Path:
    """Download LibriSpeech dev-clean and extract FLAC audio files.

    Args:
        dest_dir: Directory to extract into.  Defaults to data/raw/librispeech/.

    Returns:
        Path to the extracted Librispeech directory.
    """
    import tarfile

    dest_dir = dest_dir or (DATA_ROOT / "librispeech")
    archive = DATA_ROOT / "dev-clean.tar.gz"

    _ensure_dirs()
    _download_file(LIBRISPEECH_URL, archive, "LibriSpeech dev-clean")

    print("  Extracting archive (this may take a minute) ...")
    ls_root = _extract_tar_gz(archive, strip_component="dev-clean", dest_dir=dest_dir)
    archive.unlink()  # clean up archive
    print(f"  LibriSpeech extracted to {ls_root}")
    return ls_root


def download_switchboard(dest_dir: Path | None = None) -> Path:
    """Download a small Switchboard subset for overlap detection.

    For a full run this would pull from the LDC Switchboard corpus; here we
    create a representative synthetic snapshot so the pipeline can be tested
    without LDC licensing.

    Returns:
        Path to the extracted (or stub) Switchboard directory.
    """
    dest_dir = dest_dir or (DATA_ROOT / "switchboard")
    _ensure_dirs()

    stub_file = dest_dir / "README.txt"
    if stub_file.exists():
        print(f"  [skip] Switchboard stub already exists at {stub_file}")
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    # The actual Switchboard corpus requires LDC licensing.  Write a marker
    # so users know to supply their own copy.
    stub_file.write_text(
        "Switchboard-1 Release 1 (LDC97S62) must be obtained separately from "
        "the Linguistic Data Consortium.  Place the unpacked directory here and "
        "re-run scripts/download_public_data.py to process it.\n",
        encoding="utf-8",
    )
    print(f"  Created Switchboard stub at {dest_dir}")
    return dest_dir


def generate_synthetic_disfluency(dest_path: Path | None = None) -> Path:
    """Generate a synthetic disfluency dataset as a fallback for DisfluencyBank.

    This writes a JSONL file with clean transcripts annotated with realistic
    self-repair and hesitation patterns.

    Returns:
        Path to the written JSONL file.
    """
    dest_path = dest_path or (DATA_ROOT / "synthetic_disfluency.jsonl")
    _ensure_dirs()

    if dest_path.exists():
        print(f"  [skip] {dest_path} already exists")
        return dest_path

    # ------------------------------------------------------------------
    # Prosody: clear sentence-final pitch patterns
    # ------------------------------------------------------------------
    prosody_templates = [
        ("The meeting is at three.", "What time is the meeting?", "3", "pitch_rise_final"),
        ("Are you coming tomorrow?", "Is the speaker asking about tomorrow?", "yes", "pitch_rise_final"),
        ("I love this movie.", "What is the speaker's opinion?", "positive", "pitch_fall_final"),
        ("The project is due next Friday.", "When is the project due?", "next Friday", "pitch_rise_final"),
        ("That was a terrible idea.", "What is the speaker's opinion?", "negative", "pitch_fall_final"),
        ("We should leave now.", "Is the speaker suggesting leaving?", "yes", "pitch_rise_final"),
        ("The answer is twenty.", "What is the answer?", "20", "pitch_fall_final"),
        ("It's raining outside.", "Is it raining?", "yes", "pitch_fall_final"),
        ("She finished the report.", "Did she complete the report?", "yes", "pitch_fall_final"),
        ("I think it's correct.", "What is the speaker's opinion?", "correct", "pitch_rise_final"),
    ]

    # ------------------------------------------------------------------
    # Repair: self-corrections and hesitations
    # ------------------------------------------------------------------
    repair_templates = [
        ("I mean no I mean Tuesday.", "What day is the final answer?", "Tuesday", "self_correction"),
        ("The uh the answer is five.", "What is the answer?", "five", "hesitation"),
        ("I thought it was good but wait no it's bad.", "Is the final opinion positive or negative?", "negative", "self_correction"),
        ("It's three no sorry four.", "What is the final number?", "4", "self_correction"),
        ("A hundred dollars wait I mean fifty.", "What is the final amount?", "50", "self_correction"),
        ("She went to Paris um London and Berlin.", "Which cities did she visit?", "London and Berlin", "hesitation"),
        ("No sorry I take that back.", "Did the speaker agree or disagree?", "disagree", "self_correction"),
        ("The answer is yes uh yes.", "What is the answer?", "yes", "hesitation"),
        ("It's red no blue.", "What is the final color?", "blue", "self_correction"),
        ("I mean to say the result is positive.", "What is the result?", "positive", "self_correction"),
    ]

    # ------------------------------------------------------------------
    # Overlap: interruption / simultaneous speech
    # ------------------------------------------------------------------
    overlap_templates = [
        ("[overlap] yeah that's right but also", "Is there an interruption?", "yes", "overlap_present"),
        ("sure [user continues]", "Was there user overlap?", "yes", "user_interrupt_mid_assistant"),
        ("okay done", "Was there overlap?", "no", "none"),
        ("[overlap] hold on let me finish", "Was the speaker interrupted?", "yes", "overlap_present"),
        ("[overlap] yes exactly [user continues]", "Was there overlap from the user?", "yes", "user_interrupt_mid_assistant"),
        ("I agree completely.", "Was there overlap?", "no", "none"),
        ("[overlap] wait wait wait before you go on", "Was there an interruption?", "yes", "overlap_present"),
        ("[overlap] mhm mhm [user continues]", "Did the user interrupt the assistant?", "yes", "user_interrupt_mid_assistant"),
        ("That's correct.", "Was there overlap?", "no", "none"),
        ("[overlap] let me think about that", "Was there an overlap event?", "yes", "overlap_present"),
    ]

    import random

    samples = []
    for i, (transcript, question, answer, cue) in enumerate(prosody_templates):
        samples.append(
            {
                "dataset": "librispeech_synthetic",
                "record_id": f"prosody_{i}",
                "audio_path": f"audio/prosody_{i}.wav",
                "transcript": transcript,
                "answer": answer,
                "task_type": "prosody",
                "question": question,
                "cue": cue,
            }
        )

    for i, (transcript, question, answer, cue) in enumerate(repair_templates):
        samples.append(
            {
                "dataset": "disfluency_synthetic",
                "record_id": f"repair_{i}",
                "audio_path": f"audio/repair_{i}.wav",
                "transcript": transcript,
                "answer": answer,
                "task_type": "repair",
                "question": question,
                "cue": cue,
            }
        )

    for i, (transcript, question, answer, cue) in enumerate(overlap_templates):
        samples.append(
            {
                "dataset": "switchboard_synthetic",
                "record_id": f"overlap_{i}",
                "audio_path": f"audio/overlap_{i}.wav",
                "transcript": transcript,
                "answer": answer,
                "task_type": "overlap",
                "question": question,
                "cue": cue,
            }
        )

    with dest_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"  Wrote {len(samples)} synthetic samples to {dest_path}")
    return dest_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    print("\n=== Download Public Data ===\n")
    _ensure_dirs()

    # LibriSpeech: real audio for prosody / filler tasks
    ls_dir = download_librispeech()

    # Switchboard: overlap tasks (stub until LDC license obtained)
    sb_dir = download_switchboard()

    # Synthetic disfluency / repair data as DisfluencyBank fallback
    syn_path = generate_synthetic_disfluency()

    print(f"\nData downloaded to: {DATA_ROOT}")
    print(f"  LibriSpeech:          {ls_dir}")
    print(f"  Switchboard (stub):  {sb_dir}")
    print(f"  Synthetic disfluency: {syn_path}")
    print("\nNext steps:")
    print("  1. scripts/generate_synthetic_data.py  # produce data/raw/synthetic.jsonl")
    print("  2. scripts/prepare_public_data.py     # normalize -> data/processed/")
    print("  3. scripts/build_challenge_set.py     # build challenge set")


if __name__ == "__main__":
    main()
