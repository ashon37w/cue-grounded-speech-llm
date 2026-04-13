"""Tests for challenge set validators."""

import pytest

from cue_speech.challenge.validators import (
    validate_cue_labels,
    check_transcript_ambiguity,
    check_task_type_balance,
    validate_challenge_set,
    VALID_PROSODY_CUES,
    VALID_OVERLAP_CUES,
    VALID_REPAIR_CUES,
)
from cue_speech.schema import CueSpeechSample


class TestValidateCueLabels:
    def test_valid_cue_labels(self) -> None:
        issues = validate_cue_labels({
            "prosody": "pitch_rise_final",
            "overlap": "none",
            "repair": "none",
        })
        assert issues == []

    def test_missing_required_key(self) -> None:
        issues = validate_cue_labels({
            "prosody": "pitch_rise_final",
            "overlap": "none",
        })
        assert any("missing cue label keys" in i for i in issues)

    def test_invalid_prosody_cue(self) -> None:
        issues = validate_cue_labels({
            "prosody": "invalid_cue",
            "overlap": "none",
            "repair": "none",
        })
        assert any("invalid prosody cue" in i for i in issues)

    def test_invalid_overlap_cue(self) -> None:
        issues = validate_cue_labels({
            "prosody": "pitch_rise_final",
            "overlap": "invalid_cue",
            "repair": "none",
        })
        assert any("invalid overlap cue" in i for i in issues)

    def test_invalid_repair_cue(self) -> None:
        issues = validate_cue_labels({
            "prosody": "pitch_rise_final",
            "overlap": "none",
            "repair": "invalid_cue",
        })
        assert any("invalid repair cue" in i for i in issues)

    def test_extra_key_allowed(self) -> None:
        # Extra keys should not cause errors
        issues = validate_cue_labels({
            "prosody": "pitch_rise_final",
            "overlap": "none",
            "repair": "none",
            "extra_key": "value",
        })
        # Extra keys don't generate errors, only unexpected keys
        unexpected = [i for i in issues if "unexpected" in i]
        assert len(unexpected) == 1


class TestCheckTranscriptAmbiguity:
    def test_answer_in_transcript_is_flagged(self) -> None:
        issues = check_transcript_ambiguity(
            transcript="The answer is red",
            answer="red",
            task_type="prosody",
            cue_labels={"prosody": "pitch_rise_final", "overlap": "none", "repair": "none"},
        )
        assert any("answer" in i and "appears directly" in i for i in issues)

    def test_repair_lacks_correction_markers(self) -> None:
        issues = check_transcript_ambiguity(
            transcript="The answer is red",
            answer="red",
            task_type="repair",
            cue_labels={"prosody": "flat", "overlap": "none", "repair": "self_correction"},
        )
        assert any("self-correction markers" in i for i in issues)

    def test_repair_has_correction_markers(self) -> None:
        issues = check_transcript_ambiguity(
            transcript="I thought it was blue no wait it's red",
            answer="red",
            task_type="repair",
            cue_labels={"prosody": "flat", "overlap": "none", "repair": "self_correction"},
        )
        assert not any("self-correction markers" in i for i in issues)

    def test_overlap_lacks_overlap_markers(self) -> None:
        issues = check_transcript_ambiguity(
            transcript="The answer is complete",
            answer="yes",
            task_type="overlap",
            cue_labels={"prosody": "flat", "overlap": "overlap_present", "repair": "none"},
        )
        assert any("overlap markers" in i for i in issues)

    def test_overlap_has_overlap_markers(self) -> None:
        issues = check_transcript_ambiguity(
            transcript="[overlap] but what about",
            answer="yes",
            task_type="overlap",
            cue_labels={"prosody": "flat", "overlap": "overlap_present", "repair": "none"},
        )
        assert not any("overlap markers" in i for i in issues)


class TestCheckTaskTypeBalance:
    def test_balanced_samples(self) -> None:
        samples = [
            _make_sample("p1", "prosody"),
            _make_sample("p2", "prosody"),
            _make_sample("o1", "overlap"),
            _make_sample("o2", "overlap"),
            _make_sample("r1", "repair"),
            _make_sample("r2", "repair"),
        ]
        result = check_task_type_balance(samples)
        assert result["balanced"] is True
        assert result["total"] == 6

    def test_unbalanced_samples(self) -> None:
        samples = [
            _make_sample("p1", "prosody"),
            _make_sample("o1", "overlap"),
            _make_sample("r1", "repair"),
            _make_sample("r2", "repair"),
            _make_sample("r3", "repair"),
            _make_sample("r4", "repair"),
        ]
        result = check_task_type_balance(samples)
        assert result["balanced"] is False
        assert result["distribution"]["repair"] == 4


class TestValidateChallengeSet:
    def test_valid_challenge_set(self) -> None:
        samples = [
            _make_sample(
                "c1",
                "prosody",
                transcript="The meeting is at four",
                answer="question",
            ),
            _make_sample(
                "c2",
                "repair",
                transcript="I thought it was blue no wait it's red",
                answer="red",
            ),
            _make_sample(
                "c3",
                "overlap",
                transcript="[overlap] but what about",
                answer="yes",
            ),
        ]
        issues = validate_challenge_set(samples)
        # Should only have __balance__ if unbalanced, __size__ if too small
        critical = {k: v for k, v in issues.items() if not k.startswith("__")}
        assert critical == {}


def _make_sample(
    sample_id: str,
    task_type: str,
    transcript: str = "test transcript",
    answer: str = "test",
) -> CueSpeechSample:
    return CueSpeechSample(
        sample_id=sample_id,
        audio_path=f"audio/{sample_id}.wav",
        transcript=transcript,
        task_type=task_type,
        question="Test question?",
        answer=answer,
        cue_labels={
            "prosody": "pitch_rise_final",
            "overlap": "none",
            "repair": "none",
        },
        split="test",
        source="manual",
        metadata={"challenge": 1, "transcript_ambiguous": 1},
    )
