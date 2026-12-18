"""Tests for the segment timings saved next to a transcript."""

from pathlib import Path

from glossary import Glossary
from transcriber import segments_path, timed_segments


def test_segments_sit_next_to_the_transcript():
    path = Path("/x/transcripts/meeting_2026-12-18_10-01-06.txt")
    assert segments_path(path) == Path("/x/transcripts/meeting_2026-12-18_10-01-06.segments.json")


def test_timings_are_rounded_and_speaker_kept_when_known():
    segments = [
        {"start": 1.23456, "end": 2.5, "text": " Hallo ", "speaker": "SPEAKER_00"},
        {"start": 3, "end": 4, "text": "daar"},
    ]

    assert timed_segments(segments) == [
        {"start": 1.23, "end": 2.5, "speaker": "SPEAKER_00", "text": "Hallo"},
        {"start": 3.0, "end": 4.0, "text": "daar"},
    ]


def test_text_gets_glossary_corrections(tmp_path):
    glossary_file = tmp_path / "glossary.txt"
    glossary_file.write_text("Dias -> DIAS\n")
    glossary = Glossary(glossary_file)

    timed = timed_segments([{"start": 0, "end": 1, "text": "Dias werkt"}], glossary)

    assert timed[0]["text"] == "DIAS werkt"
