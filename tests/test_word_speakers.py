"""Tests for word-level speaker assignment and speaker-aware segmenting."""

from cohere_asr import words_to_segments
from diarizer import assign_speakers_to_words


def word(start, end, text):
    return {"start": start, "end": end, "text": text}


def test_word_takes_speaker_with_most_overlap():
    segments = [(0.0, 1.2, "A"), (1.2, 3.0, "B")]
    words = [word(0.0, 0.5, "hallo"), word(1.0, 1.6, "daar")]

    labelled = assign_speakers_to_words(segments, words)

    assert [w["speaker"] for w in labelled] == ["A", "B"]


def test_word_in_gap_takes_nearest_labelled_word():
    segments = [(0.0, 1.0, "A"), (5.0, 6.0, "B")]
    words = [
        word(0.2, 0.8, "een"),
        word(1.1, 1.4, "twee"),  # just after A
        word(4.6, 4.9, "drie"),  # just before B
        word(5.2, 5.8, "vier"),
    ]

    labelled = assign_speakers_to_words(segments, words)

    assert [w["speaker"] for w in labelled] == ["A", "A", "B", "B"]


def test_no_diarization_leaves_words_unknown():
    labelled = assign_speakers_to_words([], [word(0.0, 1.0, "test")])

    assert labelled[0]["speaker"] == "UNKNOWN"


def test_segments_split_on_speaker_change_mid_sentence():
    words = [
        {**word(0.0, 0.4, "Zullen"), "speaker": "A"},
        {**word(0.4, 0.8, "we"), "speaker": "A"},
        {**word(0.9, 1.2, "ja,"), "speaker": "B"},
        {**word(1.2, 1.6, "prima."), "speaker": "B"},
    ]

    segments = words_to_segments(words)

    assert [(s["speaker"], s["text"]) for s in segments] == [
        ("A", "Zullen we"),
        ("B", "ja, prima."),
    ]


def test_segments_without_speakers_keep_sentence_grouping():
    words = [word(0.0, 0.5, "Een."), word(0.6, 1.0, "Twee"), word(1.1, 1.5, "drie.")]

    segments = words_to_segments(words)

    assert [s["text"] for s in segments] == ["Een.", "Twee drie."]
    assert all("speaker" not in s for s in segments)
