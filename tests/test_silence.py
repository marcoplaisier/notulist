"""Tests for detecting a microphone that delivers only digital silence."""

import array
import wave

from silence import wav_is_silent


def pcm(*samples):
    return array.array("h", samples).tobytes()


def write_wav(path, data, sampwidth=2):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(16000)
        wf.writeframes(data)


def test_all_zero_wav_is_silent(tmp_path):
    path = tmp_path / "silent.wav"
    write_wav(path, pcm(*[0] * 50_000))
    assert wav_is_silent(path)


def test_wav_with_faint_noise_is_not_silent(tmp_path):
    path = tmp_path / "quiet.wav"
    write_wav(path, pcm(*[0] * 50_000, 2, -1))
    assert not wav_is_silent(path)


def test_non_wav_file_is_not_reported_silent(tmp_path):
    path = tmp_path / "meeting.mp3"
    path.write_bytes(b"ID3\x00not a wav")
    assert not wav_is_silent(path)
