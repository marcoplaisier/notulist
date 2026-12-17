"""Tests for detecting a microphone that delivers only digital silence."""

import array
import wave

from recorder import chunk_peak, level_bar, wav_is_silent


def pcm(*samples):
    return array.array("h", samples).tobytes()


def write_wav(path, data, sampwidth=2):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(16000)
        wf.writeframes(data)


def test_chunk_peak_is_zero_for_digital_silence():
    assert chunk_peak(pcm(0, 0, 0, 0)) == 0


def test_chunk_peak_takes_loudest_sample_either_sign():
    assert chunk_peak(pcm(3, -40, 12)) == 40
    assert chunk_peak(pcm(-32768)) == 32768


def test_chunk_peak_of_empty_chunk_is_zero():
    assert chunk_peak(b"") == 0


def test_level_bar_is_empty_for_silence_and_full_at_max():
    assert level_bar(0, width=10) == "[" + " " * 10 + "]"
    assert level_bar(32768, width=10) == "[" + "#" * 10 + "]"


def test_level_bar_shows_quiet_room_noise():
    # A real microphone's noise floor (~-60 dBFS) should still light up the meter.
    assert "#" in level_bar(40, width=10)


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
