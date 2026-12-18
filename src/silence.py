"""Detecting a recording made while the microphone delivered only digital silence."""

import wave
from pathlib import Path


def wav_is_silent(path: Path, block_frames: int = 1 << 16) -> bool:
    """Return True if a 16-bit WAV file contains only zero samples.

    Files that are not 16-bit WAV are never reported as silent.
    """
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getsampwidth() != 2:
                return False
            while data := wf.readframes(block_frames):
                if data.count(0) != len(data):
                    return False
            return True
    except (wave.Error, EOFError):
        return False
