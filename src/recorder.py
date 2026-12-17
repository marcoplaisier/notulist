"""Audio recording module for Notulist."""

import array
import math
import pyaudio
import wave
from datetime import datetime
from pathlib import Path
import sys
import os
from contextlib import contextmanager


@contextmanager
def suppress_stderr():
    """Temporarily suppress stderr output (for ALSA/Jack warnings)."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    sys.stderr.flush()
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)


# A microphone that is connected but not actually delivering audio produces
# exact digital silence: every sample is 0. A real microphone, even in a quiet
# room, always has some noise, so "all zeros" is a reliable signal.
SILENCE_WARNING_SECONDS = 3


def chunk_peak(data: bytes) -> int:
    """Return the loudest absolute sample value in a chunk of 16-bit PCM."""
    samples = array.array("h", data)
    return max(map(abs, samples), default=0)


def level_bar(peak: int, width: int = 20) -> str:
    """Render a peak level as a meter on a -60..0 dBFS scale."""
    if peak <= 0:
        filled = 0
    else:
        dbfs = 20 * math.log10(peak / 32768)
        filled = round(width * min(1.0, max(0.0, (dbfs + 60) / 60)))
        filled = max(filled, 1)
    return "[" + "#" * filled + " " * (width - filled) + "]"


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


class AudioRecorder:
    """Handles audio recording from microphone."""

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 1,
        chunk_size: int = 1024,
        audio_format: int = pyaudio.paInt16,
    ):
        """Initialize recorder with audio parameters.

        Args:
            sample_rate: Sample rate in Hz (48000 is widely supported, Whisper will resample)
            channels: Number of audio channels (1=mono, 2=stereo)
            chunk_size: Size of audio chunks to read
            audio_format: PyAudio format (paInt16 = 16-bit)
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio_format = audio_format
        self.frames = []

    def get_device_info(self, device_index: int = None) -> dict:
        """Get information about audio input device.

        Args:
            device_index: Device index, or None for default

        Returns:
            Dictionary with device information
        """
        with suppress_stderr():
            p = pyaudio.PyAudio()
        try:
            if device_index is None:
                device_index = p.get_default_input_device_info()["index"]
            return p.get_device_info_by_index(device_index)
        finally:
            p.terminate()

    def list_devices(self) -> list[dict]:
        """List all available audio input devices.

        Returns:
            List of device info dictionaries
        """
        with suppress_stderr():
            p = pyaudio.PyAudio()
        devices = []
        try:
            for i in range(p.get_device_count()):
                info = p.get_device_info_by_index(i)
                if info["maxInputChannels"] > 0:
                    devices.append({
                        "index": i,
                        "name": info["name"],
                        "channels": info["maxInputChannels"],
                    })
            return devices
        finally:
            p.terminate()

    def record(self, output_path: Path, device_index: int = None) -> None:
        """Record audio until user stops (Ctrl+C).

        Args:
            output_path: Path where to save the WAV file
            device_index: Audio device index, or None for default
        """
        with suppress_stderr():
            p = pyaudio.PyAudio()
        self.frames = []

        try:
            # Get device info
            if device_index is None:
                device_info = p.get_default_input_device_info()
                device_index = device_info["index"]
                device_name = device_info["name"]
            else:
                device_info = p.get_device_info_by_index(device_index)
                device_name = device_info["name"]

            print(f"Using device: {device_name}")
            print(f"Recording to: {output_path}")
            print("Press Ctrl+C to stop recording...\n")

            # Open stream
            stream = p.open(
                format=self.audio_format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=self.chunk_size,
            )

            # Record
            print("Recording started...")
            duration = 0
            heard_sound = False
            warned_silent = False
            second_peak = 0
            chunks_per_second = max(1, self.sample_rate // self.chunk_size)
            try:
                while True:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    self.frames.append(data)
                    duration += self.chunk_size / self.sample_rate

                    peak = chunk_peak(data)
                    second_peak = max(second_peak, peak)
                    if peak:
                        heard_sound = True

                    if (
                        not heard_sound
                        and not warned_silent
                        and duration >= SILENCE_WARNING_SECONDS
                    ):
                        warned_silent = True
                        print(
                            f"\n\n⚠  WARNING: no audio received from '{device_name}' "
                            f"in {SILENCE_WARNING_SECONDS}s (only digital silence).\n"
                            "   The microphone is probably not selected or is muted.\n"
                            "   Press Ctrl+C, fix the input device, and start again.\n",
                            flush=True,
                        )

                    # Print duration and input level every second
                    if len(self.frames) % chunks_per_second == 0:
                        status = "NO INPUT" if not heard_sound else ""
                        print(
                            f"\rRecording: {int(duration)}s {level_bar(second_peak)} {status}   ",
                            end="",
                            flush=True,
                        )
                        second_peak = 0

            except KeyboardInterrupt:
                print(f"\n\nRecording stopped. Duration: {int(duration)}s")

            # Close stream
            stream.stop_stream()
            stream.close()

            # Save to file
            self._save_wav(output_path)
            print(f"Saved to: {output_path}")
            if not heard_sound:
                print(
                    "⚠  WARNING: this recording contains no audio at all; "
                    "the microphone was not delivering sound."
                )

        finally:
            p.terminate()

    def _save_wav(self, output_path: Path) -> None:
        """Save recorded frames to WAV file.

        Args:
            output_path: Path where to save the file
        """
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(self.channels)
            with suppress_stderr():
                wf.setsampwidth(pyaudio.PyAudio().get_sample_size(self.audio_format))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b"".join(self.frames))


def generate_filename(prefix: str = "meeting") -> str:
    """Generate timestamp-based filename.

    Args:
        prefix: Prefix for the filename

    Returns:
        Filename with timestamp (e.g., "meeting_2025-10-16_20-30-45")
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{prefix}_{timestamp}"


if __name__ == "__main__":
    # Simple test mode
    with suppress_stderr():
        recorder = AudioRecorder()

    if len(sys.argv) > 1 and sys.argv[1] == "--list-devices":
        print("Available audio input devices:")
        for device in recorder.list_devices():
            print(f"  [{device['index']}] {device['name']} ({device['channels']} channels)")
    else:
        output_dir = Path(__file__).parent.parent / "audio-files"
        output_dir.mkdir(exist_ok=True)
        filename = generate_filename() + ".wav"
        output_path = output_dir / filename
        recorder.record(output_path)
