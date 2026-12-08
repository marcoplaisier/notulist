"""Cohere Transcribe 2.0 backend for Notulist.

Runs CohereLabs/cohere-transcribe-2.0 (or -nano) locally through transformers
and returns Whisper-style segments ({"start", "end", "text"}) built from the
model's word timestamps, so diarization and glossary corrections keep working.
"""

import os
from pathlib import Path
from typing import ClassVar

import numpy as np

SAMPLE_RATE = 16000
# Long recordings are fed to the model in windows of this length, so a meeting
# of an hour does not have to fit on the GPU in one batch.
WINDOW_SECONDS = 300
# Window cuts are moved to the quietest spot within this many seconds.
CUT_SEARCH_SECONDS = 5
# A new segment starts after sentence-ending punctuation or a pause this long.
PAUSE_SECONDS = 0.8
MAX_SEGMENT_SECONDS = 30.0


def load_audio(audio_path: Path) -> np.ndarray:
    """Load an audio file as 16 kHz mono float32."""
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = AF.resample(torch.from_numpy(audio), sr, SAMPLE_RATE).numpy()
    return audio


def _window_bounds(audio: np.ndarray) -> list[tuple]:
    """Split audio into windows, cutting each at its quietest nearby point."""
    window = WINDOW_SECONDS * SAMPLE_RATE
    search = CUT_SEARCH_SECONDS * SAMPLE_RATE
    frame = SAMPLE_RATE // 50  # 20 ms energy frames
    bounds, start = [], 0
    while len(audio) - start > window:
        lo = start + window - search
        region = audio[lo : start + window + search]
        n = len(region) // frame
        energy = (region[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
        cut = lo + int(energy.argmin()) * frame
        bounds.append((start, cut))
        start = cut
    bounds.append((start, len(audio)))
    return bounds


def words_to_segments(words: list[dict]) -> list[dict]:
    """Group timed words into sentence-like segments.

    A segment ends at sentence punctuation, a long pause, the length cap, or,
    when words carry a "speaker", wherever the speaker changes. Segments then
    carry that speaker too.
    """
    segments, current = [], []

    def flush():
        if current:
            segment = {
                "start": current[0]["start"],
                "end": current[-1]["end"],
                "text": " ".join(w["text"] for w in current),
            }
            if "speaker" in current[0]:
                segment["speaker"] = current[0]["speaker"]
            segments.append(segment)
            current.clear()

    for word in words:
        if current and (
            word["start"] - current[-1]["end"] > PAUSE_SECONDS
            or word["end"] - current[0]["start"] > MAX_SEGMENT_SECONDS
            or word.get("speaker") != current[-1].get("speaker")
        ):
            flush()
        current.append(word)
        if word["text"].rstrip().endswith((".", "?", "!")):
            flush()
    flush()
    return segments


class CohereASR:
    """Wraps a Cohere Transcribe 2.0 model."""

    MODELS: ClassVar[dict[str, str]] = {
        "cohere-2.0": "CohereLabs/cohere-transcribe-2.0",
        "cohere-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    }

    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_id = self.MODELS[model_name]
        self.device = device
        self.processor = None
        self.model = None

    def load(self) -> None:
        # transformers otherwise fetches optional speed-up kernels from the Hub
        # on every load: hundreds of API calls (rate limits) and an untrusted-
        # publisher error for some of them. The built-in PyTorch ops suffice.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "Cohere Transcribe needs transformers: run uv sync"
            ) from e

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, device_map=self.device, dtype=dtype
        )

    def transcribe(self, audio_path: Path, language: str | None = None) -> list[dict]:
        """Transcribe a file and return segments with start, end and text."""
        return words_to_segments(self.transcribe_words(audio_path, language))

    def transcribe_words(
        self, audio_path: Path, language: str | None = None
    ) -> list[dict]:
        """Transcribe a file and return its words with start, end and text."""
        if self.model is None:
            self.load()

        audio = load_audio(audio_path)
        bounds = _window_bounds(audio)
        words = []
        for i, (start, end) in enumerate(bounds, 1):
            offset = start / SAMPLE_RATE
            print(
                f"  Window {i}/{len(bounds)}: {offset:.0f}s - {end / SAMPLE_RATE:.0f}s"
            )
            for word in self._transcribe_window(audio[start:end], language):
                ws, we = word["timestamp"]
                words.append(
                    {"start": ws + offset, "end": we + offset, "text": word["text"]}
                )
        return words

    def _transcribe_window(self, audio: np.ndarray, language: str | None) -> list[dict]:
        import torch

        inputs = self.processor.apply_transcription_request(audio, language=language)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, return_alignment_logits=True)
        texts = self.processor.decode(
            outputs.sequences,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        timestamps = self.processor.align_word_timestamps(
            texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        return timestamps[0]["chunks"]
