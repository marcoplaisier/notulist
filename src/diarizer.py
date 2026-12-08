"""
Speaker diarization module using pyannote.audio.

This module provides speaker identification functionality to segment audio
by different speakers and assign labels to each speech segment.
"""

import os
import warnings
from bisect import bisect_right
from pathlib import Path
from typing import Optional, Dict, List, Tuple

# Set up warning filters BEFORE importing torch or pyannote
# This prevents warnings from showing during import
warnings.filterwarnings('ignore', message='.*TensorFloat-32.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*TF32.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*allow_tf32.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*std.*degrees of freedom.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torchcodec.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*AudioDecoder.*', category=UserWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='pyannote.audio.core.io')

try:
    import torch

    # Configure PyTorch TF32 settings consistently across old and new APIs
    # PyTorch 2.9+ expects both APIs to be set consistently to avoid errors
    # We disable TF32 for numerical stability in audio processing

    # Set old API flags (for backward compatibility)
    if hasattr(torch.backends.cuda, 'matmul'):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, 'allow_tf32'):
        torch.backends.cudnn.allow_tf32 = False

    # Set new API flags (PyTorch 2.9+)
    if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
    if hasattr(torch.backends.cudnn.conv, 'fp32_precision'):
        torch.backends.cudnn.conv.fp32_precision = 'ieee'

    from pyannote.audio import Pipeline
    import soundfile as sf
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False
    Pipeline = None
    torch = None
    sf = None


def assign_speakers_to_words(
    diarization_segments: List[Tuple[float, float, str]], words: List[Dict]
) -> List[Dict]:
    """Label each timed word with a speaker.

    A word gets the speaker whose diarization segment overlaps it most. Words
    that fall in a gap between segments take the speaker of the nearest
    labelled word, so short pauses and trimmed segment edges don't turn into
    UNKNOWN. Words stay UNKNOWN only if no word overlaps any segment.

    Args:
        diarization_segments: (start, end, speaker) tuples
        words: dicts with 'start', 'end' and 'text', in time order

    Returns:
        Copies of the words with a 'speaker' field added
    """
    segments = sorted(diarization_segments)
    starts = [start for start, _, _ in segments]
    speakers: List[Optional[str]] = []
    for word in words:
        best, best_overlap = None, 0.0
        # Segments starting before the word ends; overlapping diarization
        # rarely stacks more than a few deep, so look back a bounded number.
        i = bisect_right(starts, word["end"])
        for start, end, speaker in segments[max(0, i - 10) : i]:
            overlap = min(end, word["end"]) - max(start, word["start"])
            if overlap > best_overlap:
                best, best_overlap = speaker, overlap
        speakers.append(best)

    # Fill gaps from the nearest labelled word in time
    labelled = [i for i, s in enumerate(speakers) if s is not None]
    result = []
    for i, word in enumerate(words):
        speaker = speakers[i]
        if speaker is None and labelled:
            j = bisect_right(labelled, i)
            candidates = [labelled[k] for k in (j - 1, j) if 0 <= k < len(labelled)]
            nearest = min(
                candidates,
                key=lambda c: min(
                    abs(words[c]["end"] - word["start"]),
                    abs(words[c]["start"] - word["end"]),
                ),
            )
            speaker = speakers[nearest]
        result.append({**word, "speaker": speaker or "UNKNOWN"})
    return result


class Diarizer:
    """Handles speaker diarization using pyannote.audio."""

    def __init__(self, auth_token: Optional[str] = None):
        """
        Initialize the diarizer.

        Args:
            auth_token: Hugging Face authentication token. If not provided,
                       will try to read from HF_AUTH_TOKEN environment variable.
        """
        if not PYANNOTE_AVAILABLE:
            raise ImportError(
                "pyannote.audio is not installed. "
                "Install it with: pip install pyannote.audio"
            )

        self.auth_token = auth_token or os.getenv("HF_AUTH_TOKEN")
        if not self.auth_token:
            raise ValueError(
                "Hugging Face authentication token is required for pyannote.audio.\n"
                "Get your token at: https://huggingface.co/settings/tokens\n"
                "Set it as HF_AUTH_TOKEN environment variable or pass it to the constructor."
            )

        self.pipeline: Optional[Pipeline] = None

    def load_pipeline(self, device: str = "cuda") -> None:
        """
        Load the pyannote speaker diarization pipeline.

        Args:
            device: Device to use ('cuda' or 'cpu')
        """
        print(f"Loading speaker diarization pipeline on {device}...")

        try:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self.auth_token
            )

            # Move pipeline to specified device
            import torch
            if device == "cuda" and torch.cuda.is_available():
                self.pipeline.to(torch.device("cuda"))
            else:
                if device == "cuda":
                    print("CUDA not available, falling back to CPU")
                self.pipeline.to(torch.device("cpu"))

            print("Speaker diarization pipeline loaded successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load diarization pipeline: {e}")

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[Tuple[float, float, str]]:
        """
        Perform speaker diarization on an audio file.

        Args:
            audio_path: Path to the audio file
            num_speakers: Optional number of speakers (if known). If None, will be estimated.

        Returns:
            List of tuples (start_time, end_time, speaker_label)
        """
        if self.pipeline is None:
            raise RuntimeError("Pipeline not loaded. Call load_pipeline() first.")

        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        print(f"Performing speaker diarization on: {audio_path.name}")
        if num_speakers:
            print(f"Expected number of speakers: {num_speakers}")
        else:
            print("Number of speakers will be estimated automatically")

        # Load audio as waveform using soundfile (workaround for AudioDecoder issue)
        waveform, sample_rate = sf.read(str(audio_path))

        # Convert to torch tensor and ensure correct shape (channels, samples)
        waveform = torch.from_numpy(waveform.T).float()

        # Ensure waveform has channel dimension
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)

        # Prepare audio dict in the format pyannote expects
        audio_dict = {
            "waveform": waveform,
            "sample_rate": sample_rate
        }

        # Run diarization
        if num_speakers:
            diarization = self.pipeline(audio_dict, num_speakers=num_speakers)
        else:
            diarization = self.pipeline(audio_dict)

        # Extract segments from DiarizeOutput
        # In pyannote 4.x, DiarizeOutput is a dataclass with speaker_diarization attribute
        segments = []

        # Use the exclusive diarization (one speaker at a time) when available:
        # pyannote provides it for aligning speakers with a transcript.
        annotation = getattr(
            diarization, "exclusive_speaker_diarization", None
        ) or diarization.speaker_diarization

        # Iterate using the standard pyannote.core.Annotation API
        for segment, _, speaker in annotation.itertracks(yield_label=True):
            segments.append((segment.start, segment.end, speaker))

        print(f"Identified {len(set(s[2] for s in segments))} unique speakers in {len(segments)} segments")

        return segments

    def format_segments(self, segments: List[Tuple[float, float, str]]) -> Dict[str, List[Tuple[float, float]]]:
        """
        Format diarization segments into a speaker-indexed dictionary.

        Args:
            segments: List of (start, end, speaker) tuples

        Returns:
            Dictionary mapping speaker labels to their time segments
        """
        speaker_segments = {}
        for start, end, speaker in segments:
            if speaker not in speaker_segments:
                speaker_segments[speaker] = []
            speaker_segments[speaker].append((start, end))

        return speaker_segments

    def get_speaker_at_time(self, segments: List[Tuple[float, float, str]], time: float) -> Optional[str]:
        """
        Get the speaker label at a specific time.

        Args:
            segments: List of (start, end, speaker) tuples
            time: Time in seconds

        Returns:
            Speaker label or None if no speaker at that time
        """
        for start, end, speaker in segments:
            if start <= time <= end:
                return speaker
        return None

    def assign_speakers_to_segments(
        self,
        diarization_segments: List[Tuple[float, float, str]],
        transcription_segments: List[Dict]
    ) -> List[Dict]:
        """
        Assign speaker labels to transcription segments.

        Args:
            diarization_segments: Speaker diarization output (start, end, speaker)
            transcription_segments: Whisper transcription segments with 'start', 'end', 'text'

        Returns:
            Transcription segments with added 'speaker' field
        """
        labeled_segments = []

        for segment in transcription_segments:
            # Get the midpoint of the transcription segment
            segment_start = segment.get("start", 0)
            segment_end = segment.get("end", 0)
            midpoint = (segment_start + segment_end) / 2

            # Find the speaker at this midpoint
            speaker = self.get_speaker_at_time(diarization_segments, midpoint)

            # Add speaker to segment
            labeled_segment = segment.copy()
            labeled_segment["speaker"] = speaker if speaker else "UNKNOWN"
            labeled_segments.append(labeled_segment)

        return labeled_segments
