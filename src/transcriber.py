"""Transcription module for Notulist (faster-whisper or Cohere Transcribe)."""

from pathlib import Path
from typing import Optional
from faster_whisper import WhisperModel
import gc
import json
import sys

try:
    from diarizer import Diarizer, assign_speakers_to_words
    DIARIZATION_AVAILABLE = True
except ImportError:
    DIARIZATION_AVAILABLE = False
    Diarizer = None
    assign_speakers_to_words = None

from cohere_asr import CohereASR, words_to_segments

try:
    from glossary import Glossary
    GLOSSARY_AVAILABLE = True
except ImportError:
    GLOSSARY_AVAILABLE = False
    Glossary = None


class Transcriber:
    """Handles audio transcription using faster-whisper."""

    AVAILABLE_MODELS = {
        "tiny": {"size": "~75MB", "speed": "fastest", "quality": "low"},
        "base": {"size": "~140MB", "speed": "fast", "quality": "decent"},
        "small": {"size": "~460MB", "speed": "moderate", "quality": "good"},
        "medium": {"size": "~1.5GB", "speed": "slow", "quality": "high"},
        "large-v3": {"size": "~3GB", "speed": "slowest", "quality": "best"},
        "cohere-2.0": {"size": "~4GB", "speed": "fast", "quality": "best"},
        "cohere-2.0-nano": {"size": "~1GB", "speed": "fastest", "quality": "high"},
    }

    def __init__(
        self,
        model_name: str = "cohere-2.0",
        device: str = "cuda",
        compute_type: str = "float16",
    ):
        """Initialize transcriber with Whisper model.

        Args:
            model_name: Whisper model size (tiny, base, small, medium, large-v3)
            device: Device to use ("cuda" or "cpu")
            compute_type: Computation type ("float16" for GPU, "int8" for CPU)
        """
        if model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Model '{model_name}' not available. "
                f"Choose from: {', '.join(self.AVAILABLE_MODELS.keys())}"
            )

        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.model = None
        self.is_cohere = model_name in CohereASR.MODELS

    def unload_model(self) -> None:
        """Free the speech model and the GPU memory it holds; the next transcription loads it again."""
        self.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def load_model(self) -> None:
        """Load the Whisper model (downloads on first run)."""
        print(f"Loading {self.model_name} model on {self.device}...")
        model_info = self.AVAILABLE_MODELS[self.model_name]
        print(f"  Size: {model_info['size']}")
        print(f"  Speed: {model_info['speed']}")
        print(f"  Quality: {model_info['quality']}")

        if self.is_cohere:
            self.model = CohereASR(self.model_name, device=self.device)
            self.model.load()
            print("Model loaded successfully.\n")
            return

        try:
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            print("Model loaded successfully.\n")
        except Exception as e:
            print(f"Error loading model: {e}")
            if "cuda" in str(e).lower() and self.device == "cuda":
                print("\nCUDA not available. Falling back to CPU...")
                self.device = "cpu"
                self.compute_type = "int8"
                self.model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                print("Model loaded on CPU.\n")
            else:
                raise

    def transcribe(
        self,
        audio_path: Path,
        output_path: Path = None,
        language: str = None,
        enable_diarization: bool = False,
        hf_auth_token: Optional[str] = None,
        num_speakers: Optional[int] = None,
        glossary_path: Optional[Path] = None,
    ) -> str:
        """Transcribe audio file to text.

        Args:
            audio_path: Path to audio file (WAV format)
            output_path: Path to save transcript (if None, auto-generated)
            language: Language code (None for auto-detection)
            enable_diarization: Enable speaker identification
            hf_auth_token: Hugging Face auth token (required for diarization)
            num_speakers: Expected number of speakers (None for auto-detection)
            glossary_path: Path to glossary file for corrections (optional)

        Returns:
            Transcribed text (with speaker labels if diarization is enabled)
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Load glossary if provided
        glossary = None
        initial_prompt = None
        if glossary_path and GLOSSARY_AVAILABLE:
            try:
                glossary = Glossary(glossary_path)
                initial_prompt = glossary.get_initial_prompt()
                if initial_prompt and self.is_cohere:
                    print(f"Using glossary: {glossary_path.name} (corrections only;")
                    print("  Cohere Transcribe does not support an initial prompt)")
                    initial_prompt = None
                elif initial_prompt:
                    print(f"Using glossary: {glossary_path.name}")
                    print(f"  Initial prompt: {initial_prompt[:80]}...")
            except Exception as e:
                print(f"Warning: Failed to load glossary: {e}")
                glossary = None

        # Load model if not already loaded
        if self.model is None:
            self.load_model()

        print(f"Transcribing: {audio_path.name}")
        if language:
            print(f"Language: {language}")
        else:
            print("Language: auto-detect")

        words = None
        if self.is_cohere:
            print("Transcribing...")
            words = self.model.transcribe_words(audio_path, language=language)
            segment_list = words_to_segments(words)
            for i, segment in enumerate(segment_list, 1):
                print(f"  Segment {i}: {segment['start']:.1f}s - {segment['end']:.1f}s")
        else:
            # Transcribe (with CPU fallback on cuDNN errors)
            try:
                segments, info = self.model.transcribe(
                    str(audio_path),
                    language=language,
                    beam_size=5,
                    vad_filter=True,  # Voice activity detection to filter silence
                    vad_parameters=dict(min_silence_duration_ms=500),
                    initial_prompt=initial_prompt,  # Use glossary prompt if available
                )
            except Exception as e:
                error_msg = str(e).lower()
                if ("cudnn" in error_msg or "cuda" in error_msg) and self.device == "cuda":
                    print(f"\nCUDA/cuDNN error: {e}")
                    print("Falling back to CPU mode...\n")
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self.model = WhisperModel(
                        self.model_name,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
                    print("Retrying transcription on CPU...")
                    segments, info = self.model.transcribe(
                        str(audio_path),
                        language=language,
                        beam_size=5,
                        vad_filter=True,
                        vad_parameters=dict(min_silence_duration_ms=500),
                        initial_prompt=initial_prompt,  # Use glossary prompt if available
                    )
                else:
                    raise

            print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")
            print("Transcribing...")

            # Collect segments with metadata
            segment_list = []
            for i, segment in enumerate(segments, 1):
                segment_data = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                }
                segment_list.append(segment_data)
                print(f"  Segment {i}: {segment.start:.1f}s - {segment.end:.1f}s")

        # Optionally perform speaker diarization
        if enable_diarization:
            if not DIARIZATION_AVAILABLE:
                print("\nWARNING: Diarization requested but pyannote.audio is not available.")
                print("Installing with: pip install pyannote.audio")
                print("Proceeding without speaker identification.\n")
                labeled_segments = segment_list
            else:
                print("\nPerforming speaker diarization...")
                # An 8 GB GPU can't hold the speech model and the diarization pipeline at once
                self.unload_model()
                diarizer = Diarizer(auth_token=hf_auth_token)
                diarizer.load_pipeline(device=self.device)
                diarization_segments = diarizer.diarize(audio_path, num_speakers=num_speakers)
                if words is not None:
                    # Cohere gives word timestamps: label each word, then
                    # regroup so segments also split where the speaker changes
                    labeled_segments = words_to_segments(
                        assign_speakers_to_words(diarization_segments, words)
                    )
                else:
                    labeled_segments = diarizer.assign_speakers_to_segments(
                        diarization_segments, segment_list
                    )
                print("Speaker identification complete.\n")
        else:
            labeled_segments = segment_list

        # Format transcript
        if enable_diarization and DIARIZATION_AVAILABLE:
            # Format with speaker labels
            transcript_parts = []
            current_speaker = None
            for segment in labeled_segments:
                speaker = segment.get("speaker", "UNKNOWN")
                text = segment["text"]

                # Only add speaker label when speaker changes
                if speaker != current_speaker:
                    transcript_parts.append(f"\n{speaker}: {text}")
                    current_speaker = speaker
                else:
                    transcript_parts.append(text)

            transcript = " ".join(transcript_parts).strip()
        else:
            # Format without speaker labels (original behavior)
            transcript_parts = [seg["text"] for seg in labeled_segments]
            transcript = " ".join(transcript_parts)

        # Apply glossary corrections if available
        if glossary:
            print("\nApplying glossary corrections...")
            transcript = glossary.apply_corrections(transcript)

        # Save to file
        if output_path is None:
            output_path = self._generate_output_path(audio_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(transcript)

        # Timings next to the transcript, so the app can play what a speaker said
        timed = timed_segments(labeled_segments, glossary)
        segments_path(output_path).write_text(json.dumps(timed, ensure_ascii=False, indent=1), encoding="utf-8")

        print(f"\nTranscription complete!")
        print(f"Saved to: {output_path}")
        print(f"Length: {len(transcript)} characters\n")

        return transcript

    def _generate_output_path(self, audio_path: Path) -> Path:
        """Generate output path for transcript based on audio filename.

        Args:
            audio_path: Path to audio file

        Returns:
            Path for transcript file
        """
        # Get project root (parent of src/)
        project_root = Path(__file__).parent.parent
        transcript_dir = project_root / "transcripts"
        transcript_dir.mkdir(exist_ok=True)

        # Use same filename but with .txt extension
        return transcript_dir / f"{audio_path.stem}.txt"


def segments_path(transcript_path: Path) -> Path:
    """Where a transcript's segment timings are kept: <meeting>.segments.json."""
    return transcript_path.with_name(f"{transcript_path.stem}.segments.json")


def timed_segments(segments: list[dict], glossary=None) -> list[dict]:
    """Segments as saved for the app: start and end in seconds, speaker if known, text.

    The text gets the same glossary corrections as the transcript.
    """
    timed = []
    for segment in segments:
        text = segment["text"].strip()
        if glossary:
            text = glossary.apply_corrections(text, verbose=False)
        entry = {"start": round(float(segment["start"]), 2), "end": round(float(segment["end"]), 2)}
        if "speaker" in segment:
            entry["speaker"] = segment["speaker"]
        entry["text"] = text
        timed.append(entry)
    return timed


if __name__ == "__main__":
    # Simple test mode
    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <audio_file> [model_name]")
        print(f"Available models: {', '.join(Transcriber.AVAILABLE_MODELS.keys())}")
        sys.exit(1)

    audio_file = Path(sys.argv[1])
    model_name = sys.argv[2] if len(sys.argv) > 2 else "cohere-2.0"

    transcriber = Transcriber(model_name=model_name)
    transcriber.transcribe(audio_file)
