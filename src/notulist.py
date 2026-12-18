#!/usr/bin/env python3
"""Notulist - AI-powered meeting note taker.

Main CLI interface for recording, transcribing, and summarizing meetings.
"""

import os
import sys
import warnings
from pathlib import Path

# Suppress harmless warnings from PyTorch, pyannote, and audio libraries
# These must be set before importing torch or pyannote
warnings.filterwarnings('ignore', message='.*TensorFloat-32.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*TF32.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*allow_tf32.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torchcodec.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*AudioDecoder.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*Please use the new API settings.*', category=UserWarning)
# Suppress pyannote.audio warnings about torchcodec - catch by module
warnings.filterwarnings('ignore', category=UserWarning, module='pyannote.audio.core.io')

# Set up CUDA library paths before any imports that use CUDA
def setup_cuda_paths():
    """Set LD_LIBRARY_PATH for CUDA libraries and re-exec if needed."""
    import site

    # Check if we've already been re-executed
    if os.environ.get("NOTULIST_REEXEC_DONE"):
        return

    site_packages = site.getsitepackages()
    library_paths = []

    for site_pkg in site_packages:
        site_path = Path(site_pkg)
        cudnn_lib = site_path / "nvidia" / "cudnn" / "lib"
        cublas_lib = site_path / "nvidia" / "cublas" / "lib"

        if cudnn_lib.exists():
            library_paths.append(str(cudnn_lib))
        if cublas_lib.exists():
            library_paths.append(str(cublas_lib))

    if library_paths:
        current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        new_ld_path = ":".join(library_paths)
        if current_ld_path:
            new_ld_path = f"{new_ld_path}:{current_ld_path}"

        # Check if LD_LIBRARY_PATH needs updating
        if current_ld_path != new_ld_path:
            # Set the environment variable and re-execute
            os.environ["LD_LIBRARY_PATH"] = new_ld_path
            os.environ["NOTULIST_REEXEC_DONE"] = "1"
            os.execv(sys.executable, [sys.executable] + sys.argv)

setup_cuda_paths()

import argparse

from dotenv import load_dotenv

from recorder import AudioRecorder, generate_filename, wav_is_silent
from summarizer import DEFAULT_MODEL, THINK_LEVELS, Summarizer
from transcriber import Transcriber


def cmd_record(args):
    """Handle record command."""
    recorder = AudioRecorder(sample_rate=args.sample_rate)

    # List devices if requested
    if args.list_devices:
        print("Available audio input devices:")
        for device in recorder.list_devices():
            print(f"  [{device['index']}] {device['name']} ({device['channels']} channels)")
        return

    # Determine device
    device_index = None
    if args.device and args.device != "default":
        try:
            device_index = int(args.device)
        except ValueError:
            # Search by name
            devices = recorder.list_devices()
            for device in devices:
                if args.device.lower() in device["name"].lower():
                    device_index = device["index"]
                    break
            if device_index is None:
                print(f"Error: Device '{args.device}' not found")
                print("Use --list-devices to see available devices")
                sys.exit(1)

    # Generate output path
    output_dir = Path(__file__).parent.parent / "audio-files"
    output_dir.mkdir(exist_ok=True)
    filename = generate_filename() + ".wav"
    output_path = output_dir / filename

    # Record
    recorder.record(output_path, device_index=device_index)


def cmd_transcribe(args):
    """Handle transcribe command."""
    audio_path = Path(args.audio_file)

    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
        sys.exit(1)

    if wav_is_silent(audio_path):
        print(f"Error: {audio_path} contains no audio (every sample is zero).")
        print("The microphone was not delivering sound during this recording.")
        sys.exit(1)

    # Determine device and compute type
    device = args.device
    compute_type = "float16" if device == "cuda" else "int8"

    # Create transcriber
    transcriber = Transcriber(
        model_name=args.model,
        device=device,
        compute_type=compute_type,
    )

    # Get HF auth token if diarization is enabled
    hf_auth_token = None
    if args.enable_diarization:
        hf_auth_token = os.getenv("HF_AUTH_TOKEN")
        if not hf_auth_token:
            print("Error: HF_AUTH_TOKEN environment variable is required for speaker diarization.")
            print("Get your token at: https://huggingface.co/settings/tokens")
            print("Set it in your .env file or environment: HF_AUTH_TOKEN=your_token_here")
            sys.exit(1)

    # Get glossary path if provided
    glossary_path = None
    if args.glossary:
        glossary_path = Path(args.glossary)
        if not glossary_path.exists():
            print(f"Error: Glossary file not found: {glossary_path}")
            sys.exit(1)

    # Transcribe
    try:
        transcriber.transcribe(
            audio_path,
            language=args.language,
            enable_diarization=args.enable_diarization,
            hf_auth_token=hf_auth_token,
            num_speakers=args.num_speakers,
            glossary_path=glossary_path,
        )
    except Exception as e:
        print(f"Error during transcription: {e}")
        sys.exit(1)


def cmd_summarize(args):
    """Handle summarize command."""
    transcript_path = Path(args.transcript_file)

    if not transcript_path.exists():
        print(f"Error: Transcript file not found: {transcript_path}")
        sys.exit(1)

    # Determine prompt path
    prompt_path = None
    if args.prompt:
        prompt_path = Path(args.prompt)
        if not prompt_path.exists():
            print(f"Error: Prompt file not found: {prompt_path}")
            sys.exit(1)

    # Create summarizer
    try:
        summarizer = Summarizer(model=args.model, think=args.think)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Summarize
    try:
        summarizer.summarize(transcript_path, prompt_path=prompt_path)
    except Exception as e:
        print(f"Error during summarization: {e}")
        sys.exit(1)


def main():
    """Main entry point."""
    # Load environment variables from .env file
    load_dotenv()

    # Create parser
    parser = argparse.ArgumentParser(
        description="Notulist - AI-powered meeting note taker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Record command
    record_parser = subparsers.add_parser(
        "record",
        help="Record audio from microphone",
    )
    record_parser.add_argument(
        "--device",
        default="default",
        help="Audio input device (index or name, 'default' for system default)",
    )
    record_parser.add_argument(
        "--sample-rate",
        type=int,
        default=48000,
        help="Audio sample rate in Hz (default: 48000)",
    )
    record_parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices",
    )

    # Transcribe command
    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe audio file to text",
    )
    transcribe_parser.add_argument(
        "audio_file",
        help="Path to audio file (WAV format)",
    )
    transcribe_parser.add_argument(
        "--model",
        default="cohere-2.0",
        choices=list(Transcriber.AVAILABLE_MODELS.keys()),
        help="Transcription model: cohere-2.0[-nano] or a Whisper size (default: cohere-2.0)",
    )
    transcribe_parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for inference (default: cuda)",
    )
    transcribe_parser.add_argument(
        "--language",
        help="Language code (e.g., 'en', 'nl'). Auto-detect if not specified.",
    )
    transcribe_parser.add_argument(
        "--enable-diarization",
        action="store_true",
        help="Enable speaker identification (requires HF_AUTH_TOKEN environment variable)",
    )
    transcribe_parser.add_argument(
        "--num-speakers",
        type=int,
        help="Expected number of speakers (optional, will auto-detect if not specified)",
    )
    transcribe_parser.add_argument(
        "--glossary",
        help="Path to glossary file for corrections (optional)",
    )

    # Summarize command
    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Summarize transcript with a local model (Ollama)",
    )
    summarize_parser.add_argument(
        "transcript_file",
        help="Path to transcript file",
    )
    summarize_parser.add_argument(
        "--prompt",
        help="Path to prompt file (uses default if not specified)",
    )
    summarize_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ollama model to use (default: %(default)s)",
    )
    summarize_parser.add_argument(
        "--think",
        default="low",
        choices=THINK_LEVELS,
        help="How much the model reasons before answering (default: %(default)s)",
    )

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Dispatch to command handler
    if args.command == "record":
        cmd_record(args)
    elif args.command == "transcribe":
        cmd_transcribe(args)
    elif args.command == "summarize":
        cmd_summarize(args)


if __name__ == "__main__":
    main()
