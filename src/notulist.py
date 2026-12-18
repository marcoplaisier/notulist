#!/usr/bin/env python3
"""Notulist - AI-powered meeting note taker.

Transcribes a meeting recording. The desktop app (app/) records and summarises, and runs this
command for transcription: Cohere Transcribe or Whisper, speaker identification and glossary
corrections.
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

from silence import wav_is_silent
from transcriber import Transcriber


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

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Dispatch to command handler
    if args.command == "transcribe":
        cmd_transcribe(args)


if __name__ == "__main__":
    main()
