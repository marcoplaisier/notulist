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

from recorder import AudioRecorder, generate_filename
from transcriber import Transcriber
from summarizer import Summarizer
from database import NotesDatabase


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
    metadata = recorder.record(output_path, device_index=device_index)

    # Save to database
    try:
        db = NotesDatabase()
        recording_id = db.add_recording(
            filename=filename,
            file_path=output_path,
            duration_seconds=metadata["duration_seconds"],
            sample_rate=metadata["sample_rate"],
            channels=metadata["channels"],
            device_index=metadata["device_index"],
            device_name=metadata["device_name"]
        )
        print(f"Recording saved to database with ID: {recording_id}")
        db.close()
    except Exception as e:
        print(f"Warning: Could not save to database: {e}")


def cmd_transcribe(args):
    """Handle transcribe command."""
    audio_path = Path(args.audio_file)

    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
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
        result = transcriber.transcribe(
            audio_path,
            language=args.language,
            enable_diarization=args.enable_diarization,
            hf_auth_token=hf_auth_token,
            num_speakers=args.num_speakers,
            glossary_path=glossary_path,
        )

        # Save to database
        try:
            db = NotesDatabase()

            # Get or create recording entry
            recording = db.get_recording_by_path(audio_path)
            if recording:
                recording_id = recording['recording_id']
            else:
                # Recording not in database, create a minimal entry
                recording_id = db.add_recording(
                    filename=audio_path.name,
                    file_path=audio_path,
                    notes="Recording added during transcription"
                )

            # Save transcription
            metadata = result['metadata']
            transcription_id = db.add_transcription(
                recording_id=recording_id,
                filename=result['output_path'].name,
                file_path=result['output_path'],
                model_name=metadata['model_name'],
                device=metadata['device'],
                compute_type=metadata['compute_type'],
                language=metadata['language'],
                detected_language=metadata['detected_language'],
                language_confidence=metadata['language_confidence'],
                enable_diarization=metadata['enable_diarization'],
                num_speakers=metadata['num_speakers'],
                detected_speakers=metadata['detected_speakers'],
                glossary_path=metadata['glossary_path'],
                glossary_corrections=metadata['glossary_corrections'],
                glossary_corrections_count=metadata['glossary_corrections_count'],
                processing_time_seconds=metadata['processing_time_seconds']
            )
            print(f"Transcription saved to database with ID: {transcription_id}")
            db.close()
        except Exception as e:
            print(f"Warning: Could not save to database: {e}")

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
        summarizer = Summarizer(model=args.model)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Summarize
    try:
        result = summarizer.summarize(transcript_path, prompt_path=prompt_path)

        # Save to database
        try:
            db = NotesDatabase()

            # Get or create transcription entry
            transcription = db.get_transcription_by_path(transcript_path)
            if transcription:
                transcription_id = transcription['transcription_id']
            else:
                # Transcription not in database, need to find recording first
                # Try to infer recording path from transcript path
                transcript_stem = transcript_path.stem
                audio_dir = Path(__file__).parent.parent / "audio-files"
                audio_path = audio_dir / f"{transcript_stem}.wav"

                recording = db.get_recording_by_path(audio_path) if audio_path.exists() else None
                if recording:
                    recording_id = recording['recording_id']
                else:
                    # Create minimal recording entry
                    recording_id = db.add_recording(
                        filename=f"{transcript_stem}.wav",
                        file_path=audio_path if audio_path.exists() else Path(f"unknown/{transcript_stem}.wav"),
                        notes="Recording added during summarization"
                    )

                # Create minimal transcription entry
                transcription_id = db.add_transcription(
                    recording_id=recording_id,
                    filename=transcript_path.name,
                    file_path=transcript_path,
                    model_name="unknown",
                    device="unknown",
                    notes="Transcription added during summarization"
                )

            # Save summary
            metadata = result['metadata']
            summary_id = db.add_summary(
                transcription_id=transcription_id,
                filename=result['output_path'].name,
                file_path=result['output_path'],
                model_name=metadata['model_name'],
                prompt_path=metadata['prompt_path'],
                max_tokens=metadata['max_tokens'],
                input_tokens=metadata['input_tokens'],
                output_tokens=metadata['output_tokens'],
                processing_time_seconds=metadata['processing_time_seconds']
            )
            print(f"Summary saved to database with ID: {summary_id}")
            db.close()
        except Exception as e:
            print(f"Warning: Could not save to database: {e}")

    except Exception as e:
        print(f"Error during summarization: {e}")
        sys.exit(1)


def cmd_pipeline(args):
    """Handle pipeline command - run complete workflow."""
    print("=" * 70)
    print("NOTULIST PIPELINE: Record → Transcribe → Summarize")
    print("=" * 70)
    print()

    # Generate filename once for all stages
    filename = generate_filename()

    # ==========================================================================
    # STEP 1: RECORD
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: RECORDING")
    print("=" * 70)

    recorder = AudioRecorder(sample_rate=args.sample_rate)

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
    audio_path = output_dir / f"{filename}.wav"

    # Record
    try:
        rec_metadata = recorder.record(audio_path, device_index=device_index)
    except KeyboardInterrupt:
        print("\n\nPipeline cancelled during recording.")
        sys.exit(0)
    except Exception as e:
        print(f"Error during recording: {e}")
        sys.exit(1)

    # Save recording to database
    recording_id = None
    try:
        db = NotesDatabase()
        recording_id = db.add_recording(
            filename=audio_path.name,
            file_path=audio_path,
            duration_seconds=rec_metadata["duration_seconds"],
            sample_rate=rec_metadata["sample_rate"],
            channels=rec_metadata["channels"],
            device_index=rec_metadata["device_index"],
            device_name=rec_metadata["device_name"]
        )
        print(f"✓ Recording saved to database with ID: {recording_id}")
        db.close()
    except Exception as e:
        print(f"Warning: Could not save recording to database: {e}")

    # ==========================================================================
    # STEP 2: TRANSCRIBE
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: TRANSCRIBING")
    print("=" * 70)

    # Determine device and compute type
    device = args.transcribe_device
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
            print("Continuing without diarization...")
            args.enable_diarization = False

    # Get glossary path if provided
    glossary_path = None
    if args.glossary:
        glossary_path = Path(args.glossary)
        if not glossary_path.exists():
            print(f"Warning: Glossary file not found: {glossary_path}")
            print("Continuing without glossary...")
            glossary_path = None

    # Transcribe
    try:
        trans_result = transcriber.transcribe(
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

    # Save transcription to database
    transcription_id = None
    try:
        db = NotesDatabase()

        # Use recording_id from step 1, or create minimal entry
        if recording_id is None:
            recording = db.get_recording_by_path(audio_path)
            if recording:
                recording_id = recording['recording_id']
            else:
                recording_id = db.add_recording(
                    filename=audio_path.name,
                    file_path=audio_path,
                    notes="Recording added during pipeline transcription"
                )

        # Save transcription
        metadata = trans_result['metadata']
        transcription_id = db.add_transcription(
            recording_id=recording_id,
            filename=trans_result['output_path'].name,
            file_path=trans_result['output_path'],
            model_name=metadata['model_name'],
            device=metadata['device'],
            compute_type=metadata['compute_type'],
            language=metadata['language'],
            detected_language=metadata['detected_language'],
            language_confidence=metadata['language_confidence'],
            enable_diarization=metadata['enable_diarization'],
            num_speakers=metadata['num_speakers'],
            detected_speakers=metadata['detected_speakers'],
            glossary_path=metadata['glossary_path'],
            glossary_corrections=metadata['glossary_corrections'],
            glossary_corrections_count=metadata['glossary_corrections_count'],
            processing_time_seconds=metadata['processing_time_seconds']
        )
        print(f"✓ Transcription saved to database with ID: {transcription_id}")
        db.close()
    except Exception as e:
        print(f"Warning: Could not save transcription to database: {e}")

    # ==========================================================================
    # STEP 3: SUMMARIZE
    # ==========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: SUMMARIZING")
    print("=" * 70)

    # Determine prompt path
    prompt_path = None
    if args.prompt:
        prompt_path = Path(args.prompt)
        if not prompt_path.exists():
            print(f"Warning: Prompt file not found: {prompt_path}")
            print("Using default prompt...")
            prompt_path = None

    # Create summarizer
    try:
        summarizer = Summarizer(model=args.claude_model)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Summarize
    try:
        sum_result = summarizer.summarize(trans_result['output_path'], prompt_path=prompt_path)
    except Exception as e:
        print(f"Error during summarization: {e}")
        sys.exit(1)

    # Save summary to database
    try:
        db = NotesDatabase()

        # Use transcription_id from step 2, or get from database
        if transcription_id is None:
            transcription = db.get_transcription_by_path(trans_result['output_path'])
            if transcription:
                transcription_id = transcription['transcription_id']
            else:
                print("Warning: Could not find transcription in database")

        if transcription_id:
            # Save summary
            metadata = sum_result['metadata']
            summary_id = db.add_summary(
                transcription_id=transcription_id,
                filename=sum_result['output_path'].name,
                file_path=sum_result['output_path'],
                model_name=metadata['model_name'],
                prompt_path=metadata['prompt_path'],
                max_tokens=metadata['max_tokens'],
                input_tokens=metadata['input_tokens'],
                output_tokens=metadata['output_tokens'],
                processing_time_seconds=metadata['processing_time_seconds']
            )
            print(f"✓ Summary saved to database with ID: {summary_id}")
        db.close()
    except Exception as e:
        print(f"Warning: Could not save summary to database: {e}")

    # ==========================================================================
    # PIPELINE COMPLETE
    # ==========================================================================
    print("\n" + "=" * 70)
    print("✓ PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"\nRecording:     {audio_path}")
    print(f"Transcript:    {trans_result['output_path']}")
    print(f"Summary:       {sum_result['output_path']}")
    print()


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
        default="base",
        choices=list(Transcriber.AVAILABLE_MODELS.keys()),
        help="Whisper model to use (default: base)",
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
        help="Summarize transcript using Claude",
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
        default="claude-sonnet-4-5-20250929",
        help="Claude model to use (default: claude-sonnet-4-5-20250929)",
    )

    # Pipeline command
    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run complete pipeline: record → transcribe → summarize",
    )
    # Recording arguments
    pipeline_parser.add_argument(
        "--device",
        default="default",
        help="Audio input device (index or name, 'default' for system default)",
    )
    pipeline_parser.add_argument(
        "--sample-rate",
        type=int,
        default=48000,
        help="Audio sample rate in Hz (default: 48000)",
    )
    # Transcription arguments
    pipeline_parser.add_argument(
        "--model",
        default="base",
        choices=list(Transcriber.AVAILABLE_MODELS.keys()),
        help="Whisper model to use (default: base)",
    )
    pipeline_parser.add_argument(
        "--transcribe-device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for transcription (default: cuda)",
    )
    pipeline_parser.add_argument(
        "--language",
        help="Language code (e.g., 'en', 'nl'). Auto-detect if not specified.",
    )
    pipeline_parser.add_argument(
        "--enable-diarization",
        action="store_true",
        help="Enable speaker identification (requires HF_AUTH_TOKEN environment variable)",
    )
    pipeline_parser.add_argument(
        "--num-speakers",
        type=int,
        help="Expected number of speakers (optional, will auto-detect if not specified)",
    )
    pipeline_parser.add_argument(
        "--glossary",
        help="Path to glossary file for corrections (optional)",
    )
    # Summarization arguments
    pipeline_parser.add_argument(
        "--prompt",
        help="Path to prompt file for summarization (uses default if not specified)",
    )
    pipeline_parser.add_argument(
        "--claude-model",
        default="claude-sonnet-4-5-20250929",
        help="Claude model to use for summarization (default: claude-sonnet-4-5-20250929)",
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
    elif args.command == "pipeline":
        cmd_pipeline(args)


if __name__ == "__main__":
    main()
