#!/usr/bin/env python3
"""
Database query utility for Notulist.

Allows users to view recordings, transcriptions, and summaries tracked in the database.
"""

import sys
from pathlib import Path
from database import NotesDatabase
import json


def format_recording(recording: dict) -> str:
    """Format recording for display."""
    lines = [
        f"Recording ID: {recording['recording_id']}",
        f"  File: {recording['filename']}",
        f"  Path: {recording['file_path']}",
        f"  Created: {recording['created_at']}",
        f"  Duration: {recording['duration_seconds']:.1f}s" if recording['duration_seconds'] else "  Duration: N/A",
        f"  Sample Rate: {recording['sample_rate']}Hz" if recording['sample_rate'] else "  Sample Rate: N/A",
        f"  Device: {recording['device_name']}" if recording['device_name'] else "  Device: N/A",
    ]
    if recording.get('notes'):
        lines.append(f"  Notes: {recording['notes']}")
    return "\n".join(lines)


def format_transcription(transcription: dict) -> str:
    """Format transcription for display."""
    lines = [
        f"Transcription ID: {transcription['transcription_id']}",
        f"  File: {transcription['filename']}",
        f"  Path: {transcription['file_path']}",
        f"  Created: {transcription['created_at']}",
        f"  Model: {transcription['model_name']}",
        f"  Device: {transcription['device']}",
        f"  Language: {transcription['detected_language']}" if transcription['detected_language'] else "  Language: N/A",
    ]
    if transcription.get('enable_diarization'):
        lines.append(f"  Speakers: {transcription['detected_speakers']}" if transcription['detected_speakers'] else "  Speakers: auto-detect")
    if transcription.get('glossary_corrections_count'):
        lines.append(f"  Glossary corrections: {transcription['glossary_corrections_count']}")
    if transcription.get('processing_time_seconds'):
        lines.append(f"  Processing time: {transcription['processing_time_seconds']:.1f}s")
    if transcription.get('notes'):
        lines.append(f"  Notes: {transcription['notes']}")
    return "\n".join(lines)


def format_summary(summary: dict) -> str:
    """Format summary for display."""
    lines = [
        f"Summary ID: {summary['summary_id']}",
        f"  File: {summary['filename']}",
        f"  Path: {summary['file_path']}",
        f"  Created: {summary['created_at']}",
        f"  Model: {summary['model_name']}",
    ]
    if summary.get('input_tokens') and summary.get('output_tokens'):
        lines.append(f"  Tokens: {summary['input_tokens']} in, {summary['output_tokens']} out")
    if summary.get('processing_time_seconds'):
        lines.append(f"  Processing time: {summary['processing_time_seconds']:.1f}s")
    if summary.get('notes'):
        lines.append(f"  Notes: {summary['notes']}")
    return "\n".join(lines)


def cmd_list_recordings(db: NotesDatabase, args):
    """List all recordings."""
    limit = args.limit if hasattr(args, 'limit') else 100
    recordings = db.list_recordings(limit=limit)

    if not recordings:
        print("No recordings found in database.")
        return

    print(f"Found {len(recordings)} recording(s):\n")
    for recording in recordings:
        print(format_recording(recording))
        print()


def cmd_list_transcriptions(db: NotesDatabase, args):
    """List all transcriptions."""
    limit = args.limit if hasattr(args, 'limit') else 100
    recording_id = args.recording_id if hasattr(args, 'recording_id') else None

    transcriptions = db.list_transcriptions(recording_id=recording_id, limit=limit)

    if not transcriptions:
        print("No transcriptions found in database.")
        return

    print(f"Found {len(transcriptions)} transcription(s):\n")
    for transcription in transcriptions:
        print(format_transcription(transcription))
        print()


def cmd_list_summaries(db: NotesDatabase, args):
    """List all summaries."""
    limit = args.limit if hasattr(args, 'limit') else 100
    transcription_id = args.transcription_id if hasattr(args, 'transcription_id') else None

    summaries = db.list_summaries(transcription_id=transcription_id, limit=limit)

    if not summaries:
        print("No summaries found in database.")
        return

    print(f"Found {len(summaries)} summary(ies):\n")
    for summary in summaries:
        print(format_summary(summary))
        print()


def cmd_show_pipeline(db: NotesDatabase, args):
    """Show complete pipeline for a summary."""
    summary_id = args.summary_id

    chain = db.get_pipeline_chain(summary_id)
    if not chain:
        print(f"Summary ID {summary_id} not found.")
        return

    print("Complete Pipeline Chain:\n")
    print("=" * 70)
    print("\n1. RECORDING")
    print("-" * 70)
    print(format_recording(chain['recording']))

    print("\n2. TRANSCRIPTION")
    print("-" * 70)
    print(format_transcription(chain['transcription']))

    print("\n3. SUMMARY")
    print("-" * 70)
    print(format_summary(chain['summary']))
    print("=" * 70)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Query Notulist database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--db-path",
        type=Path,
        help="Path to database file (default: ~/.notulist/notulist.db)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List recordings
    recordings_parser = subparsers.add_parser(
        "recordings",
        help="List recordings",
    )
    recordings_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of results (default: 100)",
    )

    # List transcriptions
    transcriptions_parser = subparsers.add_parser(
        "transcriptions",
        help="List transcriptions",
    )
    transcriptions_parser.add_argument(
        "--recording-id",
        type=int,
        help="Filter by recording ID",
    )
    transcriptions_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of results (default: 100)",
    )

    # List summaries
    summaries_parser = subparsers.add_parser(
        "summaries",
        help="List summaries",
    )
    summaries_parser.add_argument(
        "--transcription-id",
        type=int,
        help="Filter by transcription ID",
    )
    summaries_parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of results (default: 100)",
    )

    # Show pipeline
    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Show complete pipeline for a summary",
    )
    pipeline_parser.add_argument(
        "summary_id",
        type=int,
        help="Summary ID",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Open database
    try:
        db = NotesDatabase(args.db_path) if args.db_path else NotesDatabase()

        # Dispatch to command handler
        if args.command == "recordings":
            cmd_list_recordings(db, args)
        elif args.command == "transcriptions":
            cmd_list_transcriptions(db, args)
        elif args.command == "summaries":
            cmd_list_summaries(db, args)
        elif args.command == "pipeline":
            cmd_show_pipeline(db, args)

        db.close()

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
