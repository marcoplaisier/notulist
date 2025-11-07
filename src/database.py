"""
Database module for tracking recordings, transcriptions, and summaries.

This module provides a SQLite-based persistence layer for the notulist application,
tracking the entire pipeline from recording to transcription to summary, including
all transformation parameters used at each step.
"""

import sqlite3
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime
import json


class NotesDatabase:
    """
    Manages SQLite database for tracking recordings, transcriptions, and summaries.

    The database schema tracks:
    - Recordings: Audio files and recording parameters
    - Transcriptions: Transcript files and Whisper parameters
    - Summaries: Summary files and Claude parameters
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file.
                    Defaults to ~/.notulist/notulist.db
        """
        if db_path is None:
            db_path = Path.home() / ".notulist" / "notulist.db"

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row  # Enable column access by name
        self._initialize_schema()

    def _initialize_schema(self):
        """Create database tables if they don't exist."""
        cursor = self.conn.cursor()

        # Recordings table - tracks audio recordings
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS recordings (
                recording_id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                duration_seconds REAL,
                sample_rate INTEGER,
                channels INTEGER,
                device_index INTEGER,
                device_name TEXT,
                notes TEXT
            )
        """)

        # Transcriptions table - tracks transcripts and transformation parameters
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transcriptions (
                transcription_id INTEGER PRIMARY KEY AUTOINCREMENT,
                recording_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                -- Whisper model parameters
                model_name TEXT NOT NULL,
                device TEXT NOT NULL,
                compute_type TEXT,
                language TEXT,
                detected_language TEXT,
                language_confidence REAL,

                -- Diarization parameters
                enable_diarization BOOLEAN DEFAULT 0,
                num_speakers INTEGER,
                detected_speakers INTEGER,

                -- Glossary parameters
                glossary_path TEXT,
                glossary_corrections TEXT,  -- JSON: {"wrong": "correct", ...}
                glossary_corrections_count INTEGER DEFAULT 0,

                -- Processing metadata
                processing_time_seconds REAL,
                notes TEXT,

                FOREIGN KEY (recording_id) REFERENCES recordings(recording_id)
            )
        """)

        # Summaries table - tracks summaries and generation parameters
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
                transcription_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                -- Claude model parameters
                model_name TEXT NOT NULL,
                prompt_path TEXT,
                max_tokens INTEGER,

                -- Processing metadata
                input_tokens INTEGER,
                output_tokens INTEGER,
                processing_time_seconds REAL,
                notes TEXT,

                FOREIGN KEY (transcription_id) REFERENCES transcriptions(transcription_id)
            )
        """)

        # Create indexes for common queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_recordings_created_at
            ON recordings(created_at DESC)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_transcriptions_recording_id
            ON transcriptions(recording_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_summaries_transcription_id
            ON summaries(transcription_id)
        """)

        self.conn.commit()

    # ============================================================================
    # Recording Operations
    # ============================================================================

    def add_recording(
        self,
        filename: str,
        file_path: Path,
        duration_seconds: Optional[float] = None,
        sample_rate: int = 48000,
        channels: int = 1,
        device_index: Optional[int] = None,
        device_name: Optional[str] = None,
        notes: Optional[str] = None
    ) -> int:
        """
        Add a recording to the database.

        Args:
            filename: Name of the audio file
            file_path: Full path to the audio file
            duration_seconds: Duration of recording in seconds
            sample_rate: Sample rate in Hz
            channels: Number of audio channels
            device_index: Audio device index used for recording
            device_name: Audio device name
            notes: Optional notes about the recording

        Returns:
            recording_id: ID of the inserted recording
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO recordings (
                filename, file_path, duration_seconds, sample_rate, channels,
                device_index, device_name, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            filename, str(file_path), duration_seconds, sample_rate, channels,
            device_index, device_name, notes
        ))
        self.conn.commit()
        return cursor.lastrowid

    def get_recording(self, recording_id: int) -> Optional[Dict[str, Any]]:
        """Get recording by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM recordings WHERE recording_id = ?", (recording_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_recording_by_path(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Get recording by file path."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM recordings WHERE file_path = ?", (str(file_path),))
        row = cursor.fetchone()
        return dict(row) if row else None

    def list_recordings(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List recent recordings."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM recordings
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        return [dict(row) for row in cursor.fetchall()]

    # ============================================================================
    # Transcription Operations
    # ============================================================================

    def add_transcription(
        self,
        recording_id: int,
        filename: str,
        file_path: Path,
        model_name: str,
        device: str,
        compute_type: Optional[str] = None,
        language: Optional[str] = None,
        detected_language: Optional[str] = None,
        language_confidence: Optional[float] = None,
        enable_diarization: bool = False,
        num_speakers: Optional[int] = None,
        detected_speakers: Optional[int] = None,
        glossary_path: Optional[Path] = None,
        glossary_corrections: Optional[Dict[str, str]] = None,
        glossary_corrections_count: int = 0,
        processing_time_seconds: Optional[float] = None,
        notes: Optional[str] = None
    ) -> int:
        """
        Add a transcription to the database.

        Args:
            recording_id: ID of the source recording
            filename: Name of the transcript file
            file_path: Full path to the transcript file
            model_name: Whisper model used (e.g., 'base', 'large-v3')
            device: Compute device ('cuda' or 'cpu')
            compute_type: Compute type ('float16', 'int8', etc.)
            language: Language code specified by user
            detected_language: Language detected by Whisper
            language_confidence: Confidence score for detected language
            enable_diarization: Whether speaker diarization was enabled
            num_speakers: Number of speakers specified by user
            detected_speakers: Number of speakers detected
            glossary_path: Path to glossary file used
            glossary_corrections: Dictionary of corrections applied
            glossary_corrections_count: Number of corrections applied
            processing_time_seconds: Time taken to transcribe
            notes: Optional notes

        Returns:
            transcription_id: ID of the inserted transcription
        """
        cursor = self.conn.cursor()

        # Convert glossary corrections to JSON
        corrections_json = json.dumps(glossary_corrections) if glossary_corrections else None

        cursor.execute("""
            INSERT INTO transcriptions (
                recording_id, filename, file_path, model_name, device, compute_type,
                language, detected_language, language_confidence,
                enable_diarization, num_speakers, detected_speakers,
                glossary_path, glossary_corrections, glossary_corrections_count,
                processing_time_seconds, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            recording_id, filename, str(file_path), model_name, device, compute_type,
            language, detected_language, language_confidence,
            enable_diarization, num_speakers, detected_speakers,
            str(glossary_path) if glossary_path else None,
            corrections_json, glossary_corrections_count,
            processing_time_seconds, notes
        ))
        self.conn.commit()
        return cursor.lastrowid

    def get_transcription(self, transcription_id: int) -> Optional[Dict[str, Any]]:
        """Get transcription by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM transcriptions WHERE transcription_id = ?", (transcription_id,))
        row = cursor.fetchone()
        if row:
            result = dict(row)
            # Parse JSON glossary corrections
            if result.get('glossary_corrections'):
                result['glossary_corrections'] = json.loads(result['glossary_corrections'])
            return result
        return None

    def get_transcription_by_path(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Get transcription by file path."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM transcriptions WHERE file_path = ?", (str(file_path),))
        row = cursor.fetchone()
        if row:
            result = dict(row)
            if result.get('glossary_corrections'):
                result['glossary_corrections'] = json.loads(result['glossary_corrections'])
            return result
        return None

    def list_transcriptions(self, recording_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """
        List transcriptions, optionally filtered by recording.

        Args:
            recording_id: If specified, only list transcriptions for this recording
            limit: Maximum number of results
        """
        cursor = self.conn.cursor()
        if recording_id:
            cursor.execute("""
                SELECT * FROM transcriptions
                WHERE recording_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (recording_id, limit))
        else:
            cursor.execute("""
                SELECT * FROM transcriptions
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))

        results = []
        for row in cursor.fetchall():
            result = dict(row)
            if result.get('glossary_corrections'):
                result['glossary_corrections'] = json.loads(result['glossary_corrections'])
            results.append(result)
        return results

    # ============================================================================
    # Summary Operations
    # ============================================================================

    def add_summary(
        self,
        transcription_id: int,
        filename: str,
        file_path: Path,
        model_name: str,
        prompt_path: Optional[Path] = None,
        max_tokens: int = 4096,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        processing_time_seconds: Optional[float] = None,
        notes: Optional[str] = None
    ) -> int:
        """
        Add a summary to the database.

        Args:
            transcription_id: ID of the source transcription
            filename: Name of the summary file
            file_path: Full path to the summary file
            model_name: Claude model used
            prompt_path: Path to prompt file used
            max_tokens: Maximum tokens for response
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens generated
            processing_time_seconds: Time taken to generate summary
            notes: Optional notes

        Returns:
            summary_id: ID of the inserted summary
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO summaries (
                transcription_id, filename, file_path, model_name,
                prompt_path, max_tokens, input_tokens, output_tokens,
                processing_time_seconds, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            transcription_id, filename, str(file_path), model_name,
            str(prompt_path) if prompt_path else None,
            max_tokens, input_tokens, output_tokens,
            processing_time_seconds, notes
        ))
        self.conn.commit()
        return cursor.lastrowid

    def get_summary(self, summary_id: int) -> Optional[Dict[str, Any]]:
        """Get summary by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM summaries WHERE summary_id = ?", (summary_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_summary_by_path(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Get summary by file path."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM summaries WHERE file_path = ?", (str(file_path),))
        row = cursor.fetchone()
        return dict(row) if row else None

    def list_summaries(self, transcription_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """
        List summaries, optionally filtered by transcription.

        Args:
            transcription_id: If specified, only list summaries for this transcription
            limit: Maximum number of results
        """
        cursor = self.conn.cursor()
        if transcription_id:
            cursor.execute("""
                SELECT * FROM summaries
                WHERE transcription_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (transcription_id, limit))
        else:
            cursor.execute("""
                SELECT * FROM summaries
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))
        return [dict(row) for row in cursor.fetchall()]

    # ============================================================================
    # Utility Operations
    # ============================================================================

    def get_pipeline_chain(self, summary_id: int) -> Optional[Dict[str, Any]]:
        """
        Get the complete pipeline chain for a summary.

        Returns a dictionary containing the summary, its transcription, and recording.

        Args:
            summary_id: ID of the summary

        Returns:
            Dictionary with 'summary', 'transcription', and 'recording' keys,
            or None if summary not found
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT
                s.*,
                t.*,
                r.*
            FROM summaries s
            JOIN transcriptions t ON s.transcription_id = t.transcription_id
            JOIN recordings r ON t.recording_id = r.recording_id
            WHERE s.summary_id = ?
        """, (summary_id,))

        row = cursor.fetchone()
        if not row:
            return None

        # Convert to dict and separate by table
        data = dict(row)

        # Extract summary fields
        summary = {k: v for k, v in data.items() if k.startswith('summary') or k in ['filename', 'file_path', 'created_at', 'model_name', 'prompt_path', 'max_tokens', 'input_tokens', 'output_tokens', 'processing_time_seconds', 'notes']}

        # Get full records for each component
        summary_full = self.get_summary(summary_id)
        transcription_full = self.get_transcription(data['transcription_id'])
        recording_full = self.get_recording(data['recording_id'])

        return {
            'summary': summary_full,
            'transcription': transcription_full,
            'recording': recording_full
        }

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
