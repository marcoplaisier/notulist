# Notulist

The diligent meeting note taker powered by AI. 

Notulist listens to your meeting, transcribes the meeting, and then summarizes it business-style with focus on decisions and todo's. 

## Hardware

- RØDE NT-USB - Mini Microphone
- GeForce 3060Ti

## Software

- pyaudio for recording
- faster-whisper large v3 library
- pyannote.audio for speaker diarization (optional)
- Python Markdown for creating compliant markdown files

## External services
- Claude for summarizing and extracting data from the transcript
- Hugging Face for speaker diarization models (optional)

### Prompt
Analyze this meeting transcript and extract:

1. DECISIONS MADE (with who decided, if clear)
   - Be specific about what was decided
   - Include any conditions or caveats
   - Flag decisions that seemed tentative vs. firm

2. ACTION ITEMS
   - Who is responsible (if mentioned)
   - What needs to be done
   - Any mentioned deadlines
   - Dependencies between tasks

3. OPEN QUESTIONS / UNRESOLVED
   - Issues raised but not decided
   - Topics deferred to future meetings

4. KEY CONTEXT (brief)
   - What problem is being solved
   - Any important background mentioned

Output in markdown. Be concise but don't lose critical details.
Avoid generic meeting fluff ("the team discussed..."). 
If anything is unclear, mark it with 'UNCLEAR' at the start of the sentence for human review. 

## Organisation
/Notulist
  /src
  /audio-files
  /transcripts
  /meeting-notes

## Modular commands
The first phase uses only commands and has no interface. The application has the following commands:

```bash
# Record audio (saves to audio-files/)
python src/notulist.py record --device=default

# Transcribe (saves to transcripts/)
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --model=base

# Transcribe with speaker identification (requires HF_AUTH_TOKEN)
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --model=base --enable-diarization --num-speakers=2

# Transcribe with glossary corrections for improved accuracy
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --glossary=.glossary.txt

# Transcribe using a meeting preset (recommended for recurring meetings)
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --preset standup

# Summarize (saves to meeting-notes/)
python src/notulist.py summarize transcripts/meeting_2025-10-16.txt --prompt=prompts/default_prompt.txt
```

### Meeting Presets

For recurring meetings, use presets to save time on configuration. Presets store default language and participant count settings.

**Default presets available:**
- `standup` - English, 2-6 participants
- `checkin` - Dutch, 2-4 participants
- `general` - Dutch, many participants (auto-detect)
- `dutch-1on1` - Dutch, 2 speakers
- `english-1on1` - English, 2 speakers

**Usage:**
```bash
# List available presets
python src/notulist.py list-presets

# Use a preset
python src/notulist.py transcribe audio.wav --preset standup

# Create custom preset
python src/notulist.py add-preset team-sync --language en --num-speakers 8

# Override preset values
python src/notulist.py transcribe audio.wav --preset standup --language nl
```

See [PRESETS.md](PRESETS.md) for detailed documentation on managing and using presets.

### Database Tracking

Notulist automatically tracks all recordings, transcriptions, and summaries in a SQLite database. This provides:
- Complete pipeline history (recording → transcription → summary)
- All transformation parameters used at each step
- Processing times and token usage
- Language detection and speaker counts
- Glossary corrections applied

**Database location:** `~/.notulist/notulist.db`

**Query the database:**
```bash
# List all recordings
python src/db_query.py recordings

# List all transcriptions
python src/db_query.py transcriptions

# List transcriptions for a specific recording
python src/db_query.py transcriptions --recording-id=1

# List all summaries
python src/db_query.py summaries

# Show complete pipeline chain for a summary
python src/db_query.py pipeline 1
```

The database automatically tracks:
- **Recordings**: filename, duration, sample rate, device info
- **Transcriptions**: Whisper model, device, language, diarization settings, glossary corrections
- **Summaries**: Claude model, token usage, prompt used, processing time

### Speaker Identification (Diarization)

Speaker identification helps reduce ambiguity in meeting notes by automatically detecting who said what. When enabled, transcripts will include speaker labels like `SPEAKER_00`, `SPEAKER_01`, etc.

**Requirements:**
1. Hugging Face authentication token (free)
2. Accept terms for pyannote models at: https://huggingface.co/pyannote/speaker-diarization-3.1
3. Set `HF_AUTH_TOKEN` in your `.env` file

**Usage:**
```bash
# Auto-detect number of speakers
python src/notulist.py transcribe audio.wav --enable-diarization

# Specify expected number of speakers (more accurate)
python src/notulist.py transcribe audio.wav --enable-diarization --num-speakers=3
```

**Output format:**
```
SPEAKER_00: We need to finish this by Friday.
SPEAKER_01: I'll handle the backend.
SPEAKER_00: Great, and I'll focus on the frontend.
```

The summarizer will automatically use speaker labels to track who made decisions and who is responsible for action items.

### Glossary-Based Corrections

Whisper often mishears domain-specific terms, names, and acronyms. The glossary feature applies corrections after transcription to fix these common mistakes.

**Create a glossary file** (`.glossary.txt`):
```
# People's names (helps Whisper during transcription)
John Smith
Jane Doe

# Corrections (wrong -> correct)
PET -> KET
pet -> KET
Acme Corporation -> ACME Corp
```

**Usage:**
```bash
python src/notulist.py transcribe audio.wav --glossary=.glossary.txt
```

**How it works:**
1. Names in the glossary guide Whisper during transcription (initial_prompt)
2. After transcription, corrections are applied using pattern matching
3. Corrections are case-sensitive and use word boundaries

**Tips:**
- Start with common mistakes you notice in your transcripts
- Add all variations (PET, pet, Pet) for thorough corrections
- Test and iterate - add corrections as you find new mistakes
- See `.glossary.txt` for more examples and format details

### Available Models

**Whisper Models** (faster-whisper):
- `base` - Fast, ~140MB, decent quality (recommended for PoC)
- `small` - ~460MB, better quality, still fast
- `medium` - ~1.5GB, high quality, slower
- `large-v3` - ~3GB, best quality, slowest

**Claude Models**:
- `claude-sonnet-4-5-20250929` (default)

### Project Structure

```
/notulist
  /src
    notulist.py         # Main CLI entry point
    recorder.py         # Audio recording module
    transcriber.py      # Whisper transcription
    diarizer.py         # Speaker diarization (optional)
    summarizer.py       # Claude API integration
    glossary.py         # Glossary corrections
    presets.py          # Meeting preset management
    database.py         # SQLite database tracking
    db_query.py         # Database query utility
  /audio-files          # .wav recordings
  /transcripts          # .txt transcripts
  /meeting-notes        # .md summaries
  /prompts
    default_prompt.txt  # The summarization prompt
  ~/.notulist/
    notulist.db         # SQLite database (auto-created)
    presets.json        # Meeting presets (auto-created)
  pyproject.toml        # uv dependency management
  .env.example          # Template for API keys
  PRESETS.md            # Meeting presets documentation
```

## Setup

### Dependencies
Using uv for dependency management:

```bash
uv sync
```

### Environment Variables
Copy `.env.example` to `.env` and add your API keys:

```
# Required for all functionality
ANTHROPIC_API_KEY=sk-ant-...

# Optional: Required only for speaker identification
HF_AUTH_TOKEN=your-hf-token-here
```

To get a Hugging Face token:
1. Create a free account at https://huggingface.co
2. Go to https://huggingface.co/settings/tokens
3. Create a new token (read access is sufficient)
4. Accept the pyannote model terms at https://huggingface.co/pyannote/speaker-diarization-3.1

## Technical Details

- **Audio Format**: WAV, 16kHz mono (optimal for Whisper)
- **File Naming**: `meeting_YYYY-MM-DD_HH-MM-SS` timestamps
- **API Keys**: Loaded from environment variables (never committed)
