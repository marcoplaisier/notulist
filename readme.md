# Notulist

The diligent meeting note taker powered by AI. 

Notulist listens to your meeting, transcribes the meeting, and then summarizes it business-style with focus on decisions and todo's. 

## Hardware

- RØDE NT-USB - Mini Microphone
- GeForce 3060Ti

## Software

- pyaudio for recording
- Cohere Transcribe 2.0 (default) or faster-whisper for transcription
- pyannote.audio for speaker diarization (optional)
- Python Markdown for creating compliant markdown files

## Privacy: everything runs locally
Recording, transcription, diarization and summarization all run on this computer; no audio, transcript or summary is sent anywhere.

- Summaries come from **Qwen4** served by [Ollama](https://ollama.com) on localhost. The summarizer refuses any Ollama host that is not localhost or a loopback address, so a stray `OLLAMA_HOST` cannot send a transcript off the machine.
- Hugging Face is used only to *download* model weights (Cohere Transcribe, pyannote); your audio is never uploaded.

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
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav

# Transcribe with speaker identification (requires HF_AUTH_TOKEN)
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --enable-diarization --num-speakers=2

# Transcribe with glossary corrections for improved accuracy
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --glossary=.glossary.txt

# Summarize (saves to meeting-notes/)
python src/notulist.py summarize transcripts/meeting_2025-10-16.txt --prompt=prompts/default_prompt.txt

# Summarize with more reasoning (slower; levels: off, low, high, xhigh)
python src/notulist.py summarize transcripts/meeting_2025-10-16.txt --think=high
```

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

**Cohere Transcribe 2.0** (default; runs locally via transformers):
- `cohere-2.0` - 2B params, ~6GB VRAM peak, more accurate than Whisper on Dutch meetings; a 71-minute meeting takes ~35s on a 3060 Ti
- `cohere-2.0-nano` - 0.5B params, lighter, slightly less accurate
- Uses word timestamps to build segments, so `--enable-diarization` works as with Whisper
- Detects the language when `--language` is omitted
- Glossaries apply corrections only: the model takes no initial prompt

**Whisper Models** (faster-whisper):
- `base` - Fast, ~140MB, decent quality
- `small` - ~460MB, better quality, still fast
- `medium` - ~1.5GB, high quality, slower
- `large-v3` - ~3GB, best quality, slowest

**Summarization model** (local, via Ollama):
- `qwen4` (default) - 35B MoE (3B active), Q4_K_M, ~18 GB with a 32k context; doesn't fit in 8 GB VRAM, so Ollama splits it ~75/25 CPU/GPU. A 45-minute meeting (43k characters) takes about 2 minutes with `--think=low`.
- Any other pulled Ollama model works with `--model`, e.g. `qwen3.5:9b` fits entirely in VRAM and is faster, at lower quality.
- The context window is sized per transcript (about 3 characters per token plus 16k tokens for the answer), so long meetings are never silently truncated.

### Project Structure

```
/notulist
  /src
    notulist.py         # Main CLI entry point
    recorder.py         # Audio recording module
    transcriber.py      # Transcription (Whisper or Cohere)
    cohere_asr.py       # Cohere Transcribe 2.0 backend
    diarizer.py         # Speaker diarization (optional)
    summarizer.py       # Local summarization via Ollama
  /audio-files          # .wav recordings
  /transcripts          # .txt transcripts
  /meeting-notes        # .md summaries
  /prompts
    default_prompt.txt  # The summarization prompt
  pyproject.toml        # uv dependency management
  .env.example          # Template for API keys
```

## Setup

### Dependencies
Using uv for dependency management:

```bash
uv sync
```

### Local summarization model
Install [Ollama](https://ollama.com) and pull the model:

```bash
ollama pull qwen4
```

Ollama listens on `http://127.0.0.1:11434` by default. Set `OLLAMA_HOST` only to use another local port; non-loopback hosts are refused.

### Environment Variables
Copy `.env.example` to `.env`. No API key is needed; the only setting is optional:

```
# Optional: Required only for speaker identification
HF_AUTH_TOKEN=your-hf-token-here
```

To get a Hugging Face token:
1. Create a free account at https://huggingface.co
2. Go to https://huggingface.co/settings/tokens
3. Create a new token (read access is sufficient)
4. Accept the pyannote model terms at https://huggingface.co/pyannote/speaker-diarization-3.1

## Technical Details

- **Audio Format**: WAV, recorded at 48 kHz mono; converted to 16 kHz mono at transcription time (the rate both Cohere and Whisper use)
- **File Naming**: `meeting_YYYY-MM-DD_HH-MM-SS` timestamps
- **Tokens**: Loaded from environment variables (never committed)
