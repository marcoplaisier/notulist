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

## Desktop app

Notulist is a native desktop app built in Rust with [Rune](https://github.com/anomalyco/rune). It runs the whole pipeline from one window:

- **Record**: pick a microphone, press the button, and watch the time and input level. If the microphone delivers only digital silence for a few seconds, the app warns you. Recordings are saved as 48 kHz mono WAV in `audio-files/`.
- **Transcribe**: runs the Python transcription below (Cohere Transcribe 2.0, glossary corrections, and speaker identification when `HF_AUTH_TOKEN` is set) and shows each stage as it happens.
- **Summarise**: streams notes from the local Qwen4 model and shows them as formatted Markdown while they're written.
- **Browse**: every meeting appears in the sidebar, with its notes and transcript.

Notes are written in English in the vault's meeting format, so you can file one without reshaping it. Each note is saved to `~/Notes/📥 Inbox/Notulist` as `<date> <title>.md`, with a title Qwen suggests. Notulist writes the front matter itself: `Date`, `type: meeting`, `attendees` (only the speaker names you've given), `tags`, empty `project` and `locatie` fields, and a `notulist` property that links the note to its recording. Qwen writes only the body: Context, Notes, Decisions, Actions and Follow-up.

The app finds a note anywhere in the vault by its `notulist` property, so you can rename it and move it to `Meeting Notes/` or anywhere else. *Summarise again* first moves the previous version to the vault's trash (`~/Notes/.trash`). For a note you've filed, it keeps the place, the file name and the front matter you filled in (`project`, `locatie`, extra tags), and replaces only the body. Notulist never touches the vault's Git repository.

Small talk (holidays, weather, catching up) is left out of every note. For anything else you want done differently in one meeting, type it in *Extra instructions for the summary*, on the meeting's Notes tab or on the recording page while you record: "Focus on the MuleSoft decisions", "Jan is Jan de Vries from CJIB". The instructions are saved with the meeting (`transcripts/<meeting>.instructions.txt`), used by every summary of it, and win over the standard prompt; they can't change the front matter or the file name.

Set `NOTULIST_NOTES_DIR` in `.env` to save new notes elsewhere. Notes from before this format stay in `meeting-notes/`, and the app shows them until a meeting gets a new note.

### Deleting a meeting

*Delete* on a meeting's page asks first, then deletes the recording, the transcript and the files that go with them (speaker names, timings, instructions) permanently, and moves the note to the Obsidian trash. A meeting that's recording or being processed can't be deleted.

### Who was speaking?

When a summary is ready and some speakers are still called `SPEAKER_00` and so on, you get a desktop notification ("Notes ready: 3 speakers to identify"); clicking it opens the meeting. A *Who was speaking?* panel at the top of the notes shows the three longest things each unnamed speaker said, with a play button for each, and a name field that suggests names you've used in earlier meetings. Naming a speaker changes the transcript and the note at once (the label throughout, and `attendees`), without summarising again. Give two labels the same name when diarization split one person in two. *Skip* hides the panel for that meeting; *Who was speaking?* on the Transcript tab brings it back. `UNKNOWN` is left alone: it's speech diarization couldn't give to one person.

### Correcting transcripts

The *Transcript* tab has a correction panel above the text:

- **Speaker names**: click a speaker (in the panel, or the label above any line) and type a name. Every line of that speaker changes, and the transcript file is saved. Names belong to that one meeting, because diarization numbers speakers per recording (SPEAKER_00 is a different person in the next meeting). They're kept in `transcripts/<meeting>.speakers.json` and come back if you transcribe the meeting again. *Identify speakers* is on by default; each transcription also saves its segment timings in `transcripts/<meeting>.segments.json`, so the app can play what a speaker said.
- **Wrong words**: type the wrong word and the right one, then *Replace all*. With *Remember for future transcripts* on (the default), the correction is also saved to `.glossary.txt`, so every later transcription gets it. A correction for a word that's already in the glossary updates that entry. Matching follows the glossary rules: case-sensitive, and a single word only matches as a whole word.

Corrections change the transcript, not notes already written: use *Summarise again* to update those.

With *Transcribe and summarise when I stop* switched on, a recording goes straight through both steps. Only one step runs at a time, because Cohere Transcribe and Qwen4 don't fit in 8 GB of VRAM together; Qwen4 unloads as soon as a summary is done.

```bash
app/install.sh                   # build and install, with an application-menu entry
cd app && cargo run --release    # or just build and open it
```

`install.sh` installs the binary into `~/.cargo/bin` and adds an icon and a menu entry under `~/.local/share`, all for the current user (no root needed). Run it again after pulling changes to update the installed app.

The app finds its data in the repository it was built from. Set `NOTULIST_HOME` to use another copy of the project. It reads `.env` from there as well.

Rust 1.99.1 is pinned in `app/rust-toolchain.toml` (rustup installs it automatically). On Linux the app needs `libxkbcommon`, `libwayland-client`, Vulkan, and PulseAudio or PipeWire, which are all standard on a desktop install.

```bash
cd app
cargo test                       # unit tests
NOTULIST_E2E_ROOT=<copy of the project> NOTULIST_E2E_STEM=<meeting stem> \
  cargo test -- --ignored        # real transcription + summary (GPU and Ollama)
cargo run -- --scene meeting --snap meeting.png   # render a screen headless (debug builds)
```

## Organisation
/Notulist
  /src
  /audio-files
  /transcripts
  /meeting-notes

## Modular commands
The desktop app drives these same steps; the Python commands still work on their own, and the app uses `transcribe` for transcription:

```bash
# Record audio (saves to audio-files/)
python src/notulist.py record --device=default

# Transcribe (saves to transcripts/)
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav

# Transcribe with speaker identification (requires HF_AUTH_TOKEN)
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --enable-diarization --num-speakers=2

# Transcribe with glossary corrections for improved accuracy
python src/notulist.py transcribe audio-files/meeting_2025-10-16.wav --glossary=.glossary.txt

# Summarize (saves to ~/Notes/📥 Inbox/Notulist, or NOTULIST_NOTES_DIR)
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
  /app                  # Desktop app (Rust + Rune)
    src/main.rs         # Window setup, .env, scenes for headless snapshots
    src/app.rs          # State: recording, job queue, worker threads
    src/ui.rs           # Sidebar, recording page, meeting page
    src/library.rs      # Meetings on disk, by file stem
    src/summarize.rs    # Local Qwen4 via Ollama (loopback only)
    src/transcribe.rs   # Runs the Python transcriber
  /src
    notulist.py         # Main CLI entry point
    recorder.py         # Audio recording module
    transcriber.py      # Transcription (Whisper or Cohere)
    cohere_asr.py       # Cohere Transcribe 2.0 backend
    diarizer.py         # Speaker diarization (optional)
    summarizer.py       # Local summarization via Ollama
  /audio-files          # .wav recordings
  /transcripts          # .txt transcripts
  /meeting-notes        # .md summaries from before the notes moved to ~/Notes/📥 Inbox/Notulist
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
Copy `.env.example` to `.env`. No API key is needed; every setting is optional:

```
# Where meeting notes are saved (default: ~/Notes/📥 Inbox/Notulist)
NOTULIST_NOTES_DIR=~/Notes/📥 Inbox/Notulist

# Required only for speaker identification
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
