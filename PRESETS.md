# Meeting Presets

Meeting presets allow you to save default configurations for recurring meetings, making it faster and easier to transcribe common meeting types.

## Default Presets

The following presets are available by default:

- **standup**: English standup meeting with 2-6 participants (4 speakers default)
- **checkin**: Dutch check-in with 2-4 participants (3 speakers default)
- **general**: Dutch meeting with many participants (auto-detect speakers)
- **dutch-1on1**: Dutch one-on-one meeting (2 speakers)
- **english-1on1**: English one-on-one meeting (2 speakers)

## Using Presets

### Transcribe with a preset

```bash
python src/notulist.py transcribe audio.wav --preset standup
```

This will automatically apply:
- Language: English
- Number of speakers: 4
- Enable diarization: Yes

### Override preset values

You can override individual preset values with CLI flags:

```bash
# Use standup preset but change to Dutch
python src/notulist.py transcribe audio.wav --preset standup --language nl

# Use checkin preset but specify exact speaker count
python src/notulist.py transcribe audio.wav --preset checkin --num-speakers 4

# Use preset but disable diarization
python src/notulist.py transcribe audio.wav --preset general --no-diarization
```

## Managing Presets

### List all presets

```bash
python src/notulist.py list-presets
```

### Add a new preset

```bash
python src/notulist.py add-preset team-meeting \
  --language en \
  --num-speakers 8 \
  --description "Weekly team meeting with 8 people"
```

For auto-detect speakers, omit the `--num-speakers` flag:

```bash
python src/notulist.py add-preset all-hands \
  --language en \
  --description "Company all-hands with many participants"
```

### Update an existing preset

Use the same command as adding - it will overwrite the existing preset:

```bash
python src/notulist.py add-preset standup \
  --language en \
  --num-speakers 5 \
  --description "Updated standup configuration"
```

### Delete a preset

```bash
python src/notulist.py delete-preset team-meeting
```

## Preset Storage

Presets are stored in JSON format at `~/.notulist/presets.json`. You can also edit this file directly if needed.

Example preset format:

```json
{
  "standup": {
    "language": "en",
    "num_speakers": 4,
    "description": "English standup meeting with 2-6 participants"
  },
  "general": {
    "language": "nl",
    "num_speakers": null,
    "description": "Dutch meeting with many participants (auto-detect)"
  }
}
```

## Preset Behavior

- When using a preset with `num_speakers` specified, diarization is automatically enabled
- CLI flags always override preset values
- Use `--no-diarization` to explicitly disable diarization even when a preset specifies speakers
- If no language is specified and no preset is used, language will be auto-detected
- If no num_speakers is specified and no preset is used, speaker count will be auto-detected

## Examples

```bash
# Quick standup transcription
python src/notulist.py transcribe daily-standup.wav --preset standup

# One-on-one in Dutch
python src/notulist.py transcribe meeting.wav --preset dutch-1on1

# General meeting with auto-detection
python src/notulist.py transcribe town-hall.wav --preset general

# Custom preset for specific team
python src/notulist.py add-preset backend-team \
  --language en \
  --num-speakers 6 \
  --description "Backend team sync"

python src/notulist.py transcribe sync.wav --preset backend-team
```
