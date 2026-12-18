//! Identifying a meeting's speakers by hand: which speakers still carry diarization's label, a few
//! of the longest things each said (with timings, so they can be played), and names given in
//! earlier meetings to suggest.

use std::collections::BTreeSet;
use std::path::Path;

use crate::corrections::{self, SpeakerNames};

/// Lines shown per speaker.
pub const SAMPLES: usize = 3;
/// Longest stretch played for one line, in seconds: enough to recognise a voice.
pub const MAX_CLIP_SECONDS: f64 = 20.0;
/// Characters of a line shown before it is cut off.
const MAX_SAMPLE_CHARS: usize = 220;
/// Segments of one speaker with a gap below this are one turn.
const TURN_GAP_SECONDS: f64 = 1.5;

/// One timed stretch of speech, as the transcriber saved it.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub speaker: Option<String>,
    pub text: String,
}

/// Something a speaker said, with where it is in the recording when known.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub text: String,
    pub at: Option<(f64, f64)>,
}

/// The transcriber's segment timings (`<meeting>.segments.json`); empty when there are none.
pub fn load_segments(path: &Path) -> Vec<Segment> {
    let Some(json) = std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    else {
        return Vec::new();
    };
    json.as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| {
            Some(Segment {
                start: s["start"].as_f64()?,
                end: s["end"].as_f64()?,
                speaker: s["speaker"].as_str().map(str::to_owned),
                text: s["text"].as_str().unwrap_or_default().to_owned(),
            })
        })
        .collect()
}

/// Speakers still known only by diarization's label, in order of first appearance.
pub fn unnamed(transcript: &str, names: &SpeakerNames) -> Vec<String> {
    corrections::speakers(transcript, names)
        .into_iter()
        .filter(|s| corrections::is_diarized_label(s))
        .collect()
}

/// The longest things `label` said: whole turns from the timings when there are any, else the
/// transcript's lines (which can't be played).
pub fn samples(segments: &[Segment], transcript: &str, label: &str) -> Vec<Sample> {
    let mut turns: Vec<Segment> = Vec::new();
    for s in segments.iter().filter(|s| s.speaker.as_deref() == Some(label)) {
        match turns.last_mut() {
            Some(t) if s.start - t.end < TURN_GAP_SECONDS && !said_between(segments, t.end, s.start, label) => {
                t.end = s.end;
                t.text.push(' ');
                t.text.push_str(&s.text);
            }
            _ => turns.push(s.clone()),
        }
    }
    let mut found: Vec<Sample> = if turns.is_empty() {
        let prefix = format!("{label}: ");
        transcript
            .lines()
            .filter_map(|l| l.strip_prefix(&prefix))
            .map(|said| Sample {
                text: said.trim().to_owned(),
                at: None,
            })
            .collect()
    } else {
        turns
            .into_iter()
            .map(|t| Sample {
                text: t.text.trim().to_owned(),
                at: Some((t.start, t.end)),
            })
            .collect()
    };
    found.sort_by(|a, b| length(b).total_cmp(&length(a)));
    found.truncate(SAMPLES);
    // Shown in the order they were said.
    found.sort_by(|a, b| start(a).total_cmp(&start(b)));
    for s in &mut found {
        s.text = shorten(&s.text);
    }
    found
}

/// Whether anyone but `label` spoke between `from` and `to`.
fn said_between(segments: &[Segment], from: f64, to: f64, label: &str) -> bool {
    segments
        .iter()
        .any(|s| s.speaker.as_deref() != Some(label) && s.start >= from && s.start < to)
}

fn length(s: &Sample) -> f64 {
    s.at.map_or(s.text.len() as f64, |(a, b)| b - a)
}

fn start(s: &Sample) -> f64 {
    s.at.map_or(0.0, |(a, _)| a)
}

fn shorten(text: &str) -> String {
    if text.chars().count() <= MAX_SAMPLE_CHARS {
        return text.to_owned();
    }
    let cut: String = text.chars().take(MAX_SAMPLE_CHARS).collect();
    let cut = cut.rfind(' ').map_or(cut.as_str(), |i| &cut[..i]);
    format!("{cut}…")
}

/// Every name given to a speaker in any meeting, sorted.
pub fn known_names(transcript_dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(transcript_dir) else {
        return Vec::new();
    };
    let mut names = BTreeSet::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.to_string_lossy().ends_with(".speakers.json") {
            names.extend(corrections::load_names(&path).into_values());
        }
    }
    names.into_iter().collect()
}

/// Up to `n` of `known` that fit what has been typed: names starting with it first, then names
/// with a word starting with it. Nothing typed suggests the first `n`.
pub fn suggestions(known: &[String], typed: &str, n: usize) -> Vec<String> {
    let typed = typed.trim().to_lowercase();
    let starts = |name: &String| name.to_lowercase().starts_with(&typed);
    let word_starts = |name: &String| name.to_lowercase().split_whitespace().any(|w| w.starts_with(&typed));
    known
        .iter()
        .filter(|name| starts(name))
        .chain(known.iter().filter(|name| !starts(name) && word_starts(name)))
        .filter(|name| name.to_lowercase() != typed)
        .take(n)
        .cloned()
        .collect()
}

/// Meetings whose speaker identification was skipped, one stem per line in `path`.
pub fn skipped(path: &Path) -> BTreeSet<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect()
}

pub fn set_skipped(path: &Path, stem: &str, skip: bool) -> Result<(), String> {
    let mut all = skipped(path);
    if skip {
        all.insert(stem.to_owned());
    } else {
        all.remove(stem);
    }
    let text: String = all.iter().map(|s| format!("{s}\n")).collect();
    std::fs::write(path, text).map_err(|e| format!("Could not save {}: {e}", path.display()))
}

/// `start..end` seconds of a WAV file as samples (all channels interleaved), the sample rate and
/// the channel count, cut to [`MAX_CLIP_SECONDS`].
pub fn read_clip(wav: &Path, start: f64, end: f64) -> Result<(Vec<f32>, u32, u16), String> {
    let mut reader = hound::WavReader::open(wav).map_err(|e| format!("Could not open the recording: {e}"))?;
    let spec = reader.spec();
    let rate = f64::from(spec.sample_rate);
    let first = (start.max(0.0) * rate) as u32;
    let frames = ((end - start).clamp(0.0, MAX_CLIP_SECONDS) * rate) as usize;
    let first = first.min(reader.duration());
    reader
        .seek(first)
        .map_err(|e| format!("Could not read the recording: {e}"))?;
    let count = frames * usize::from(spec.channels);
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().take(count).filter_map(Result::ok).collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .take(count)
                .filter_map(Result::ok)
                .map(|s| s as f32 * scale)
                .collect()
        }
    };
    if samples.is_empty() {
        return Err("Nothing to play at that point of the recording".into());
    }
    Ok((samples, spec.sample_rate, spec.channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f64, end: f64, speaker: &str, text: &str) -> Segment {
        Segment {
            start,
            end,
            speaker: Some(speaker.to_owned()),
            text: text.to_owned(),
        }
    }

    #[test]
    fn only_labels_count_as_unnamed() {
        let names: SpeakerNames = [("SPEAKER_00".to_owned(), "Marco".to_owned())].into();
        let t = "Marco: Hoi.\nSPEAKER_01: Hallo.\nUNKNOWN: ...\nSPEAKER_02: Ja.\nSPEAKER_01: Nee.\n";
        assert_eq!(unnamed(t, &names), ["SPEAKER_01", "SPEAKER_02"]);
    }

    #[test]
    fn samples_are_the_longest_turns_in_spoken_order() {
        let segments = [
            seg(0.0, 2.0, "SPEAKER_00", "Kort."),
            seg(2.5, 10.0, "SPEAKER_01", "Ander."),
            seg(10.5, 20.0, "SPEAKER_00", "Lang deel een."),
            seg(20.5, 30.0, "SPEAKER_00", "en deel twee."),
            seg(31.0, 33.0, "SPEAKER_01", "x"),
            seg(40.0, 45.0, "SPEAKER_00", "Midden."),
            seg(50.0, 53.0, "SPEAKER_00", "Drie."),
        ];
        let found = samples(&segments, "", "SPEAKER_00");
        assert_eq!(
            found,
            [
                Sample {
                    text: "Lang deel een. en deel twee.".into(),
                    at: Some((10.5, 30.0))
                },
                Sample {
                    text: "Midden.".into(),
                    at: Some((40.0, 45.0))
                },
                Sample {
                    text: "Drie.".into(),
                    at: Some((50.0, 53.0))
                },
            ]
        );
    }

    #[test]
    fn without_timings_the_transcript_lines_are_used() {
        let t = "SPEAKER_00: Een korte.\nSPEAKER_01: Iets.\nSPEAKER_00: Een veel langere zin hier.\n";
        let found = samples(&[], t, "SPEAKER_00");
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|s| s.at.is_none()));
        assert!(shorten(&"woord ".repeat(100)).ends_with('…'));
    }

    #[test]
    fn suggestions_prefer_names_starting_with_what_was_typed() {
        let known: Vec<String> = ["Ann de Wit", "Jan de Vries", "Marco", "Mariska"]
            .map(String::from)
            .into();
        assert_eq!(suggestions(&known, "mar", 5), ["Marco", "Mariska"]);
        assert_eq!(suggestions(&known, "vr", 5), ["Jan de Vries"]);
        assert_eq!(suggestions(&known, "", 2), ["Ann de Wit", "Jan de Vries"]);
        assert_eq!(
            suggestions(&known, "marco", 5),
            Vec::<String>::new(),
            "a full match needs no suggestion"
        );
    }

    #[test]
    fn names_skips_and_clips_round_trip() {
        let dir = std::env::temp_dir().join(format!("notulist-identify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        corrections::save_names(
            &dir.join("meeting_a.speakers.json"),
            &[("SPEAKER_00".to_owned(), "Marco".to_owned())].into(),
        )
        .unwrap();
        corrections::save_names(
            &dir.join("meeting_b.speakers.json"),
            &[
                ("SPEAKER_03".to_owned(), "Ann".to_owned()),
                ("SPEAKER_04".to_owned(), "Marco".to_owned()),
            ]
            .into(),
        )
        .unwrap();
        assert_eq!(known_names(&dir), ["Ann", "Marco"]);

        let list = dir.join("skipped.txt");
        set_skipped(&list, "meeting_a", true).unwrap();
        set_skipped(&list, "meeting_b", true).unwrap();
        set_skipped(&list, "meeting_a", false).unwrap();
        assert_eq!(skipped(&list).into_iter().collect::<Vec<_>>(), ["meeting_b"]);

        let wav = dir.join("a.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 1000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav, spec).unwrap();
        for i in 0..60_000 {
            w.write_sample((i % 100) as i16).unwrap();
        }
        w.finalize().unwrap();
        let (samples, rate, channels) = read_clip(&wav, 2.0, 3.0).unwrap();
        assert_eq!((samples.len(), rate, channels), (1000, 1000, 1));
        assert_eq!(read_clip(&wav, 0.0, 59.0).unwrap().0.len(), 20_000, "clips are capped");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
