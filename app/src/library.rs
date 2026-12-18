//! The meeting library: every meeting is a stem such as `meeting_2026-12-17_09-58-21` with up to
//! three files, one per stage, in the project's folders.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;

pub const AUDIO_DIR: &str = "audio-files";
pub const TRANSCRIPT_DIR: &str = "transcripts";
pub const NOTES_DIR: &str = "meeting-notes";

const STEM_PREFIX: &str = "meeting_";
const STEM_TIME: &str = "%Y-%m-%d_%H-%M-%S";
/// Length of a formatted `STEM_TIME`.
const STAMP_LEN: usize = 19;

/// One meeting and which of its files exist.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meeting {
    pub stem: String,
    pub audio: bool,
    pub transcript: bool,
    pub notes: bool,
}

impl Meeting {
    /// When the recording started, read from the stem.
    pub fn started(&self) -> Option<NaiveDateTime> {
        parse_stem(&self.stem)
    }

    /// "17 Dec 2026, 09:58", plus any suffix after the timestamp ("· medium"), or the stem
    /// when it carries no timestamp.
    pub fn title(&self) -> String {
        let Some(t) = self.started() else {
            return self.stem.clone();
        };
        let when = t.format("%-d %b %Y, %H:%M").to_string();
        let suffix =
            self.stem[STEM_PREFIX.len() + STAMP_LEN..].trim_matches(|c: char| c == '_' || c == '-' || c == ' ');
        if suffix.is_empty() {
            when
        } else {
            format!("{when} · {suffix}")
        }
    }

    pub fn stage(&self) -> &'static str {
        if self.notes {
            "Notes ready"
        } else if self.transcript {
            "Transcribed"
        } else {
            "Audio only"
        }
    }
}

/// Where a meeting's files live, under the project root.
#[derive(Clone, Debug)]
pub struct Paths {
    pub root: PathBuf,
}

impl Paths {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn audio(&self, stem: &str) -> PathBuf {
        self.root.join(AUDIO_DIR).join(format!("{stem}.wav"))
    }

    pub fn transcript(&self, stem: &str) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR).join(format!("{stem}.txt"))
    }

    pub fn notes(&self, stem: &str) -> PathBuf {
        self.root.join(NOTES_DIR).join(format!("{stem}.md"))
    }

    pub fn prompt(&self) -> PathBuf {
        self.root.join("prompts").join("default_prompt.txt")
    }

    pub fn glossary(&self) -> PathBuf {
        self.root.join(".glossary.txt")
    }

    /// Every meeting with at least one file, newest first.
    pub fn scan(&self) -> Vec<Meeting> {
        let mut found: BTreeMap<String, Meeting> = BTreeMap::new();
        let mut add = |dir: &str, ext: &str, mark: fn(&mut Meeting)| {
            for stem in stems_in(&self.root.join(dir), ext) {
                let m = found.entry(stem.clone()).or_insert(Meeting {
                    stem,
                    audio: false,
                    transcript: false,
                    notes: false,
                });
                mark(m);
            }
        };
        add(AUDIO_DIR, "wav", |m| m.audio = true);
        add(TRANSCRIPT_DIR, "txt", |m| m.transcript = true);
        add(NOTES_DIR, "md", |m| m.notes = true);
        let mut meetings: Vec<Meeting> = found.into_values().collect();
        // Timestamped stems sort by time; anything else goes to the bottom.
        meetings.sort_by(|a, b| b.started().cmp(&a.started()).then_with(|| b.stem.cmp(&a.stem)));
        meetings
    }
}

/// A new stem for a recording starting at `time`, matching the CLI's file names.
pub fn stem_at(time: NaiveDateTime) -> String {
    format!("{STEM_PREFIX}{}", time.format(STEM_TIME))
}

pub fn parse_stem(stem: &str) -> Option<NaiveDateTime> {
    let rest = stem.strip_prefix(STEM_PREFIX)?;
    // Allow a suffix after the timestamp, as in "meeting_..._09-58-21-small model".
    let stamp = rest.get(..STAMP_LEN)?;
    NaiveDateTime::parse_from_str(stamp, STEM_TIME).ok()
}

/// Stems of the files in `dir` with extension `ext`, skipping hidden files such as `.gitkeep`.
fn stems_in(dir: &Path, ext: &str) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == ext))
        .filter_map(|p| p.file_stem()?.to_str().map(str::to_owned))
        .filter(|s| !s.starts_with('.'))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(root: &Path, dir: &str, name: &str) {
        std::fs::create_dir_all(root.join(dir)).unwrap();
        std::fs::write(root.join(dir).join(name), "x").unwrap();
    }

    fn temp_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("notulist-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn scan_joins_stages_by_stem_and_sorts_newest_first() {
        let root = temp_root("scan");
        touch(&root, AUDIO_DIR, "meeting_2025-10-16_21-13-44.wav");
        touch(&root, AUDIO_DIR, "meeting_2026-12-17_09-58-21.wav");
        touch(&root, TRANSCRIPT_DIR, "meeting_2026-12-17_09-58-21.txt");
        touch(&root, NOTES_DIR, "meeting_2026-12-17_09-58-21.md");
        touch(&root, NOTES_DIR, ".gitkeep");

        let meetings = Paths::new(&root).scan();
        assert_eq!(meetings.len(), 2);
        assert_eq!(meetings[0].stem, "meeting_2026-12-17_09-58-21");
        assert!(meetings[0].audio && meetings[0].transcript && meetings[0].notes);
        assert_eq!(meetings[1].stage(), "Audio only");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn stems_round_trip_and_tolerate_suffixes() {
        let t = parse_stem("meeting_2026-12-17_09-58-21").unwrap();
        assert_eq!(stem_at(t), "meeting_2026-12-17_09-58-21");
        assert_eq!(
            parse_stem("meeting_2025-10-16_21-40-27-small model"),
            parse_stem("meeting_2025-10-16_21-40-27")
        );
        assert!(parse_stem("notes").is_none());
    }

    #[test]
    fn title_is_readable() {
        let m = Meeting {
            stem: "meeting_2026-12-17_09-58-21".into(),
            audio: true,
            transcript: false,
            notes: false,
        };
        assert_eq!(m.title(), "17 Dec 2026, 09:58");
        let variant = Meeting {
            stem: "meeting_2025-11-07_09-56-02_medium".into(),
            ..m
        };
        assert_eq!(variant.title(), "7 Nov 2025, 09:56 · medium");
    }
}
