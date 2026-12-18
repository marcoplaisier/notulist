//! The meeting library: every meeting is a stem such as `meeting_2026-12-17_09-58-21` with up to
//! three files, one per stage: audio and transcript in the project's folders, notes anywhere in
//! the Obsidian vault (found by their `notulist` property).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;

use crate::notes;

pub const AUDIO_DIR: &str = "audio-files";
pub const TRANSCRIPT_DIR: &str = "transcripts";
/// Where notes used to go, inside the project. Still read, so older meetings keep their notes.
pub const LEGACY_NOTES_DIR: &str = "meeting-notes";
/// Where new notes go unless `NOTULIST_NOTES_DIR` says otherwise: a folder of their own in the
/// Obsidian vault's inbox.
pub const DEFAULT_NOTES_DIR: &str = "~/Notes/📥 Inbox/Notulist";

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
    /// Where this meeting's notes are, if it has any.
    pub notes: Option<PathBuf>,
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
        if self.notes.is_some() {
            "Notes ready"
        } else if self.transcript {
            "Transcribed"
        } else {
            "Audio only"
        }
    }
}

/// `NOTULIST_NOTES_DIR` when set, else [`DEFAULT_NOTES_DIR`], with a leading `~` expanded.
pub fn notes_dir_from_env() -> PathBuf {
    let dir = std::env::var("NOTULIST_NOTES_DIR")
        .ok()
        .filter(|d| !d.trim().is_empty());
    expand_home(
        dir.as_deref().unwrap_or(DEFAULT_NOTES_DIR),
        std::env::var_os("HOME").map(PathBuf::from),
    )
}

fn expand_home(path: &str, home: Option<PathBuf>) -> PathBuf {
    match (path.strip_prefix('~'), home) {
        (Some(""), Some(home)) => home,
        (Some(rest), Some(home)) if rest.starts_with('/') => home.join(&rest[1..]),
        _ => PathBuf::from(path),
    }
}

/// Where a meeting's files live: audio and transcripts under the project root, notes in the
/// notes folder.
#[derive(Clone, Debug)]
pub struct Paths {
    pub root: PathBuf,
    pub notes_dir: PathBuf,
}

impl Paths {
    pub fn new(root: impl Into<PathBuf>, notes_dir: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            notes_dir: notes_dir.into(),
        }
    }

    pub fn audio(&self, stem: &str) -> PathBuf {
        self.root.join(AUDIO_DIR).join(format!("{stem}.wav"))
    }

    pub fn transcript(&self, stem: &str) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR).join(format!("{stem}.txt"))
    }

    /// The Obsidian vault the notes folder is in.
    pub fn vault(&self) -> PathBuf {
        notes::vault_root(&self.notes_dir)
    }

    /// Where notes written before notes had front matter are: named after the meeting, in the
    /// notes folder or the project's old notes folder.
    pub fn old_notes(&self, stem: &str) -> Option<PathBuf> {
        [&self.notes_dir, &self.root.join(LEGACY_NOTES_DIR)]
            .into_iter()
            .map(|dir| dir.join(format!("{stem}.md")))
            .find(|p| p.is_file())
    }

    /// This meeting's notes: the note in the vault that links to it, or else an older note.
    pub fn find_notes(&self, stem: &str) -> Option<PathBuf> {
        notes::index(&self.vault())
            .remove(stem)
            .or_else(|| self.old_notes(stem))
    }

    pub fn prompt(&self) -> PathBuf {
        self.root.join("prompts").join("default_prompt.txt")
    }

    /// The names given to this meeting's speakers, next to its transcript.
    pub fn speaker_names(&self, stem: &str) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR).join(format!("{stem}.speakers.json"))
    }

    /// Extra instructions for this meeting's summary, next to its transcript.
    pub fn instructions(&self, stem: &str) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR).join(format!("{stem}.instructions.txt"))
    }

    /// The transcriber's segment timings for this meeting.
    pub fn segments(&self, stem: &str) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR).join(format!("{stem}.segments.json"))
    }

    /// Every file of this meeting in the project: recording, transcript and what goes with it.
    pub fn meeting_files(&self, stem: &str) -> Vec<PathBuf> {
        vec![
            self.audio(stem),
            self.transcript(stem),
            self.speaker_names(stem),
            self.segments(stem),
            self.instructions(stem),
        ]
    }

    /// Meetings whose speaker identification was skipped.
    pub fn identify_skipped(&self) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR).join("identify-skipped.txt")
    }

    pub fn transcript_dir(&self) -> PathBuf {
        self.root.join(TRANSCRIPT_DIR)
    }

    pub fn glossary(&self) -> PathBuf {
        self.root.join(".glossary.txt")
    }

    /// Every meeting with at least one file, newest first.
    pub fn scan(&self) -> Vec<Meeting> {
        let mut found: BTreeMap<String, Meeting> = BTreeMap::new();
        for stem in stems_in(&self.root.join(AUDIO_DIR), "wav") {
            entry(&mut found, stem).audio = true;
        }
        for stem in stems_in(&self.root.join(TRANSCRIPT_DIR), "txt") {
            entry(&mut found, stem).transcript = true;
        }
        // Older notes first, so a note in the vault that links to the meeting wins.
        for dir in [self.root.join(LEGACY_NOTES_DIR), self.notes_dir.clone()] {
            for stem in stems_in(&dir, "md") {
                let path = dir.join(format!("{stem}.md"));
                entry(&mut found, stem).notes = Some(path);
            }
        }
        for (stem, path) in notes::index(&self.vault()) {
            if parse_stem(&stem).is_some() {
                entry(&mut found, stem).notes = Some(path);
            }
        }
        let mut meetings: Vec<Meeting> = found.into_values().collect();
        // Timestamped stems sort by time; anything else goes to the bottom.
        meetings.sort_by(|a, b| b.started().cmp(&a.started()).then_with(|| b.stem.cmp(&a.stem)));
        meetings
    }
}

fn entry(found: &mut BTreeMap<String, Meeting>, stem: String) -> &mut Meeting {
    found.entry(stem.clone()).or_insert(Meeting {
        stem,
        audio: false,
        transcript: false,
        notes: None,
    })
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

/// Meeting stems of the files in `dir` with extension `ext`.
fn stems_in(dir: &Path, ext: &str) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == ext))
        .filter_map(|p| p.file_stem()?.to_str().map(str::to_owned))
        // Only meetings: the notes folder also holds the user's other notes.
        .filter(|s| parse_stem(s).is_some())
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
        std::fs::create_dir_all(root.join(".obsidian")).unwrap();
        touch(&root, AUDIO_DIR, "meeting_2025-10-16_21-13-44.wav");
        touch(&root, AUDIO_DIR, "meeting_2026-12-17_09-58-21.wav");
        touch(&root, TRANSCRIPT_DIR, "meeting_2026-12-17_09-58-21.txt");
        touch(&root, "Inbox", "meeting_2026-12-17_09-58-21.md");
        touch(&root, "Inbox", "Standup.md");
        std::fs::create_dir_all(root.join("Filed")).unwrap();
        std::fs::write(
            root.join("Filed/2026-12-18 Planning.md"),
            "---\nnotulist: meeting_2026-12-18_10-00-00\n---\n",
        )
        .unwrap();
        touch(&root, LEGACY_NOTES_DIR, "meeting_2025-10-16_21-13-44.md");
        touch(&root, LEGACY_NOTES_DIR, ".gitkeep");

        let paths = Paths::new(&root, root.join("Inbox"));
        let meetings = paths.scan();
        assert_eq!(meetings.len(), 3, "other notes in the inbox are not meetings");
        assert_eq!(
            meetings[0].notes,
            Some(root.join("Filed/2026-12-18 Planning.md")),
            "a note is found by its link, wherever it is"
        );
        assert_eq!(meetings[1].stem, "meeting_2026-12-17_09-58-21");
        assert!(meetings[1].audio && meetings[1].transcript);
        assert_eq!(
            meetings[1].notes,
            Some(root.join("Inbox/meeting_2026-12-17_09-58-21.md"))
        );
        assert_eq!(meetings[2].stage(), "Notes ready", "older notes are still found");
        assert_eq!(
            paths.find_notes("meeting_2026-12-18_10-00-00"),
            Some(root.join("Filed/2026-12-18 Planning.md"))
        );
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
    fn notes_dir_expands_home() {
        let home = Some(PathBuf::from("/home/u"));
        assert_eq!(
            expand_home(DEFAULT_NOTES_DIR, home.clone()),
            PathBuf::from("/home/u/Notes/📥 Inbox/Notulist")
        );
        assert_eq!(expand_home("~", home.clone()), PathBuf::from("/home/u"));
        assert_eq!(expand_home("/srv/notes", home.clone()), PathBuf::from("/srv/notes"));
        assert_eq!(expand_home("~other/x", home), PathBuf::from("~other/x"));
    }

    #[test]
    fn title_is_readable() {
        let m = Meeting {
            stem: "meeting_2026-12-17_09-58-21".into(),
            audio: true,
            transcript: false,
            notes: None,
        };
        assert_eq!(m.title(), "17 Dec 2026, 09:58");
        let variant = Meeting {
            stem: "meeting_2025-11-07_09-56-02_medium".into(),
            ..m
        };
        assert_eq!(variant.title(), "7 Nov 2025, 09:56 · medium");
    }
}
