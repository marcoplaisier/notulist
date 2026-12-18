//! Meeting notes in the Obsidian vault. A note is front matter written here (following the
//! vault's meeting template) plus a body the model writes. A `notulist` property links the note
//! to its meeting, so the note is still found after the user renames it or files it elsewhere in
//! the vault. Notes are never overwritten in place without the previous version going to the
//! vault's trash first.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;

/// The front-matter property that links a note to its meeting's stem.
pub const LINK_KEY: &str = "notulist";
/// Obsidian's own trash folder, at the root of the vault.
const TRASH_DIR: &str = ".trash";
/// Bytes read from each vault file when looking for the link: front matter sits at the top.
const HEAD_BYTES: usize = 4096;
/// Longest title kept in a file name, in characters.
const MAX_TITLE_CHARS: usize = 80;

/// The vault holding `notes_dir`: the nearest folder above it with an `.obsidian` folder, or the
/// notes folder itself when it is not inside a vault.
pub fn vault_root(notes_dir: &Path) -> PathBuf {
    notes_dir
        .ancestors()
        .find(|dir| dir.join(".obsidian").is_dir())
        .unwrap_or(notes_dir)
        .to_path_buf()
}

/// Every note in the vault carrying a `notulist` link, by meeting stem. Hidden folders (the
/// trash, `.obsidian`, `.git`) are skipped.
pub fn index(vault: &Path) -> HashMap<String, PathBuf> {
    let mut found = HashMap::new();
    let mut dirs = vec![vault.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file()
                && path.extension().is_some_and(|e| e == "md")
                && let Some(stem) = read_head(&path).as_deref().and_then(link_of)
            {
                found.insert(stem, path);
            }
        }
    }
    found
}

fn read_head(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(HEAD_BYTES);
    std::fs::File::open(path)
        .ok()?
        .take(HEAD_BYTES as u64)
        .read_to_end(&mut buf)
        .ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// The meeting a note links to, from its front matter.
pub fn link_of(text: &str) -> Option<String> {
    let (front, _) = split_front_matter(text)?;
    front.lines().find_map(|line| {
        let value = line.strip_prefix(LINK_KEY)?.trim_start().strip_prefix(':')?;
        let value = value.trim().trim_matches(|c| c == '"' || c == '\'');
        (!value.is_empty()).then(|| value.to_owned())
    })
}

/// A note's front matter (without the `---` lines) and its body, if it has front matter.
pub fn split_front_matter(text: &str) -> Option<(&str, &str)> {
    let rest = text.strip_prefix("---\n").or_else(|| text.strip_prefix("---\r\n"))?;
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end() == "---" {
            return Some((&rest[..offset], &rest[offset + line.len()..]));
        }
        offset += line.len();
    }
    None
}

/// A note without its front matter: what the app shows.
pub fn body(text: &str) -> &str {
    split_front_matter(text).map_or(text, |(_, body)| body).trim_start()
}

/// The model's answer split into a title (from a leading `Title:` line) and the note body.
pub fn split_title(answer: &str) -> (Option<String>, &str) {
    // Front matter is written here, not by the model: drop any it wrote anyway.
    let answer = split_front_matter(answer.trim_start())
        .map_or(answer, |(_, b)| b)
        .trim_start();
    let (first, rest) = answer.split_once('\n').unwrap_or((answer, ""));
    let first = first.trim().trim_start_matches('#').trim();
    let title = first
        .strip_prefix("Title:")
        .or_else(|| first.strip_prefix("**Title:**"))
        .or_else(|| first.strip_prefix("title:"));
    match title {
        Some(t) => {
            let t = t.trim().trim_matches(|c| c == '*' || c == '"').trim();
            ((!t.is_empty()).then(|| t.to_owned()), rest.trim_start())
        }
        None => (None, answer),
    }
}

/// `title` made safe as a file name and as an Obsidian link target.
pub fn clean_title(title: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '|' => '-',
            '*' | '?' | '"' | '<' | '>' | '#' | '^' | '[' | ']' => ' ',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let words = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = words.chars().take(MAX_TITLE_CHARS).collect();
    if words.chars().count() > MAX_TITLE_CHARS
        && let Some(cut) = out.rfind(' ')
    {
        out.truncate(cut);
    }
    out.trim_matches(|c: char| c == '.' || c == '-' || c.is_whitespace())
        .to_owned()
}

/// A free path for a new note in `dir`: "2026-12-17 Title.md", or "… 2.md" and up when taken.
pub fn new_note_path(dir: &Path, started: Option<NaiveDateTime>, title: Option<&str>) -> PathBuf {
    let title = title.map(clean_title).filter(|t| !t.is_empty());
    let name = match (started, title) {
        (Some(t), Some(title)) => format!("{} {title}", t.format("%Y-%m-%d")),
        (Some(t), None) => format!("{} Meeting {}", t.format("%Y-%m-%d"), t.format("%H.%M")),
        (None, Some(title)) => title,
        (None, None) => "Meeting".to_owned(),
    };
    free_path(dir, &name)
}

fn free_path(dir: &Path, name: &str) -> PathBuf {
    let first = dir.join(format!("{name}.md"));
    if !first.exists() {
        return first;
    }
    (2..)
        .map(|n| dir.join(format!("{name} {n}.md")))
        .find(|p| !p.exists())
        .expect("some numbered name is free")
}

/// What Notulist sets in a note's front matter.
pub struct Fields<'a> {
    pub stem: &'a str,
    pub date: Option<NaiveDateTime>,
    pub attendees: &'a [String],
}

impl Fields<'_> {
    fn date_block(&self) -> String {
        match self.date {
            Some(d) => format!("Date: {}\n", d.format("%Y-%m-%d")),
            None => "Date:\n".to_owned(),
        }
    }

    fn attendees_block(&self) -> String {
        let mut block = "attendees:\n".to_owned();
        for name in self.attendees {
            block.push_str(&format!("  - {}\n", yaml_scalar(name)));
        }
        block
    }

    fn link_block(&self) -> String {
        format!("{LINK_KEY}: {}\n", self.stem)
    }
}

/// Front matter for a new note, after the vault's meeting template.
pub fn new_front_matter(fields: &Fields) -> String {
    format!(
        "{}type: meeting\n{}tags:\n  - meeting\nproject:\nlocatie:\n{}",
        fields.date_block(),
        fields.attendees_block(),
        fields.link_block()
    )
}

/// `front` with Notulist's fields (Date, attendees, notulist) set and everything the user
/// added or filled in kept as written.
pub fn merge_front_matter(front: &str, fields: &Fields) -> String {
    let mut blocks = blocks(front);
    for (key, value) in [
        ("Date", fields.date_block()),
        ("attendees", fields.attendees_block()),
        (LINK_KEY, fields.link_block()),
    ] {
        match blocks.iter_mut().find(|(k, _)| k.as_deref() == Some(key)) {
            Some(block) => block.1 = value,
            None => blocks.push((Some(key.to_owned()), value)),
        }
    }
    blocks.into_iter().map(|(_, text)| text).collect()
}

/// Front matter cut into top-level properties, each with its indented or list lines.
fn blocks(front: &str) -> Vec<(Option<String>, String)> {
    let mut out: Vec<(Option<String>, String)> = Vec::new();
    for line in front.split_inclusive('\n') {
        let line = if line.ends_with('\n') {
            line.to_owned()
        } else {
            format!("{line}\n")
        };
        let top_level = !line.starts_with([' ', '\t', '-']) && !line.trim().is_empty();
        let key = line.split_once(':').map(|(k, _)| k.trim().to_owned());
        match (top_level, key, out.last_mut()) {
            (true, Some(key), _) => out.push((Some(key), line)),
            (_, _, Some(last)) => last.1.push_str(&line),
            _ => out.push((None, line)),
        }
    }
    out
}

/// `s` as a YAML scalar, quoted when it would otherwise read as something else.
fn yaml_scalar(s: &str) -> String {
    let plain = !s.is_empty()
        && !s.starts_with(|c: char| "-?:,[]{}#&*!|>'\"%@`".contains(c) || c.is_whitespace())
        && !s.contains(": ")
        && !s.contains(" #")
        && !s.ends_with(|c: char| c == ':' || c.is_whitespace());
    if plain {
        s.to_owned()
    } else {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

/// A complete note.
pub fn compose(front: &str, body: &str) -> String {
    format!("---\n{front}---\n\n{}\n", body.trim())
}

/// Moves `path` into the vault's trash, keeping its name (numbered when taken). Returns where
/// it went.
pub fn trash(vault: &Path, path: &Path) -> std::io::Result<PathBuf> {
    let dir = vault.join(TRASH_DIR);
    std::fs::create_dir_all(&dir)?;
    let name = path.file_stem().map_or("note".into(), |s| s.to_string_lossy());
    let target = free_path(&dir, &name);
    if std::fs::rename(path, &target).is_err() {
        // Another file system: copy, then remove.
        std::fs::copy(path, &target)?;
        std::fs::remove_file(path)?;
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn when() -> Option<NaiveDateTime> {
        crate::library::parse_stem("meeting_2026-12-17_09-58-21")
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("notulist-notes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn new_notes_follow_the_meeting_template() {
        let attendees = ["Marco".to_owned(), "Ann: PO".to_owned()];
        let front = new_front_matter(&Fields {
            stem: "meeting_2026-12-17_09-58-21",
            date: when(),
            attendees: &attendees,
        });
        assert_eq!(
            front,
            "Date: 2026-12-17\ntype: meeting\nattendees:\n  - Marco\n  - \"Ann: PO\"\ntags:\n  - meeting\n\
             project:\nlocatie:\nnotulist: meeting_2026-12-17_09-58-21\n"
        );
        let note = compose(&front, "## Context\nWhy.");
        assert_eq!(link_of(&note).as_deref(), Some("meeting_2026-12-17_09-58-21"));
        assert_eq!(body(&note), "## Context\nWhy.\n");
    }

    #[test]
    fn merging_keeps_what_the_user_filled_in() {
        let front = "Date: 2026-12-01\ntype: meeting\nattendees:\n  - Old\ntags:\n  - meeting\n  - mulesoft\n\
                     project: \"[[OM/Projects/NBA]]\"\nlocatie: Utrecht\nnotulist: meeting_2026-12-17_09-58-21\n";
        let merged = merge_front_matter(
            front,
            &Fields {
                stem: "meeting_2026-12-17_09-58-21",
                date: when(),
                attendees: &["Marco".to_owned()],
            },
        );
        assert_eq!(
            merged,
            "Date: 2026-12-17\ntype: meeting\nattendees:\n  - Marco\ntags:\n  - meeting\n  - mulesoft\n\
             project: \"[[OM/Projects/NBA]]\"\nlocatie: Utrecht\nnotulist: meeting_2026-12-17_09-58-21\n"
        );
        let added = merge_front_matter(
            "type: meeting\n",
            &Fields {
                stem: "s",
                date: None,
                attendees: &[],
            },
        );
        assert_eq!(added, "type: meeting\nDate:\nattendees:\nnotulist: s\n");
    }

    #[test]
    fn the_title_line_is_taken_off_the_answer() {
        assert_eq!(
            split_title("Title: DIAS as target system\n\n## Context\nx"),
            (Some("DIAS as target system".to_owned()), "## Context\nx")
        );
        assert_eq!(
            split_title("**Title:** Planning\n## Notes"),
            (Some("Planning".to_owned()), "## Notes")
        );
        assert_eq!(split_title("## Context\nx"), (None, "## Context\nx"));
        assert_eq!(
            split_title("---\nDate: x\n---\nTitle: T\nBody"),
            (Some("T".to_owned()), "Body")
        );
    }

    #[test]
    fn titles_become_safe_unique_file_names() {
        assert_eq!(
            clean_title("e-Justice: FCO / CJIB [draft] #2?"),
            "e-Justice- FCO - CJIB draft 2"
        );
        assert!(clean_title(&"word ".repeat(40)).chars().count() <= MAX_TITLE_CHARS);
        let dir = temp("names");
        let first = new_note_path(&dir, when(), Some("Standup"));
        assert_eq!(first, dir.join("2026-12-17 Standup.md"));
        std::fs::write(&first, "x").unwrap();
        assert_eq!(
            new_note_path(&dir, when(), Some("Standup")),
            dir.join("2026-12-17 Standup 2.md")
        );
        assert_eq!(
            new_note_path(&dir, when(), None),
            dir.join("2026-12-17 Meeting 09.58.md")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn notes_are_found_anywhere_in_the_vault_but_the_trash() {
        let vault = temp("vault");
        std::fs::create_dir_all(vault.join(".obsidian")).unwrap();
        let inbox = vault.join("Inbox/Notulist");
        std::fs::create_dir_all(&inbox).unwrap();
        std::fs::create_dir_all(vault.join("Meeting Notes")).unwrap();
        std::fs::create_dir_all(vault.join(".trash")).unwrap();
        assert_eq!(vault_root(&inbox), vault);

        let filed = vault.join("Meeting Notes/2026-12-17 Renamed.md");
        std::fs::write(&filed, "---\ntype: meeting\nnotulist: meeting_a\n---\nbody").unwrap();
        std::fs::write(vault.join(".trash/old.md"), "---\nnotulist: meeting_b\n---\n").unwrap();
        std::fs::write(vault.join("Other.md"), "No front matter, notulist: meeting_c").unwrap();

        let found = index(&vault);
        assert_eq!(found.len(), 1);
        assert_eq!(found["meeting_a"], filed);

        let trashed = trash(&vault, &filed).unwrap();
        assert_eq!(trashed, vault.join(".trash/2026-12-17 Renamed.md"));
        assert!(!filed.exists());
        std::fs::write(&filed, "again").unwrap();
        assert_eq!(
            trash(&vault, &filed).unwrap(),
            vault.join(".trash/2026-12-17 Renamed 2.md")
        );
        std::fs::remove_dir_all(vault).unwrap();
    }
}
