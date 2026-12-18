//! Corrections to a transcript: wrong words, fixed everywhere and remembered in the glossary for
//! future transcripts, and speaker names, which belong to one meeting.

use std::collections::BTreeMap;
use std::path::Path;

/// What diarization writes for words it could not give to one speaker.
pub const UNKNOWN_SPEAKER: &str = "UNKNOWN";
/// The glossary section that corrections made in the app go under.
const GLOSSARY_SECTION: &str = "# Corrections made in the Notulist app";

/// Speaker names for one meeting: diarization's label ("SPEAKER_00") to the name given to it.
pub type SpeakerNames = BTreeMap<String, String>;

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Whether `wrong` is matched as a whole word, as the Python glossary does: a single word of
/// letters and digits is; a phrase, or a term with punctuation, matches anywhere.
fn whole_word(wrong: &str) -> bool {
    !wrong.contains(' ') && wrong.chars().all(char::is_alphanumeric)
}

/// Byte offsets where `wrong` matches in `text`, with the glossary's rules (case-sensitive).
fn matches(text: &str, wrong: &str) -> Vec<usize> {
    if wrong.is_empty() {
        return Vec::new();
    }
    let word = whole_word(wrong);
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(i) = text[from..].find(wrong).map(|i| i + from) {
        let end = i + wrong.len();
        let bounded = !word
            || (!text[..i].chars().next_back().is_some_and(is_word_char)
                && !text[end..].chars().next().is_some_and(is_word_char));
        if bounded {
            found.push(i);
            from = end;
        } else {
            from = i + text[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    found
}

pub fn count(text: &str, wrong: &str) -> usize {
    matches(text, wrong).len()
}

/// Replaces every match of `wrong` with `right`; returns the new text and how many were replaced.
pub fn replace(text: &str, wrong: &str, right: &str) -> (String, usize) {
    let found = matches(text, wrong);
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for &i in &found {
        out.push_str(&text[last..i]);
        out.push_str(right);
        last = i + wrong.len();
    }
    out.push_str(&text[last..]);
    (out, found.len())
}

/// Replaces `from` with `to` wherever it stands as a whole word: a speaker's label or name in
/// running text, such as notes.
pub fn replace_name(text: &str, from: &str, to: &str) -> String {
    if from.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut at = 0;
    while let Some(i) = text[at..].find(from).map(|i| i + at) {
        let end = i + from.len();
        let bounded = !text[..i].chars().next_back().is_some_and(is_word_char)
            && !text[end..].chars().next().is_some_and(is_word_char);
        if bounded {
            out.push_str(&text[last..i]);
            out.push_str(to);
            last = end;
            at = end;
        } else {
            at = i + text[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    out.push_str(&text[last..]);
    out
}

/// Why a correction can't go in the glossary, if it can't: the file format has no escapes.
pub fn glossary_problem(wrong: &str, right: &str) -> Option<&'static str> {
    if [wrong, right].iter().any(|s| s.contains('#') || s.contains("->")) {
        Some("Words with # or -> can't be saved in the glossary.")
    } else if [wrong, right].iter().any(|s| s.contains('\n')) {
        Some("A correction must fit on one line.")
    } else {
        None
    }
}

/// Adds `wrong -> right` to the glossary so the transcriber applies it to future transcripts.
/// An existing correction of the same word is updated rather than added again.
pub fn remember(glossary: &Path, wrong: &str, right: &str) -> Result<(), String> {
    if let Some(problem) = glossary_problem(wrong, right) {
        return Err(problem.into());
    }
    let text = std::fs::read_to_string(glossary).unwrap_or_default();
    let entry = format!("{wrong} -> {right}");
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let existing = lines.iter().position(|line| {
        let content = line.split('#').next().unwrap_or("");
        content.split_once("->").is_some_and(|(w, _)| w.trim() == wrong)
    });
    match existing {
        Some(i) => lines[i] = entry,
        None => {
            if !lines.iter().any(|l| l.trim() == GLOSSARY_SECTION) {
                if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.push(GLOSSARY_SECTION.into());
            }
            lines.push(entry);
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    std::fs::write(glossary, out).map_err(|e| format!("Could not save the glossary ({}): {e}", glossary.display()))
}

// ---- Speakers -----------------------------------------------------------------------------

/// Whether `label` is a speaker label diarization wrote, such as "SPEAKER_00".
pub fn is_diarized_label(label: &str) -> bool {
    label
        .strip_prefix("SPEAKER_")
        .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
}

/// The speaker a transcript line starts with, if it starts with one: a diarization label,
/// UNKNOWN, or a name already given to a speaker.
pub fn speaker_of<'a>(line: &'a str, names: &SpeakerNames) -> Option<(&'a str, &'a str)> {
    let (who, said) = line.split_once(": ")?;
    let known = is_diarized_label(who) || who == UNKNOWN_SPEAKER || names.values().any(|n| n == who);
    known.then_some((who, said))
}

/// The speakers that can be named, in order of first appearance. UNKNOWN is left out: it stands
/// for words diarization could not attribute, so it is not one person.
pub fn speakers(text: &str, names: &SpeakerNames) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some((who, _)) = speaker_of(line, names)
            && who != UNKNOWN_SPEAKER
            && !found.iter().any(|f| f == who)
        {
            found.push(who.to_owned());
        }
    }
    found
}

/// Renames the speaker shown as `from` to `to` on every line it starts.
pub fn rename_speaker(text: &str, from: &str, to: &str) -> String {
    let (from, to) = (format!("{from}: "), format!("{to}: "));
    let mut out: String = text
        .lines()
        .map(|line| match line.strip_prefix(&from) {
            Some(rest) => format!("{to}{rest}"),
            None => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    if text.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// Records that the speaker shown as `from` is now called `to`, keyed by diarization's label so a
/// new transcript of the same meeting can be named again.
pub fn record_rename(names: &mut SpeakerNames, from: &str, to: &str) {
    let mut renamed = false;
    for name in names.values_mut().filter(|n| n.as_str() == from) {
        *name = to.to_owned();
        renamed = true;
    }
    if !renamed && is_diarized_label(from) {
        names.insert(from.to_owned(), to.to_owned());
    }
}

/// Gives a fresh transcript the names chosen for its speakers before.
pub fn apply_names(text: &str, names: &SpeakerNames) -> String {
    names
        .iter()
        .fold(text.to_owned(), |t, (label, name)| rename_speaker(&t, label, name))
}

pub fn load_names(path: &Path) -> SpeakerNames {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_names(path: &Path, names: &SpeakerNames) -> Result<(), String> {
    let json = serde_json::to_string_pretty(names).map_err(|e| e.to_string())?;
    std::fs::write(path, json + "\n").map_err(|e| format!("Could not save speaker names ({}): {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_replaced_as_whole_words() {
        assert_eq!(
            replace_name(
                "SPEAKER_01 said; (SPEAKER_01) SPEAKER_010 SPEAKER_01s",
                "SPEAKER_01",
                "Ann"
            ),
            "Ann said; (Ann) SPEAKER_010 SPEAKER_01s"
        );
        assert_eq!(
            replace_name("Marco and Marcos", "Marco", "Marco Plaisier"),
            "Marco Plaisier and Marcos"
        );
    }

    #[test]
    fn single_words_match_whole_words_only_and_case_sensitively() {
        let (out, n) = replace("pet PET petje, (pet). Pet", "pet", "KET");
        assert_eq!((out.as_str(), n), ("KET PET petje, (KET). Pet", 2));
    }

    #[test]
    fn phrases_and_punctuated_terms_match_anywhere() {
        assert_eq!(
            replace("de e-justice-portal", "e-justice", "e-Justice").0,
            "de e-Justice-portal"
        );
        assert_eq!(
            replace("Dias team en Diasteam", "Dias team", "DIAS-team").0,
            "DIAS-team en Diasteam"
        );
    }

    #[test]
    fn matching_handles_accents_and_overlaps() {
        assert_eq!(count("café cafés café", "café"), 2);
        // A single word matches only on its own; other terms match left to right, without overlap.
        assert_eq!(replace("aaa", "aa", "b").0, "aaa");
        assert_eq!(replace("a-a-a", "a-a", "b").0, "b-a");
        assert_eq!(count("anything", ""), 0);
    }

    #[test]
    fn glossary_gets_new_corrections_once_and_updates_old_ones() {
        let path = std::env::temp_dir().join(format!("notulist-glossary-{}.txt", std::process::id()));
        std::fs::write(&path, "# Glossary\nPET -> KET\n").unwrap();
        remember(&path, "Plezier", "Plaisier").unwrap();
        remember(&path, "Plezier", "Plaisier").unwrap();
        remember(&path, "PET", "KETEL").unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text,
            format!("# Glossary\nPET -> KETEL\n\n{GLOSSARY_SECTION}\nPlezier -> Plaisier\n")
        );
        assert!(remember(&path, "a#b", "c").is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn speakers_are_named_on_every_line_and_kept_by_label() {
        let text = "UNKNOWN: Hallo.\nSPEAKER_00: Goedemorgen.\nSPEAKER_01: Hoi.\nSPEAKER_00: Zullen we?\n";
        let mut names = SpeakerNames::new();
        assert_eq!(speakers(text, &names), ["SPEAKER_00", "SPEAKER_01"]);

        let text = rename_speaker(text, "SPEAKER_00", "Marco");
        record_rename(&mut names, "SPEAKER_00", "Marco");
        assert_eq!(
            text,
            "UNKNOWN: Hallo.\nMarco: Goedemorgen.\nSPEAKER_01: Hoi.\nMarco: Zullen we?\n"
        );
        assert_eq!(speakers(&text, &names), ["Marco", "SPEAKER_01"]);

        // Renaming a name again keeps the link to diarization's label.
        let text = rename_speaker(&text, "Marco", "Marco P.");
        record_rename(&mut names, "Marco", "Marco P.");
        assert_eq!(names.get("SPEAKER_00").map(String::as_str), Some("Marco P."));

        // A new transcript of the same meeting gets the names back.
        let fresh = "SPEAKER_00: Goedemorgen.\nSPEAKER_01: Hoi.";
        assert_eq!(apply_names(fresh, &names), "Marco P.: Goedemorgen.\nSPEAKER_01: Hoi.");
        assert!(text.contains("Marco P.: Zullen we?"));
    }

    #[test]
    fn only_line_starts_are_speakers() {
        let text = "SPEAKER_00: Zeg SPEAKER_00: nee.";
        assert_eq!(rename_speaker(text, "SPEAKER_00", "Ann"), "Ann: Zeg SPEAKER_00: nee.");
        assert!(speaker_of("Ratio: 3 to 1", &SpeakerNames::new()).is_none());
    }
}
