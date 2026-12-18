//! Notulist: records meetings, transcribes them with Cohere Transcribe (in the project's Python
//! environment) and summarises them with a local Qwen4. Nothing leaves this computer.
//!
//! `cargo run` opens the window. Debug builds also render headless, for example
//! `cargo run -- --snap target/record.png` or `cargo run -- --scene meeting --snap target/meeting.png`.

mod app;
mod corrections;
mod identify;
mod library;
mod notes;
mod summarize;
mod transcribe;
mod ui;

use std::path::PathBuf;

use rune::{AppSpec, Tx};

use crate::app::{Device, State};

/// The project folder holding `audio-files/`, `transcripts/` and `src/`:
/// `NOTULIST_HOME` when set, else the repository this app was built in.
fn project_root() -> PathBuf {
    std::env::var_os("NOTULIST_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."))
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."))
}

/// Loads `.env` (HF_AUTH_TOKEN, OLLAMA_HOST, NOTULIST_NOTES_DIR) without overriding variables already set.
fn load_dotenv(root: &std::path::Path) {
    let Ok(text) = std::fs::read_to_string(root.join(".env")) else {
        return;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            let (key, value) = (key.trim(), value.trim().trim_matches('"').trim_matches('\''));
            if !key.is_empty() && std::env::var_os(key).is_none() {
                // SAFETY: runs at start-up, before any other thread exists.
                unsafe { std::env::set_var(key, value) };
            }
        }
    }
}

fn scene_meeting(s: &mut State) {
    s.detach();
    let stem = s
        .meetings
        .iter()
        .find(|m| m.notes.is_some())
        .or(s.meetings.first())
        .map(|m| m.stem.clone());
    if let Some(stem) = stem {
        s.open(&stem);
    }
}

fn scene_transcript(s: &mut State) {
    scene_meeting(s);
    s.tab = app::Tab::Transcript;
}

/// A diarized transcript with a speaker being renamed and a correction typed in (nothing saved).
fn scene_corrections(s: &mut State) {
    s.detach();
    let stem = s
        .meetings
        .iter()
        .find(|m| {
            m.transcript && std::fs::read_to_string(s.paths.transcript(&m.stem)).is_ok_and(|t| t.contains("SPEAKER_0"))
        })
        .map(|m| m.stem.clone());
    if let Some(stem) = stem {
        s.open(&stem);
        s.tab = app::Tab::Transcript;
        if let Some(first) = corrections::speakers(s.transcript.as_deref().unwrap_or(""), &s.speaker_names).first() {
            s.start_rename(&first.clone());
            s.rename = rune::TextEdit::new("Marco");
        }
        s.fix_wrong = rune::TextEdit::new("Dias");
        s.fix_right = rune::TextEdit::new("DIAS");
    }
}

/// The "Who was speaking?" panel, with timings made up from the transcript so lines can be played.
fn scene_identify(s: &mut State) {
    scene_corrections(s);
    s.cancel_rename();
    s.fix_wrong = rune::TextEdit::new("");
    s.fix_right = rune::TextEdit::new("");
    s.tab = app::Tab::Notes;
    let transcript = s.transcript.clone().unwrap_or_default();
    let mut at = 0.0;
    s.segments = transcript
        .lines()
        .filter_map(|l| l.split_once(": "))
        .map(|(who, said)| {
            let start = at;
            at += said.len() as f64 / 15.0;
            identify::Segment {
                start,
                end: at,
                speaker: Some(who.to_owned()),
                text: said.to_owned(),
            }
        })
        .collect();
    s.known_names = ["Ann de Wit", "Marco", "Mariska Jansen"].map(String::from).into();
    if let Some(first) = s.unnamed_speakers().first() {
        s.identify_edits.insert(first.clone(), rune::TextEdit::new("Ma"));
    }
}

fn scene_delete(s: &mut State) {
    scene_meeting(s);
    s.confirm_delete = true;
}

fn scene_busy(s: &mut State) {
    scene_meeting(s);
    if let app::Page::Meeting(stem) = s.page.clone() {
        s.enqueue(&stem, app::Kind::Summarize);
    }
}

/// The id the window reports to the desktop (Wayland `app_id`, X11 `WM_CLASS`). GNOME matches it to
/// `notulist.desktop` for the menu entry's icon and dock grouping; `install.sh` installs that file.
const APP_ID: &str = "notulist";

fn main() {
    rune::set_app_id(APP_ID);
    let _ = rune_notify::register(&rune_notify::Identity::new(APP_ID, "Notulist").icon_name(APP_ID));
    let root = project_root();
    load_dotenv(&root);
    let paths = library::Paths::new(&root, library::notes_dir_from_env());

    let spec = AppSpec {
        scenes: &[
            ("meeting", scene_meeting),
            ("transcript", scene_transcript),
            ("busy", scene_busy),
            ("corrections", scene_corrections),
            ("identify", scene_identify),
            ("delete", scene_delete),
        ],
        ..AppSpec::new("Notulist", (1100.0, 760.0), || unreachable!(), ui::view)
    };
    let app = rune::App::new(spec);
    let handle = app.handle();
    let init_handle = handle.clone();
    app.init(move || State::new(paths.clone(), Some(init_handle.clone())))
        .on_ready(move |_| {
            // A click on "Notes ready" opens that meeting.
            let clicked = handle.clone();
            rune_notify::on_click(move |click| {
                let stem = click.get("stem").unwrap_or(&click.id).to_owned();
                clicked.update(move |s: &mut State, _: &mut Tx| s.open(&stem));
            });
            // Listing inputs can take a moment with PipeWire: do it off the UI thread.
            let handle = handle.clone();
            let _ = rune::task::spawn("list-microphones", move || {
                let devices = rune::media::list_audio_input_devices();
                let default = devices.iter().find(|d| d.is_default()).map(|d| d.id().to_owned());
                let devices: Vec<Device> = devices
                    .iter()
                    .map(|d| Device {
                        id: d.id().to_owned(),
                        name: d.name().to_owned(),
                    })
                    .collect();
                handle.update(move |s: &mut State, _: &mut Tx| s.set_devices(devices, default));
            });
        })
        .run();
}
