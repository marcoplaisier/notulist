//! Application state and everything that changes it: recording, the job queue, and the threads
//! that transcribe and summarise.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rune::{AppHandle, RecordFormat, Recorder, RecorderConfig, RecorderState, TextEdit};
use rune_kit::shell::PaneState;

use crate::corrections::{self, SpeakerNames};
use crate::identify;
use crate::library::{Meeting, Paths, parse_stem, stem_at};
use crate::notes;
use crate::summarize::{self, Chunk, Summarizer};
use crate::transcribe::{self, Stage};

/// The CLI's recording format: 48 kHz mono 16-bit WAV.
const SAMPLE_RATE: u32 = 48_000;
/// Seconds of digital silence before the recorder warns that the microphone hears nothing.
const SILENCE_WARNING_SECS: f64 = 3.0;
const TICK: Duration = Duration::from_millis(100);

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Page {
    Record,
    Meeting(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Notes,
    Transcript,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Transcribe,
    Summarize,
}

impl Kind {
    pub fn verb(self) -> &'static str {
        match self {
            Kind::Transcribe => "Transcribing",
            Kind::Summarize => "Summarising",
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Step {
    pub stem: String,
    pub kind: Kind,
}

/// The job that is running. Only one runs at a time: Cohere Transcribe and Qwen4 do not fit in
/// the GPU's memory together.
pub struct Job {
    pub step: Step,
    pub status: String,
    pub started: Instant,
    pub elapsed: f64,
    /// The summary so far, while summarising.
    pub live: String,
    streamed: Arc<Mutex<String>>,
    cancel: Arc<AtomicBool>,
    python: transcribe::Handle,
}

pub struct Rec {
    pub recorder: Recorder,
    pub stem: String,
    pub level: f32,
    pub elapsed: f64,
    pub paused: bool,
    /// Seconds in a row in which the microphone delivered nothing at all.
    pub silent_for: f64,
}

/// A line of the recording being played.
pub struct Playing {
    /// Which line: meeting stem, speaker and start time.
    pub key: String,
    player: rune::AudioClipPlayer,
    started: Instant,
    seconds: f64,
}

pub struct Device {
    pub id: String,
    pub name: String,
}

pub struct State {
    pub paths: Paths,
    pub meetings: Vec<Meeting>,
    pub page: Page,
    pub tab: Tab,
    pub sidebar: PaneState,
    /// The open meeting's notes and transcript, as on disk.
    pub notes: Option<String>,
    pub transcript: Option<String>,
    /// The open meeting's speaker names, by diarization label.
    pub speaker_names: SpeakerNames,

    /// The correction being typed under the transcript.
    pub fix_wrong: TextEdit,
    pub fix_right: TextEdit,
    /// Save corrections in the glossary, so future transcripts get them too.
    pub fix_remember: bool,
    /// What the last correction did, and whether it went wrong.
    pub fix_note: Option<(String, bool)>,
    /// The speaker being renamed, as shown, and the new name being typed.
    pub renaming: Option<String>,
    pub rename: TextEdit,
    /// Extra instructions for the open meeting's summary, and for the meeting being recorded.
    pub instructions: TextEdit,
    pub rec_instructions: TextEdit,
    /// Identifying speakers: a name field per unnamed speaker of the open meeting, its segment
    /// timings, names used in any meeting, and meetings where identifying was skipped.
    pub identify_edits: BTreeMap<String, TextEdit>,
    pub segments: Vec<identify::Segment>,
    pub known_names: Vec<String>,
    pub identify_skipped: BTreeSet<String>,
    pub playing: Option<Playing>,
    /// Whether the open meeting's delete confirmation is showing.
    pub confirm_delete: bool,

    pub devices: Vec<Device>,
    pub device: Option<String>,
    pub device_open: bool,
    pub rec: Option<Rec>,
    pub rec_error: Option<String>,

    /// Transcribe and summarise a recording as soon as it stops.
    pub auto_process: bool,
    pub diarize: bool,
    pub queue: VecDeque<Step>,
    pub job: Option<Job>,
    pub errors: HashMap<String, String>,
    /// What the last summary of a meeting did with its note, by stem.
    pub notices: HashMap<String, String>,

    handle: Option<AppHandle<State>>,
    ticking: Arc<AtomicBool>,
}

impl State {
    pub fn new(paths: Paths, handle: Option<AppHandle<State>>) -> Self {
        let known_names = identify::known_names(&paths.transcript_dir());
        let identify_skipped = identify::skipped(&paths.identify_skipped());
        let meetings = paths.scan();
        Self {
            paths,
            meetings,
            page: Page::Record,
            tab: Tab::Notes,
            sidebar: PaneState::new(260.0).range(200.0, 420.0),
            notes: None,
            transcript: None,
            speaker_names: SpeakerNames::new(),
            fix_wrong: TextEdit::new(""),
            fix_right: TextEdit::new(""),
            fix_remember: true,
            fix_note: None,
            renaming: None,
            rename: TextEdit::new(""),
            instructions: TextEdit::new(""),
            rec_instructions: TextEdit::new(""),
            identify_edits: BTreeMap::new(),
            segments: Vec::new(),
            known_names,
            identify_skipped,
            playing: None,
            confirm_delete: false,
            devices: Vec::new(),
            device: None,
            device_open: false,
            rec: None,
            rec_error: None,
            auto_process: true,
            diarize: true,
            queue: VecDeque::new(),
            job: None,
            errors: HashMap::new(),
            notices: HashMap::new(),
            handle,
            ticking: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Stops this state from starting threads: for headless snapshot scenes, which show a job
    /// without running it.
    pub fn detach(&mut self) {
        self.handle = None;
    }

    pub fn has_diarization_token(&self) -> bool {
        std::env::var("HF_AUTH_TOKEN").is_ok_and(|t| !t.trim().is_empty() && t != "your-hf-token-here")
    }

    // ---- Library -------------------------------------------------------------------------

    pub fn rescan(&mut self) {
        self.meetings = self.paths.scan();
        self.load_open_meeting();
    }

    pub fn open(&mut self, stem: &str) {
        if self.page != Page::Meeting(stem.to_owned()) {
            self.save_instructions();
            self.page = Page::Meeting(stem.to_owned());
            self.instructions = TextEdit::new(
                std::fs::read_to_string(self.paths.instructions(stem))
                    .unwrap_or_default()
                    .trim_end(),
            );
            self.fix_note = None;
            self.renaming = None;
            self.identify_edits.clear();
            self.stop_playing();
            self.confirm_delete = false;
            self.load_open_meeting();
            self.tab = if self.notes.is_none() && self.transcript.is_some() {
                Tab::Transcript
            } else {
                Tab::Notes
            };
        }
    }

    pub fn open_meeting(&self) -> Option<&Meeting> {
        match &self.page {
            Page::Meeting(stem) => self.meetings.iter().find(|m| &m.stem == stem),
            Page::Record => None,
        }
    }

    fn load_open_meeting(&mut self) {
        let Page::Meeting(stem) = &self.page else {
            self.notes = None;
            self.transcript = None;
            self.speaker_names.clear();
            self.segments.clear();
            return;
        };
        self.speaker_names = corrections::load_names(&self.paths.speaker_names(stem));
        self.segments = identify::load_segments(&self.paths.segments(stem));
        let path = match self.meetings.iter().find(|m| &m.stem == stem) {
            // Filed or renamed since the last scan: look again.
            Some(m) if m.notes.as_ref().is_some_and(|p| !p.is_file()) => self.paths.find_notes(stem),
            Some(m) => m.notes.clone(),
            None => None,
        };
        self.notes = path.and_then(|p| std::fs::read_to_string(p).ok());
        self.transcript = std::fs::read_to_string(self.paths.transcript(stem)).ok();
    }

    // ---- Instructions --------------------------------------------------------------------

    /// Saves the open meeting's instructions once the edit being typed has landed: text fields
    /// report keys before they change the text.
    pub fn save_instructions_soon(&self) {
        if let Some(h) = &self.handle {
            h.update(|s, _| {
                s.save_instructions();
                s.save_rec_instructions();
            });
        }
    }

    /// Writes the open meeting's instructions, or removes the file when there are none.
    pub fn save_instructions(&self) {
        if let Page::Meeting(stem) = &self.page {
            write_instructions(&self.paths.instructions(stem), &self.instructions.text);
        }
    }

    fn save_rec_instructions(&self) {
        if let Some(rec) = &self.rec {
            write_instructions(&self.paths.instructions(&rec.stem), &self.rec_instructions.text);
        }
    }

    // ---- Recording -----------------------------------------------------------------------

    pub fn set_devices(&mut self, devices: Vec<Device>, default: Option<String>) {
        self.devices = devices;
        if self.device.is_none() {
            self.device = default;
        }
    }

    pub fn start_recording(&mut self) {
        if self.rec.is_some() {
            return;
        }
        let stem = stem_at(chrono::Local::now().naive_local());
        let path = self.paths.audio(&stem);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut config = RecorderConfig::new(RecordFormat::Wav)
            .sample_rate(SAMPLE_RATE)
            .channels(1);
        if let Some(id) = &self.device {
            config = config.device_id(id.clone());
        }
        match Recorder::with_config(&path, config) {
            Ok(recorder) => {
                recorder.start();
                self.rec_error = None;
                self.rec = Some(Rec {
                    recorder,
                    stem,
                    level: 0.0,
                    elapsed: 0.0,
                    paused: false,
                    silent_for: 0.0,
                });
                self.ensure_ticker();
            }
            Err(e) => self.rec_error = Some(format!("Could not start recording: {e}")),
        }
    }

    pub fn toggle_pause(&mut self) {
        if let Some(rec) = &mut self.rec {
            if rec.paused {
                rec.recorder.resume();
            } else {
                rec.recorder.pause();
            }
            rec.paused = !rec.paused;
        }
    }

    pub fn stop_recording(&mut self) {
        self.save_rec_instructions();
        self.rec_instructions = TextEdit::new("");
        let Some(rec) = self.rec.take() else { return };
        match rec.recorder.stop() {
            Ok(recording) => self.recorded(&rec.stem, &recording.path),
            Err(e) => self.rec_error = Some(format!("Could not save the recording: {e}")),
        }
    }

    fn recorded(&mut self, stem: &str, path: &std::path::Path) {
        self.rescan();
        if transcribe::wav_is_silent(path) {
            self.errors.insert(
                stem.to_owned(),
                "This recording contains no sound: every sample is zero. The microphone was not delivering audio; check the input device and try again.".into(),
            );
        } else if self.auto_process {
            self.enqueue(stem, Kind::Transcribe);
            self.enqueue(stem, Kind::Summarize);
        }
        self.open(stem);
    }

    /// Refreshes level, time and state from the recorder; true if anything shown changed.
    fn tick_recording(&mut self) -> bool {
        let Some(rec) = &mut self.rec else { return false };
        let level = rec.recorder.level();
        rec.level = level.meter();
        let elapsed = rec.recorder.elapsed();
        let dt = (elapsed - rec.elapsed).max(0.0);
        rec.elapsed = elapsed;
        // Digital silence reads as the meter's floor; a real room never gets there.
        if level.peak_db() <= -150.0 && !rec.paused {
            rec.silent_for += dt;
        } else {
            rec.silent_for = 0.0;
        }
        match rec.recorder.state() {
            RecorderState::Failed(msg) => {
                self.rec_error = Some(capitalize(&format!("couldn't record: {msg}")));
                self.rec = None;
            }
            RecorderState::Interrupted(msg) => {
                self.rec_error = Some(capitalize(&format!(
                    "recording stopped: {msg}. What was captured is saved."
                )));
                self.stop_recording();
            }
            _ => {}
        }
        true
    }

    pub fn microphone_silent(&self) -> bool {
        self.rec.as_ref().is_some_and(|r| r.silent_for >= SILENCE_WARNING_SECS)
    }

    // ---- Corrections ---------------------------------------------------------------------

    /// Whether the open transcript may be changed: not while it is being transcribed again.
    pub fn transcript_editable(&self) -> bool {
        match &self.page {
            Page::Meeting(stem) => self.transcript.is_some() && self.pending(stem) != Some((Kind::Transcribe, true)),
            Page::Record => false,
        }
    }

    /// How often the word being corrected appears in the open transcript.
    pub fn fix_matches(&self) -> usize {
        self.transcript
            .as_deref()
            .map_or(0, |t| corrections::count(t, self.fix_wrong.text.trim()))
    }

    /// Replaces the wrong word everywhere in the transcript, and saves the correction in the
    /// glossary when asked.
    pub fn correct(&mut self) {
        let (wrong, right) = (
            self.fix_wrong.text.trim().to_owned(),
            self.fix_right.text.trim().to_owned(),
        );
        if wrong.is_empty() || right.is_empty() || wrong == right || !self.transcript_editable() {
            return;
        }
        if self.fix_remember
            && let Some(problem) = corrections::glossary_problem(&wrong, &right)
        {
            self.fix_note = Some((problem.into(), true));
            return;
        }
        let Page::Meeting(stem) = self.page.clone() else { return };
        let (text, n) = corrections::replace(self.transcript.as_deref().unwrap_or(""), &wrong, &right);
        if n > 0
            && let Err(e) = self.write_transcript(&stem, text)
        {
            self.fix_note = Some((e, true));
            return;
        }
        let found = match n {
            0 => "Not in this transcript.".to_owned(),
            1 => "Replaced once.".to_owned(),
            n => format!("Replaced {n} times."),
        };
        self.fix_note = Some(if self.fix_remember {
            match corrections::remember(&self.paths.glossary(), &wrong, &right) {
                Ok(()) => (format!("{found} Future transcripts will say \"{right}\" too."), false),
                Err(e) => (format!("{found} {e}"), true),
            }
        } else {
            (found, false)
        });
        self.fix_wrong = TextEdit::new("");
        self.fix_right = TextEdit::new("");
    }

    pub fn start_rename(&mut self, speaker: &str) {
        if !self.transcript_editable() || speaker == corrections::UNKNOWN_SPEAKER {
            return;
        }
        let mut edit = TextEdit::new(if corrections::is_diarized_label(speaker) {
            ""
        } else {
            speaker
        });
        edit.focused = true;
        self.rename = edit;
        self.renaming = Some(speaker.to_owned());
    }

    /// Gives the speaker being renamed its new name on every line, and remembers it for this
    /// meeting.
    pub fn finish_rename(&mut self) {
        let Some(from) = self.renaming.take() else { return };
        let to = self.rename.text.trim().to_owned();
        if to.is_empty() || to == from || !self.transcript_editable() {
            return;
        }
        if let Some(problem) = Self::name_problem(&to) {
            self.fix_note = Some((problem.into(), true));
            return;
        }
        self.fix_note = Some(match self.rename_everywhere(&from, &to) {
            Ok(message) => (message, false),
            Err(e) => (e, true),
        });
    }

    /// Why `name` can't be a speaker's name, if it can't.
    fn name_problem(name: &str) -> Option<&'static str> {
        (name.contains(':')
            || name.contains('\n')
            || name == corrections::UNKNOWN_SPEAKER
            || corrections::is_diarized_label(name))
        .then_some("A speaker's name can't contain a colon or look like a speaker label.")
    }

    /// Renames the speaker shown as `from` to `to` in the open meeting: on every transcript line,
    /// in the names kept for the meeting, and in its notes (with `attendees` updated), without
    /// summarising again.
    fn rename_everywhere(&mut self, from: &str, to: &str) -> Result<String, String> {
        let Page::Meeting(stem) = self.page.clone() else {
            return Err("No meeting is open".into());
        };
        let text = corrections::rename_speaker(self.transcript.as_deref().unwrap_or(""), from, to);
        let mut names = self.speaker_names.clone();
        corrections::record_rename(&mut names, from, to);
        corrections::save_names(&self.paths.speaker_names(&stem), &names)?;
        self.write_transcript(&stem, text)?;
        self.speaker_names = names;
        if !self.known_names.iter().any(|n| n == to) {
            self.known_names.push(to.to_owned());
            self.known_names.sort();
        }
        let note = self
            .open_meeting()
            .and_then(|m| m.notes.clone())
            .filter(|p| p.is_file());
        let mut message = format!("{from} is now {to}, throughout this transcript");
        if let Some(path) = note {
            let updated = std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .map(|old| rename_in_note(&old, &stem, from, to, &self.speaker_names))
                .and_then(|new| std::fs::write(&path, &new).map_err(|e| e.to_string()).map(|()| new));
            match updated {
                Ok(new) => {
                    self.notes = Some(new);
                    message.push_str(" and the notes");
                }
                Err(e) => return Err(format!("{message}, but the notes could not be updated: {e}")),
            }
        }
        message.push('.');
        Ok(message)
    }

    // ---- Deleting ------------------------------------------------------------------------

    /// Deletes the open meeting: its recording, transcript and the files that go with them for
    /// good, its notes to the vault's trash. Not while it is recording or being processed.
    pub fn delete_meeting(&mut self) {
        self.confirm_delete = false;
        let Page::Meeting(stem) = self.page.clone() else { return };
        if self.pending(&stem).is_some() || self.rec.as_ref().is_some_and(|r| r.stem == stem) {
            return;
        }
        self.stop_playing();
        let result = self.delete_files(&stem);
        match result {
            Ok(()) => {
                self.errors.remove(&stem);
                self.notices.remove(&stem);
                self.identify_skipped.remove(&stem);
                let _ = identify::set_skipped(&self.paths.identify_skipped(), &stem, false);
                self.page = Page::Record;
                self.rescan();
                if let Some(next) = self.meetings.first().map(|m| m.stem.clone()) {
                    self.open(&next);
                }
            }
            Err(e) => {
                self.rescan();
                self.errors.insert(stem, e);
            }
        }
    }

    fn delete_files(&self, stem: &str) -> Result<(), String> {
        let note = self.paths.find_notes(stem);
        if let Some(note) = note {
            notes::trash(&self.paths.vault(), &note)
                .map_err(|e| format!("Could not move the notes to the trash: {e}"))?;
        }
        for path in self.paths.meeting_files(stem) {
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("Could not delete {}: {e}", path.display())),
            }
        }
        Ok(())
    }

    // ---- Identifying speakers ------------------------------------------------------------

    /// The open meeting's speakers that still carry diarization's label.
    pub fn unnamed_speakers(&self) -> Vec<String> {
        identify::unnamed(self.transcript.as_deref().unwrap_or(""), &self.speaker_names)
    }

    /// Whether to ask who was speaking in the open meeting.
    pub fn identify_wanted(&self) -> bool {
        let Page::Meeting(stem) = &self.page else { return false };
        self.transcript_editable() && !self.identify_skipped.contains(stem) && !self.unnamed_speakers().is_empty()
    }

    pub fn set_identify_skipped(&mut self, skip: bool) {
        let Page::Meeting(stem) = self.page.clone() else { return };
        if skip {
            self.identify_skipped.insert(stem.clone());
            self.stop_playing();
        } else {
            self.identify_skipped.remove(&stem);
        }
        if let Err(e) = identify::set_skipped(&self.paths.identify_skipped(), &stem, skip) {
            self.fix_note = Some((e, true));
        }
    }

    /// Gives the speaker labelled `label` the name typed for it, or `name` when given.
    pub fn name_speaker(&mut self, label: &str, name: Option<&str>) {
        let typed = self
            .identify_edits
            .get(label)
            .map(|e| e.text.trim().to_owned())
            .unwrap_or_default();
        let name = name.map_or(typed, |n| n.trim().to_owned());
        if name.is_empty() || !self.transcript_editable() {
            return;
        }
        if let Some(problem) = Self::name_problem(&name) {
            self.fix_note = Some((problem.into(), true));
            return;
        }
        self.fix_note = Some(match self.rename_everywhere(label, &name) {
            Ok(message) => {
                self.identify_edits.remove(label);
                (message, false)
            }
            Err(e) => (e, true),
        });
    }

    /// Plays `start..end` seconds of the open meeting's recording, or stops it when that line
    /// is already playing.
    pub fn toggle_play(&mut self, key: &str, start: f64, end: f64) {
        let again = self.playing.as_ref().is_some_and(|p| p.key == key);
        self.stop_playing();
        if again {
            return;
        }
        let Page::Meeting(stem) = &self.page else { return };
        let played = identify::read_clip(&self.paths.audio(stem), start, end).and_then(|(samples, rate, channels)| {
            let frames = samples.len() / usize::from(channels.max(1));
            let clip = rune::AudioClip::from_pcm_f32(rate, channels, samples).map_err(|e| e.to_string())?;
            let player = rune::AudioClipPlayer::open(clip).map_err(|e| format!("Could not play audio: {e}"))?;
            player.play();
            Ok(Playing {
                key: key.to_owned(),
                player,
                started: Instant::now(),
                seconds: frames as f64 / f64::from(rate),
            })
        });
        match played {
            Ok(playing) => {
                self.playing = Some(playing);
                self.ensure_ticker();
            }
            Err(e) => self.fix_note = Some((e, true)),
        }
    }

    pub fn stop_playing(&mut self) {
        if let Some(p) = self.playing.take() {
            p.player.stop();
        }
    }

    /// Clears a line that finished playing; true while one plays.
    fn tick_playing(&mut self) -> bool {
        let Some(p) = &self.playing else { return false };
        if p.started.elapsed().as_secs_f64() > p.seconds + 0.2 {
            self.stop_playing();
        }
        true
    }

    pub fn cancel_rename(&mut self) {
        self.renaming = None;
    }

    fn write_transcript(&mut self, stem: &str, text: String) -> Result<(), String> {
        let path = self.paths.transcript(stem);
        std::fs::write(&path, &text).map_err(|e| format!("Could not save the transcript ({}): {e}", path.display()))?;
        self.transcript = Some(text);
        Ok(())
    }

    // ---- Jobs ----------------------------------------------------------------------------

    pub fn enqueue(&mut self, stem: &str, kind: Kind) {
        if kind == Kind::Summarize {
            self.save_instructions();
        }
        let step = Step {
            stem: stem.to_owned(),
            kind,
        };
        let running = self.job.as_ref().is_some_and(|j| j.step == step);
        if !running && !self.queue.contains(&step) {
            self.errors.remove(stem);
            self.queue.push_back(step);
        }
        self.pump();
    }

    /// The step running or waiting for `stem`, if any.
    pub fn pending(&self, stem: &str) -> Option<(Kind, bool)> {
        if let Some(j) = self.job.as_ref().filter(|j| j.step.stem == stem) {
            return Some((j.step.kind, true));
        }
        self.queue.iter().find(|s| s.stem == stem).map(|s| (s.kind, false))
    }

    pub fn cancel(&mut self, stem: &str) {
        self.queue.retain(|s| s.stem != stem);
        if let Some(job) = self.job.as_mut().filter(|j| j.step.stem == stem) {
            job.cancel.store(true, Ordering::Relaxed);
            job.python.cancel();
            job.status = "Cancelling".into();
        }
    }

    fn pump(&mut self) {
        if self.job.is_some() {
            return;
        }
        let Some(step) = self.queue.pop_front() else { return };
        let job = Job {
            step: step.clone(),
            status: "Starting".into(),
            started: Instant::now(),
            elapsed: 0.0,
            live: String::new(),
            streamed: Arc::new(Mutex::new(String::new())),
            cancel: Arc::new(AtomicBool::new(false)),
            python: transcribe::Handle::default(),
        };
        let Some(handle) = self.handle.clone() else {
            // Headless snapshots have no handle: show the job without running it.
            self.job = Some(job);
            return;
        };
        let stem = step.stem.clone();
        let paths = self.paths.clone();
        let spawned = match step.kind {
            Kind::Transcribe => {
                let opts = transcribe::Options {
                    diarize: self.diarize && self.has_diarization_token(),
                    glossary: Some(paths.glossary()).filter(|g| g.is_file()),
                };
                let python = job.python.clone();
                std::thread::Builder::new().name("transcribe".into()).spawn(move || {
                    let h = handle.clone();
                    let result = transcribe::run(&paths.root, &paths.audio(&stem), &opts, &python, |line| {
                        if let Some(stage) = Stage::from_line(line) {
                            h.update(move |s, _| s.set_status(stage.label()));
                        }
                    })
                    .and_then(|()| restore_speaker_names(&paths, &stem));
                    handle.update(move |s, _| s.finished(result));
                })
            }
            Kind::Summarize => {
                let streamed = job.streamed.clone();
                let cancel = job.cancel.clone();
                std::thread::Builder::new().name("summarize".into()).spawn(move || {
                    let h = handle.clone();
                    let result = summarize(&paths, &stem, &cancel, &streamed, move |status| {
                        h.update(move |s, _| s.set_status(status));
                    });
                    handle.update(move |s, _| {
                        if let Ok(notice) = &result {
                            s.notices.insert(stem.clone(), notice.clone());
                            s.notify_notes_ready(&stem);
                        }
                        s.finished(result.map(drop));
                    });
                })
            }
        };
        self.job = Some(job);
        match spawned {
            Ok(_) => self.ensure_ticker(),
            Err(e) => self.finished(Err(format!("Could not start a worker thread: {e}"))),
        }
    }

    /// Tells the desktop a meeting's notes are ready, and how many speakers are left to identify.
    fn notify_notes_ready(&self, stem: &str) {
        let transcript = std::fs::read_to_string(self.paths.transcript(stem)).unwrap_or_default();
        let names = corrections::load_names(&self.paths.speaker_names(stem));
        let unnamed = identify::unnamed(&transcript, &names).len();
        let when = parse_stem(stem).map_or_else(|| stem.to_owned(), |t| t.format("%-d %b, %H:%M").to_string());
        let body = match unnamed {
            0 => format!("The meeting of {when} is summarised."),
            n if self.identify_skipped.contains(stem) => {
                format!("The meeting of {when} is summarised ({n} speakers unnamed).")
            }
            1 => format!("1 speaker to identify in the meeting of {when}."),
            n => format!("{n} speakers to identify in the meeting of {when}."),
        };
        rune_notify::post(
            &rune_notify::Notification::new(stem, "Notes ready")
                .body(body)
                .info("stem", stem),
        );
    }

    fn set_status(&mut self, status: &str) {
        if let Some(job) = self.job.as_mut().filter(|j| j.status != "Cancelling") {
            job.status = status.to_owned();
        }
    }

    fn finished(&mut self, result: Result<(), String>) {
        let Some(job) = self.job.take() else { return };
        if let Err(e) = result {
            // A failed step makes the rest of that meeting's queue pointless.
            self.queue.retain(|s| s.stem != job.step.stem);
            if e != "Cancelled" {
                self.errors.insert(job.step.stem.clone(), e);
            }
        } else if job.step.kind == Kind::Summarize {
            self.tab = Tab::Notes;
        }
        self.rescan();
        self.pump();
    }

    fn tick_job(&mut self) -> bool {
        let Some(job) = &mut self.job else { return false };
        job.elapsed = job.started.elapsed().as_secs_f64();
        let streamed = job.streamed.lock().unwrap();
        if streamed.len() != job.live.len() {
            job.live.clone_from(&streamed);
        }
        true
    }

    // ---- Ticker --------------------------------------------------------------------------

    /// Re-renders ten times a second while something is recording or running, then stops.
    fn ensure_ticker(&mut self) {
        let Some(handle) = self.handle.clone() else { return };
        if self.ticking.swap(true, Ordering::Relaxed) {
            return;
        }
        let ticking = self.ticking.clone();
        let spawned = std::thread::Builder::new().name("ticker".into()).spawn(move || {
            while ticking.load(Ordering::Relaxed) {
                std::thread::sleep(TICK);
                handle.update_if(|s, _| s.tick());
            }
        });
        if spawned.is_err() {
            self.ticking.store(false, Ordering::Relaxed);
        }
    }

    fn tick(&mut self) -> bool {
        let rec = self.tick_recording();
        let job = self.tick_job();
        let playing = self.tick_playing();
        if !rec && !job && !playing {
            self.ticking.store(false, Ordering::Relaxed);
        }
        rec || job || playing
    }
}

/// A note with the speaker shown as `from` renamed to `to` throughout, and `attendees` set from
/// the meeting's speaker names when the note has front matter.
fn rename_in_note(note: &str, stem: &str, from: &str, to: &str, names: &SpeakerNames) -> String {
    let Some((front, body)) = notes::split_front_matter(note) else {
        return corrections::replace_name(note, from, to);
    };
    let attendees = attendees(names);
    let fields = notes::Fields {
        stem,
        date: parse_stem(stem),
        attendees: &attendees,
    };
    let front = notes::merge_front_matter(front, &fields);
    format!("---\n{front}---\n{}", corrections::replace_name(body, from, to))
}

/// The people at a meeting: the names given to its speakers, each once.
fn attendees(names: &SpeakerNames) -> Vec<String> {
    let mut list: Vec<String> = Vec::new();
    for name in names.values() {
        if !list.contains(name) {
            list.push(name.clone());
        }
    }
    list
}

fn write_instructions(path: &Path, text: &str) {
    let text = text.trim();
    if text.is_empty() {
        let _ = std::fs::remove_file(path);
    } else {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(path, format!("{text}\n"));
    }
}

/// Gives a new transcript the speaker names chosen for this meeting before. Runs off the UI thread.
fn restore_speaker_names(paths: &Paths, stem: &str) -> Result<(), String> {
    let names = corrections::load_names(&paths.speaker_names(stem));
    if names.is_empty() {
        return Ok(());
    }
    let path = paths.transcript(stem);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("Could not read the new transcript: {e}"))?;
    std::fs::write(&path, corrections::apply_names(&text, &names))
        .map_err(|e| format!("Could not name the speakers in the new transcript: {e}"))
}

/// Summarises one meeting's transcript into its notes file. Runs off the UI thread.
fn summarize(
    paths: &Paths,
    stem: &str,
    cancel: &Arc<AtomicBool>,
    streamed: &Arc<Mutex<String>>,
    status: impl Fn(&'static str),
) -> Result<String, String> {
    let transcript =
        std::fs::read_to_string(paths.transcript(stem)).map_err(|e| format!("No transcript to summarise: {e}"))?;
    let prompt = std::fs::read_to_string(paths.prompt())
        .map_err(|e| format!("Prompt file missing ({}): {e}", paths.prompt().display()))?;
    let instructions = std::fs::read_to_string(paths.instructions(stem)).unwrap_or_default();
    let prompt = summarize::with_instructions(&prompt, &instructions);
    let summarizer = Summarizer::from_env()?;
    status("Loading Qwen4");
    let mut phase = "";
    let summary = summarizer.summarize(prompt.trim(), &transcript, cancel, |chunk| {
        let next = match chunk {
            Chunk::Thinking => "Reading the transcript",
            Chunk::Text(text) => {
                streamed.lock().unwrap().push_str(text);
                "Writing notes"
            }
        };
        if next != phase {
            phase = next;
            status(next);
        }
    })?;
    save_notes(paths, stem, &summary)
}

/// Writes the model's answer as this meeting's note, and says what happened to an earlier
/// version. A note already in the vault keeps its place, file name and the front matter the user
/// filled in; its previous version goes to the vault's trash, as does a note in the old format.
fn save_notes(paths: &Paths, stem: &str, answer: &str) -> Result<String, String> {
    let (title, body) = notes::split_title(answer);
    let attendees = attendees(&corrections::load_names(&paths.speaker_names(stem)));
    let fields = notes::Fields {
        stem,
        date: parse_stem(stem),
        attendees: &attendees,
    };
    let vault = paths.vault();
    let existing = notes::index(&vault).remove(stem);
    let (path, front, previous) = match existing {
        Some(path) => {
            let old = std::fs::read_to_string(&path).map_err(|e| format!("Could not read {}: {e}", path.display()))?;
            let front = notes::split_front_matter(&old).map_or_else(
                || notes::new_front_matter(&fields),
                |(front, _)| notes::merge_front_matter(front, &fields),
            );
            (path.clone(), front, Some(path))
        }
        None => {
            let path = notes::new_note_path(&paths.notes_dir, parse_stem(stem), title.as_deref());
            // An old-format note in the notes folder is replaced; the project's archive is not.
            let old = Some(paths.notes_dir.join(format!("{stem}.md"))).filter(|p| p.is_file());
            (path, notes::new_front_matter(&fields), old)
        }
    };
    let dir = path.parent().unwrap_or(&paths.notes_dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    // Write next to the note first, so a failure never leaves the meeting without one.
    let draft = dir.join(format!(".{stem}.notulist-draft"));
    std::fs::write(&draft, notes::compose(&front, body)).map_err(|e| format!("Could not save the notes: {e}"))?;
    let mut notice = format!("Saved as {}", relative(&path, &vault));
    if let Some(old) = previous {
        notes::trash(&vault, &old).map_err(|e| {
            let _ = std::fs::remove_file(&draft);
            format!("Could not move the previous notes to the trash: {e}")
        })?;
        notice.push_str(". The previous version is in the Obsidian trash.");
    }
    std::fs::rename(&draft, &path).map_err(|e| format!("Could not save {}: {e}", path.display()))?;
    Ok(notice)
}

/// `path` as shown to the user: relative to the vault when inside it.
pub fn relative(path: &Path, vault: &Path) -> String {
    path.strip_prefix(vault).unwrap_or(path).display().to_string()
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

/// "4:05" or "1:02:03".
pub fn clock(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn clock_reads_like_a_timer() {
        assert_eq!(clock(5.4), "0:05");
        assert_eq!(clock(245.0), "4:05");
        assert_eq!(clock(3723.0), "1:02:03");
    }

    #[test]
    fn queueing_is_idempotent_and_cancel_clears_a_meeting() {
        let mut s = State::new(
            Paths::new(
                std::env::temp_dir().join("notulist-empty"),
                std::env::temp_dir().join("notulist-empty-notes"),
            ),
            None,
        );
        s.enqueue("a", Kind::Transcribe);
        s.enqueue("a", Kind::Transcribe);
        s.enqueue("a", Kind::Summarize);
        s.enqueue("b", Kind::Transcribe);
        // Without a handle the first step shows as running without a thread.
        assert_eq!(s.pending("a"), Some((Kind::Transcribe, true)));
        assert_eq!(s.queue.len(), 2);
        s.cancel("a");
        assert_eq!(s.queue.iter().map(|q| q.stem.as_str()).collect::<Vec<_>>(), ["b"]);
    }

    /// The real pipeline on a real recording: Python transcribes, Qwen4 summarises. Needs the
    /// project's Python environment, a GPU and Ollama, so it runs only on request:
    /// `NOTULIST_E2E_ROOT=<copy of the project> NOTULIST_E2E_STEM=<stem> cargo test -- --ignored`
    #[test]
    #[ignore]
    fn end_to_end_on_a_real_recording() {
        let root = PathBuf::from(std::env::var("NOTULIST_E2E_ROOT").expect("NOTULIST_E2E_ROOT"));
        let stem = std::env::var("NOTULIST_E2E_STEM").expect("NOTULIST_E2E_STEM");
        let paths = Paths::new(&root, root.join("notes"));
        let opts = transcribe::Options {
            diarize: false,
            glossary: Some(paths.glossary()).filter(|g| g.is_file()),
        };
        let mut stages = Vec::new();
        transcribe::run(
            &root,
            &paths.audio(&stem),
            &opts,
            &transcribe::Handle::default(),
            |line| {
                stages.extend(Stage::from_line(line));
            },
        )
        .unwrap();
        assert!(
            stages.contains(&Stage::Transcribing) && stages.contains(&Stage::Saved),
            "{stages:?}"
        );
        assert!(
            !std::fs::read_to_string(paths.transcript(&stem))
                .unwrap()
                .trim()
                .is_empty()
        );

        let streamed = Arc::new(Mutex::new(String::new()));
        let statuses = Mutex::new(Vec::new());
        summarize(&paths, &stem, &Arc::new(AtomicBool::new(false)), &streamed, |s| {
            statuses.lock().unwrap().push(s)
        })
        .unwrap();
        let notes = std::fs::read_to_string(paths.find_notes(&stem).unwrap()).unwrap();
        assert_eq!(
            notes::body(&notes).trim(),
            notes::split_title(&streamed.lock().unwrap()).1.trim(),
            "the notes on disk are what streamed in"
        );
        assert!(statuses.lock().unwrap().contains(&"Writing notes"));
    }

    #[test]
    fn notes_are_written_to_the_vault_and_replaced_safely() {
        let vault = std::env::temp_dir().join(format!("notulist-vault-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&vault);
        std::fs::create_dir_all(vault.join(".obsidian")).unwrap();
        let paths = Paths::new(vault.join("project"), vault.join("Inbox/Notulist"));
        let stem = "meeting_2026-12-17_09-58-21";
        std::fs::create_dir_all(&paths.notes_dir).unwrap();
        let old_format = paths.notes_dir.join(format!("{stem}.md"));
        std::fs::write(&old_format, "# Old summary").unwrap();
        std::fs::create_dir_all(paths.root.join("transcripts")).unwrap();
        corrections::save_names(
            &paths.speaker_names(stem),
            &[("SPEAKER_00".to_owned(), "Marco".to_owned())].into(),
        )
        .unwrap();

        let notice = save_notes(&paths, stem, "Title: DIAS: next steps\n\n## Context\nFirst.").unwrap();
        let note = paths.notes_dir.join("2026-12-17 DIAS- next steps.md");
        assert_eq!(
            notice,
            "Saved as Inbox/Notulist/2026-12-17 DIAS- next steps.md. The previous version is in the Obsidian trash."
        );
        let text = std::fs::read_to_string(&note).unwrap();
        assert!(
            text.starts_with("---\nDate: 2026-12-17\ntype: meeting\nattendees:\n  - Marco\n"),
            "{text}"
        );
        assert!(text.ends_with("---\n\n## Context\nFirst.\n"), "{text}");
        assert!(!old_format.exists() && vault.join(format!(".trash/{stem}.md")).is_file());

        // The user files and edits the note; summarising again keeps both.
        let filed = vault.join("Meeting Notes/DIAS planning.md");
        std::fs::create_dir_all(filed.parent().unwrap()).unwrap();
        std::fs::write(&filed, text.replace("project:\n", "project: \"[[DIAS]]\"\n")).unwrap();
        std::fs::remove_file(&note).unwrap();
        let notice = save_notes(&paths, stem, "Title: Something else\n## Context\nSecond.").unwrap();
        assert!(
            notice.starts_with("Saved as Meeting Notes/DIAS planning.md."),
            "{notice}"
        );
        let text = std::fs::read_to_string(&filed).unwrap();
        assert!(
            text.contains("project: \"[[DIAS]]\"\n") && text.contains("## Context\nSecond."),
            "{text}"
        );
        assert!(
            vault.join(".trash/DIAS planning.md").is_file(),
            "the previous version is kept"
        );
        assert_eq!(
            std::fs::read_dir(&paths.notes_dir).unwrap().count(),
            0,
            "no stray drafts"
        );
        std::fs::remove_dir_all(vault).unwrap();
    }

    #[test]
    fn naming_a_speaker_updates_transcript_and_notes_without_summarising() {
        let vault = std::env::temp_dir().join(format!("notulist-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&vault);
        std::fs::create_dir_all(vault.join(".obsidian")).unwrap();
        let paths = Paths::new(vault.join("project"), vault.join("Inbox"));
        let stem = "meeting_2026-12-17_09-58-21";
        std::fs::create_dir_all(paths.transcript_dir()).unwrap();
        std::fs::write(
            paths.transcript(stem),
            "SPEAKER_00: Hallo.\nSPEAKER_01: Dag.\nSPEAKER_02: Ik ook.\n",
        )
        .unwrap();
        save_notes(
            &paths,
            stem,
            "Title: Kick-off\n## Actions\n- [ ] SPEAKER_01 sends the plan to SPEAKER_00.",
        )
        .unwrap();
        let note = paths.notes_dir.join("2026-12-17 Kick-off.md");

        let mut s = State::new(paths.clone(), None);
        s.rescan();
        s.open(stem);
        assert!(s.identify_wanted());
        assert_eq!(s.unnamed_speakers(), ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]);
        s.identify_edits.insert("SPEAKER_01".into(), TextEdit::new(" Ann "));
        s.name_speaker("SPEAKER_01", None);
        s.name_speaker("SPEAKER_00", Some("Marco"));
        // Two labels for one person: the same name merges them.
        s.name_speaker("SPEAKER_02", Some("Marco"));
        assert!(!s.identify_wanted(), "everyone has a name");

        let text = std::fs::read_to_string(&note).unwrap();
        assert!(text.contains("attendees:\n  - Marco\n  - Ann\n"), "{text}");
        assert!(text.contains("- [ ] Ann sends the plan to Marco."), "{text}");
        assert_eq!(
            std::fs::read_to_string(paths.transcript(stem)).unwrap(),
            "Marco: Hallo.\nAnn: Dag.\nMarco: Ik ook.\n"
        );
        assert_eq!(s.known_names, ["Ann", "Marco"]);
        assert!(
            !vault.join(".trash").exists(),
            "naming is not a new version of the notes"
        );

        let mut other = State::new(paths.clone(), None);
        std::fs::write(paths.transcript("meeting_b"), "SPEAKER_00: x\n").unwrap();
        other.open("meeting_b");
        other.set_identify_skipped(true);
        assert!(!other.identify_wanted());
        assert!(
            State::new(paths, None).identify_skipped.contains("meeting_b"),
            "skipping is remembered"
        );
        std::fs::remove_dir_all(vault).unwrap();
    }

    #[test]
    fn deleting_a_meeting_removes_its_files_and_trashes_its_notes() {
        let vault = std::env::temp_dir().join(format!("notulist-delete-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&vault);
        std::fs::create_dir_all(vault.join(".obsidian")).unwrap();
        let paths = Paths::new(vault.join("project"), vault.join("Inbox"));
        let (stem, other) = ("meeting_2026-12-17_09-58-21", "meeting_2026-12-18_09-00-00");
        std::fs::create_dir_all(paths.root.join("audio-files")).unwrap();
        std::fs::create_dir_all(paths.transcript_dir()).unwrap();
        for path in paths.meeting_files(stem) {
            std::fs::write(path, "x").unwrap();
        }
        std::fs::write(paths.audio(other), "x").unwrap();
        save_notes(&paths, stem, "Title: Gone\n## Notes\nx").unwrap();

        let mut s = State::new(paths.clone(), None);
        s.rescan();
        s.open(stem);
        s.set_identify_skipped(true);
        s.delete_meeting();
        assert!(paths.meeting_files(stem).iter().all(|p| !p.exists()));
        assert!(
            vault.join(".trash/2026-12-17 Gone.md").is_file(),
            "the notes can be restored"
        );
        assert!(!s.identify_skipped.contains(stem));
        assert_eq!(s.meetings.iter().map(|m| m.stem.as_str()).collect::<Vec<_>>(), [other]);
        assert_eq!(s.page, Page::Meeting(other.to_owned()), "the next meeting opens");

        s.enqueue(other, Kind::Transcribe);
        s.delete_meeting();
        assert!(paths.audio(other).exists(), "a meeting being processed is not deleted");
        std::fs::remove_dir_all(vault).unwrap();
    }

    #[test]
    fn instructions_are_kept_per_meeting() {
        let root = std::env::temp_dir().join(format!("notulist-instr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let paths = Paths::new(&root, root.join("notes"));
        let mut s = State::new(paths.clone(), None);
        s.open("meeting_a");
        s.instructions = TextEdit::new("Skip the Christmas chat");
        s.open("meeting_b");
        assert_eq!(s.instructions.text, "", "each meeting has its own");
        assert_eq!(
            std::fs::read_to_string(paths.instructions("meeting_a")).unwrap(),
            "Skip the Christmas chat\n",
            "switching away saves them"
        );
        s.open("meeting_a");
        assert_eq!(s.instructions.text, "Skip the Christmas chat");
        s.instructions = TextEdit::new("  ");
        s.enqueue("meeting_a", Kind::Summarize);
        assert!(
            !paths.instructions("meeting_a").exists(),
            "cleared instructions leave no file"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn corrections_and_speaker_names_reach_the_files() {
        let root = std::env::temp_dir().join(format!("notulist-fix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let paths = Paths::new(&root, root.join("notes"));
        let stem = "meeting_2026-12-18_10-00-00";
        std::fs::create_dir_all(root.join("transcripts")).unwrap();
        std::fs::write(
            paths.transcript(stem),
            "SPEAKER_00: Dias is traag.\nSPEAKER_01: Ja, Dias.\n",
        )
        .unwrap();
        std::fs::write(paths.glossary(), "# Glossary\n").unwrap();

        let mut s = State::new(paths.clone(), None);
        s.open(stem);
        s.fix_wrong = TextEdit::new("Dias");
        s.fix_right = TextEdit::new("DIAS");
        assert_eq!(s.fix_matches(), 2);
        s.correct();
        assert_eq!(
            std::fs::read_to_string(paths.transcript(stem)).unwrap(),
            "SPEAKER_00: DIAS is traag.\nSPEAKER_01: Ja, DIAS.\n"
        );
        assert!(
            std::fs::read_to_string(paths.glossary())
                .unwrap()
                .contains("Dias -> DIAS")
        );

        s.start_rename("SPEAKER_00");
        s.rename = TextEdit::new("Marco");
        s.finish_rename();
        assert_eq!(
            std::fs::read_to_string(paths.transcript(stem)).unwrap(),
            "Marco: DIAS is traag.\nSPEAKER_01: Ja, DIAS.\n"
        );

        // Transcribing the meeting again brings back diarization's labels; the names return.
        std::fs::write(paths.transcript(stem), "SPEAKER_00: Opnieuw.\n").unwrap();
        restore_speaker_names(&paths, stem).unwrap();
        assert_eq!(
            std::fs::read_to_string(paths.transcript(stem)).unwrap(),
            "Marco: Opnieuw.\n"
        );

        // A colon would make the name unreadable as a speaker label.
        s.start_rename("SPEAKER_01");
        s.rename = TextEdit::new("Ann: boss");
        s.finish_rename();
        assert!(s.fix_note.as_ref().is_some_and(|(_, problem)| *problem));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failed_step_drops_the_rest_of_that_meeting() {
        let mut s = State::new(
            Paths::new(
                std::env::temp_dir().join("notulist-empty"),
                std::env::temp_dir().join("notulist-empty-notes"),
            ),
            None,
        );
        s.enqueue("a", Kind::Transcribe);
        s.enqueue("a", Kind::Summarize);
        s.finished(Err("boom".into()));
        assert!(s.pending("a").is_none());
        assert_eq!(s.errors.get("a").map(String::as_str), Some("boom"));
    }
}
