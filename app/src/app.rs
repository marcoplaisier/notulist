//! Application state and everything that changes it: recording, the job queue, and the threads
//! that transcribe and summarise.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rune::{AppHandle, RecordFormat, Recorder, RecorderConfig, RecorderState};
use rune_kit::shell::PaneState;

use crate::library::{Meeting, Paths, stem_at};
use crate::summarize::{Chunk, Summarizer};
use crate::transcribe::{self, Stage};

/// The CLI's recording format: 48 kHz mono 16-bit WAV.
const SAMPLE_RATE: u32 = 48_000;
/// Seconds of digital silence before the recorder warns that the microphone hears nothing.
const SILENCE_WARNING_SECS: f64 = 3.0;
const TICK: Duration = Duration::from_millis(100);

#[derive(Clone, PartialEq, Eq)]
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

    handle: Option<AppHandle<State>>,
    ticking: Arc<AtomicBool>,
}

impl State {
    pub fn new(paths: Paths, handle: Option<AppHandle<State>>) -> Self {
        let meetings = paths.scan();
        Self {
            paths,
            meetings,
            page: Page::Record,
            tab: Tab::Notes,
            sidebar: PaneState::new(260.0).range(200.0, 420.0),
            notes: None,
            transcript: None,
            devices: Vec::new(),
            device: None,
            device_open: false,
            rec: None,
            rec_error: None,
            auto_process: true,
            diarize: false,
            queue: VecDeque::new(),
            job: None,
            errors: HashMap::new(),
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
            self.page = Page::Meeting(stem.to_owned());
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
            return;
        };
        self.notes = self
            .paths
            .find_notes(stem)
            .and_then(|p| std::fs::read_to_string(p).ok());
        self.transcript = std::fs::read_to_string(self.paths.transcript(stem)).ok();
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

    // ---- Jobs ----------------------------------------------------------------------------

    pub fn enqueue(&mut self, stem: &str, kind: Kind) {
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
                    });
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
                    handle.update(move |s, _| s.finished(result));
                })
            }
        };
        self.job = Some(job);
        match spawned {
            Ok(_) => self.ensure_ticker(),
            Err(e) => self.finished(Err(format!("Could not start a worker thread: {e}"))),
        }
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
        if !rec && !job {
            self.ticking.store(false, Ordering::Relaxed);
        }
        rec || job
    }
}

/// Summarises one meeting's transcript into its notes file. Runs off the UI thread.
fn summarize(
    paths: &Paths,
    stem: &str,
    cancel: &Arc<AtomicBool>,
    streamed: &Arc<Mutex<String>>,
    status: impl Fn(&'static str),
) -> Result<(), String> {
    let transcript =
        std::fs::read_to_string(paths.transcript(stem)).map_err(|e| format!("No transcript to summarise: {e}"))?;
    let prompt = std::fs::read_to_string(paths.prompt())
        .map_err(|e| format!("Prompt file missing ({}): {e}", paths.prompt().display()))?;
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
    let path = paths.notes(stem);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    }
    std::fs::write(&path, summary).map_err(|e| format!("Could not save {}: {e}", path.display()))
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
        let notes = std::fs::read_to_string(paths.notes(&stem)).unwrap();
        assert_eq!(
            notes.trim(),
            streamed.lock().unwrap().trim(),
            "the notes on disk are what streamed in"
        );
        assert!(statuses.lock().unwrap().contains(&"Writing notes"));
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
