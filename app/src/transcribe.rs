//! Transcription runs in the project's Python environment (Cohere Transcribe 2.0, pyannote,
//! glossary): this module starts `src/notulist.py transcribe` and reads what it prints.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

/// Where a transcription is, from the lines the Python CLI prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    LoadingModel,
    Transcribing,
    Speakers,
    Glossary,
    Saved,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Stage::LoadingModel => "Loading the transcription model",
            Stage::Transcribing => "Transcribing",
            Stage::Speakers => "Identifying speakers",
            Stage::Glossary => "Applying glossary corrections",
            Stage::Saved => "Saving transcript",
        }
    }

    /// The stage a printed line moves to, if any.
    pub fn from_line(line: &str) -> Option<Stage> {
        let line = line.trim();
        if line.starts_with("Loading ") && line.contains("model") {
            Some(Stage::LoadingModel)
        } else if line.starts_with("Transcribing") {
            Some(Stage::Transcribing)
        } else if line.starts_with("Performing speaker diarization") {
            Some(Stage::Speakers)
        } else if line.starts_with("Applying glossary") {
            Some(Stage::Glossary)
        } else if line.starts_with("Saved to:") {
            Some(Stage::Saved)
        } else {
            None
        }
    }
}

pub struct Options {
    pub diarize: bool,
    pub glossary: Option<PathBuf>,
}

/// The Python interpreter to use: the project's virtualenv when it exists, else `uv run python`.
fn python(root: &Path) -> Command {
    let venv = root.join(".venv").join("bin").join("python");
    if venv.is_file() {
        Command::new(venv)
    } else {
        let mut c = Command::new("uv");
        c.args(["run", "--project"]).arg(root).arg("python");
        c
    }
}

/// A running transcription that another thread can cancel.
#[derive(Clone, Default)]
pub struct Handle {
    child: Arc<Mutex<Option<Child>>>,
}

impl Handle {
    pub fn cancel(&self) {
        if let Some(child) = self.child.lock().unwrap().as_mut() {
            let _ = child.kill();
        }
    }
}

/// Runs the transcription to the end, calling `on_line` for every printed line. Blocks: call it
/// off the UI thread. Fails with the last lines printed when Python exits with an error.
pub fn run(
    root: &Path,
    audio: &Path,
    opts: &Options,
    handle: &Handle,
    mut on_line: impl FnMut(&str),
) -> Result<(), String> {
    let mut cmd = python(root);
    cmd.arg(root.join("src").join("notulist.py"))
        .arg("transcribe")
        .arg(audio);
    if opts.diarize {
        cmd.arg("--enable-diarization");
    }
    if let Some(g) = &opts.glossary {
        cmd.arg(format!("--glossary={}", g.display()));
    }
    cmd.current_dir(root)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        // Progress bars and warnings go to stderr; merge them by reading both.
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| format!("Could not start Python: {e}"))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    *handle.child.lock().unwrap() = Some(child);

    // stderr on its own thread, so neither pipe fills up and stalls Python.
    let err_lines = std::thread::spawn(move || {
        BufReader::new(stderr)
            .lines()
            .map_while(Result::ok)
            .collect::<Vec<String>>()
    });
    let mut tail: Vec<String> = Vec::new();
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        on_line(&line);
        if !line.trim().is_empty() {
            tail.push(line);
            if tail.len() > 8 {
                tail.remove(0);
            }
        }
    }
    let err_lines = err_lines.join().unwrap_or_default();

    let status = handle.child.lock().unwrap().take().map(|mut c| c.wait());
    match status {
        Some(Ok(s)) if s.success() => Ok(()),
        Some(Ok(s)) => {
            #[cfg(unix)]
            if std::os::unix::process::ExitStatusExt::signal(&s).is_some() {
                return Err("Cancelled".into());
            }
            let detail: Vec<&str> = tail
                .iter()
                .map(String::as_str)
                .chain(err_lines.iter().rev().take(3).rev().map(String::as_str))
                .collect();
            Err(format!("Transcription failed ({s}):\n{}", detail.join("\n")))
        }
        Some(Err(e)) => Err(format!("Lost track of Python: {e}")),
        None => Err("Cancelled".into()),
    }
}

/// True if a 16-bit WAV file holds only zero samples: the microphone delivered no sound.
/// Files that are not 16-bit WAV are never reported silent (as in the Python CLI).
pub fn wav_is_silent(path: &Path) -> bool {
    let Ok(mut r) = hound::WavReader::open(path) else {
        return false;
    };
    if r.spec().bits_per_sample != 16 {
        return false;
    }
    r.samples::<i16>().all(|s| s.is_ok_and(|s| s == 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_follow_the_cli_output() {
        let lines = [
            ("Loading cohere-2.0 model on cuda...", Some(Stage::LoadingModel)),
            ("Transcribing: meeting.wav", Some(Stage::Transcribing)),
            ("  Segment 3: 1.0s - 4.2s", None),
            ("Performing speaker diarization...", Some(Stage::Speakers)),
            ("Applying glossary corrections...", Some(Stage::Glossary)),
            ("Saved to: transcripts/meeting.txt", Some(Stage::Saved)),
        ];
        for (line, stage) in lines {
            assert_eq!(Stage::from_line(line), stage, "{line}");
        }
    }

    fn write_wav(name: &str, samples: &[i16]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("notulist-{name}-{}.wav", std::process::id()));
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for s in samples {
            w.write_sample(*s).unwrap();
        }
        w.finalize().unwrap();
        path
    }

    #[test]
    fn digital_silence_is_detected() {
        let silent = write_wav("silent", &[0; 16_000]);
        let sound = write_wav("sound", &[0, 0, 3, 0]);
        assert!(wav_is_silent(&silent));
        assert!(!wav_is_silent(&sound));
        std::fs::remove_file(silent).unwrap();
        std::fs::remove_file(sound).unwrap();
    }
}
