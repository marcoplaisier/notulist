//! Summaries from a local model served by Ollama. Transcripts never leave this computer: the
//! client talks only to a loopback address and refuses any other host.

use std::io::{BufRead, BufReader};
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const DEFAULT_MODEL: &str = "qwen4";
pub const DEFAULT_HOST: &str = "http://127.0.0.1:11434";

/// Rough size of a token in characters of Dutch/English text; errs on the small side so the
/// context window is never too short for the transcript.
const CHARS_PER_TOKEN: usize = 3;
/// Room for the answer (thinking included) on top of prompt and transcript.
const OUTPUT_TOKEN_BUDGET: usize = 16_000;

/// Returns `host` as a base URL if it points at this machine. Accepts `localhost` and loopback
/// IPs, with or without a scheme, as `OLLAMA_HOST` may be written either way.
pub fn ensure_local(host: &str) -> Result<String, String> {
    let url = if host.contains("://") {
        host.to_owned()
    } else {
        format!("http://{host}")
    };
    let after_scheme = url.split_once("://").map_or("", |(_, rest)| rest);
    let authority = after_scheme.split('/').next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let hostname = if let Some(v6) = authority.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let local = hostname == "localhost" || hostname.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if local {
        Ok(url.trim_end_matches('/').to_owned())
    } else {
        Err(format!(
            "Refusing Ollama host {host:?}: summaries run only on this computer, so the host must be localhost or a loopback address."
        ))
    }
}

/// Context window (tokens) big enough for the texts plus the answer, as a power of two.
pub fn context_size(texts: &[&str]) -> usize {
    let needed = texts.iter().map(|t| t.len()).sum::<usize>() / CHARS_PER_TOKEN + OUTPUT_TOKEN_BUDGET;
    needed.next_power_of_two()
}

/// The system prompt with the user's instructions for one meeting added. They come last and
/// take precedence, so they can change what the note covers; the front matter and file name are
/// written by the app and stay out of their reach.
pub fn with_instructions(prompt: &str, instructions: &str) -> String {
    let instructions = instructions.trim();
    if instructions.is_empty() {
        return prompt.trim().to_owned();
    }
    format!(
        "{}\n\nThe user gave these extra instructions for this meeting. Follow them, also where they differ from the instructions above, but still start with the Title line:\n{instructions}",
        prompt.trim()
    )
}

/// What the model is sending.
pub enum Chunk<'a> {
    Thinking,
    Text(&'a str),
}

pub struct Summarizer {
    pub host: String,
    pub model: String,
}

impl Summarizer {
    /// Uses `OLLAMA_HOST` when set, else the default local address.
    pub fn from_env() -> Result<Self, String> {
        let host = std::env::var("OLLAMA_HOST").ok().filter(|h| !h.trim().is_empty());
        Ok(Self {
            host: ensure_local(host.as_deref().unwrap_or(DEFAULT_HOST))?,
            model: DEFAULT_MODEL.to_owned(),
        })
    }

    /// Streams a summary of `transcript`, calling `on_chunk` as text arrives, and returns the
    /// whole summary. Stops early with an error once `cancel` is set.
    pub fn summarize(
        &self,
        system_prompt: &str,
        transcript: &str,
        cancel: &Arc<AtomicBool>,
        mut on_chunk: impl FnMut(Chunk<'_>),
    ) -> Result<String, String> {
        let user = format!("Here is the meeting transcript to analyze:\n\n{transcript}");
        let body = serde_json::json!({
            "model": self.model,
            "stream": true,
            "think": "low",
            // Unload right after: Cohere Transcribe needs the GPU memory for the next meeting.
            "keep_alive": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
            "options": {"num_ctx": context_size(&[system_prompt, &user])},
        });

        let response = ureq::post(&format!("{}/api/chat", self.host))
            .send_json(body)
            .map_err(|e| match e {
                ureq::Error::Status(code, r) => {
                    format!("Ollama returned {code}: {}", r.into_string().unwrap_or_default())
                }
                ureq::Error::Transport(t) => {
                    format!(
                        "Cannot reach Ollama at {} ({t}). Is it running? Try: ollama serve",
                        self.host
                    )
                }
            })?;

        let mut summary = String::new();
        for line in BufReader::new(response.into_reader()).lines() {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let line = line.map_err(|e| format!("Lost the connection to Ollama: {e}"))?;
            if line.trim().is_empty() {
                continue;
            }
            let chunk: serde_json::Value =
                serde_json::from_str(&line).map_err(|e| format!("Unreadable reply from Ollama: {e}"))?;
            if let Some(err) = chunk.get("error").and_then(|e| e.as_str()) {
                return Err(format!("Ollama error: {err}"));
            }
            let message = &chunk["message"];
            if message["thinking"].as_str().is_some_and(|t| !t.is_empty()) {
                on_chunk(Chunk::Thinking);
            }
            if let Some(text) = message["content"].as_str().filter(|t| !t.is_empty()) {
                summary.push_str(text);
                on_chunk(Chunk::Text(text));
            }
            if chunk["done"].as_bool() == Some(true) && chunk["done_reason"].as_str() == Some("length") {
                return Err("Summary was cut off: the model ran out of context".into());
            }
        }
        let summary = summary.trim().to_owned();
        if summary.is_empty() {
            return Err("The model returned an empty summary".into());
        }
        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_hosts_are_accepted() {
        for host in [
            "http://localhost:11434",
            "127.0.0.1:11434",
            "http://127.0.0.2:11434",
            "http://[::1]:11434",
            "localhost",
        ] {
            assert!(ensure_local(host).unwrap().starts_with("http://"), "{host}");
        }
    }

    #[test]
    fn other_hosts_are_refused() {
        for host in [
            "http://192.168.1.10:11434",
            "https://ollama.example.com",
            "0.0.0.0:11434",
            "http://localhost.example.com",
            "http://127.0.0.1@evil.example.com",
        ] {
            assert!(ensure_local(host).is_err(), "{host}");
        }
    }

    #[test]
    fn userinfo_cannot_disguise_a_remote_host() {
        assert!(ensure_local("http://evil.example.com@127.0.0.1:11434").is_ok());
        assert!(ensure_local("http://localhost@evil.example.com").is_err());
    }

    #[test]
    fn instructions_come_last_and_only_when_given() {
        assert_eq!(with_instructions("Base.\n", "  "), "Base.");
        let p = with_instructions("Base.", "Skip the Christmas chat.\n");
        assert!(
            p.starts_with("Base.\n\n") && p.ends_with(":\nSkip the Christmas chat."),
            "{p}"
        );
    }

    #[test]
    fn context_fits_text_plus_answer() {
        assert!(context_size(&["hello"]) >= OUTPUT_TOKEN_BUDGET);
        let text = "x".repeat(300_000);
        let size = context_size(&[&text]);
        assert!(size >= 300_000 / 3 + OUTPUT_TOKEN_BUDGET);
        assert!(size.is_power_of_two());
    }
}
