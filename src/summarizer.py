"""Summarization module for Notulist, using a local model served by Ollama.

Transcripts never leave this computer: the summarizer talks only to an Ollama
server on a loopback address and refuses any other host.
"""

import ipaddress
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_MODEL = "qwen4"
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_NOTES_DIR = "~/Notes/📥 Inbox/Notulist"
THINK_LEVELS = ("off", "low", "high", "xhigh")

# Rough size of a token in characters of Dutch/English text; errs on the
# small side so the context window is never too short for the transcript.
CHARS_PER_TOKEN = 3
# Room for the answer (thinking included) on top of prompt and transcript.
OUTPUT_TOKEN_BUDGET = 16000


def notes_dir() -> Path:
    """Where summaries go: NOTULIST_NOTES_DIR, else a Notulist folder in the Obsidian inbox."""
    return Path(os.getenv("NOTULIST_NOTES_DIR") or DEFAULT_NOTES_DIR).expanduser()


def ensure_local(host: str) -> str:
    """Return host as a URL if it points at this machine, else raise.

    Accepts localhost and loopback IPs (127.0.0.0/8, ::1), with or without a
    scheme, as OLLAMA_HOST may be written either way.
    """
    url = host if "://" in host else f"http://{host}"
    hostname = urlparse(url).hostname or ""
    if hostname == "localhost":
        return url.rstrip("/")
    try:
        if ipaddress.ip_address(hostname).is_loopback:
            return url.rstrip("/")
    except ValueError:
        pass
    raise ValueError(
        f"Refusing Ollama host {host!r}: summaries run only on this computer, "
        "so the host must be localhost or a loopback address."
    )


def context_size(*texts: str) -> int:
    """Context window (tokens) big enough for the texts plus the answer."""
    needed = sum(len(t) for t in texts) // CHARS_PER_TOKEN + OUTPUT_TOKEN_BUDGET
    # Round up to a power of two, the sizes llama.cpp allocates cleanly.
    return 1 << (needed - 1).bit_length()


class Summarizer:
    """Handles meeting transcript summarization with a local Ollama model."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str | None = None,
        think: str = "low",
    ):
        """Initialize summarizer.

        Args:
            model: Ollama model name
            host: Ollama server (if None, reads OLLAMA_HOST, else localhost)
            think: Thinking level: off, low, high or xhigh
        """
        if think not in THINK_LEVELS:
            raise ValueError(f"think must be one of {', '.join(THINK_LEVELS)}")
        self.host = ensure_local(host or os.getenv("OLLAMA_HOST") or DEFAULT_HOST)
        self.model = model
        self.think = think

    def load_prompt(self, prompt_path: Path | None = None) -> str:
        """Load summarization prompt from file.

        Args:
            prompt_path: Path to prompt file (if None, uses default)

        Returns:
            Prompt text
        """
        if prompt_path is None:
            project_root = Path(__file__).parent.parent
            prompt_path = project_root / "prompts" / "default_prompt.txt"

        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    def summarize(
        self,
        transcript_path: Path,
        output_path: Path | None = None,
        prompt_path: Path | None = None,
    ) -> str:
        """Summarize meeting transcript with the local model.

        Args:
            transcript_path: Path to transcript file
            output_path: Path to save summary (if None, auto-generated)
            prompt_path: Path to prompt file (if None, uses default)

        Returns:
            Summary text in markdown format
        """
        if not transcript_path.exists():
            raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript = f.read()

        print(f"Summarizing: {transcript_path.name}")
        print(f"Transcript length: {len(transcript)} characters")

        system_prompt = self.load_prompt(prompt_path)
        user_message = f"Here is the meeting transcript to analyze:\n\n{transcript}"
        num_ctx = context_size(system_prompt, user_message)

        print(
            f"Running {self.model} locally via Ollama (context {num_ctx} tokens, thinking {self.think})..."
        )
        summary, stats = self._chat(system_prompt, user_message, num_ctx)

        print("Summary generated!")
        print(f"Summary length: {len(summary)} characters")
        print(
            f"Tokens used: {stats.get('prompt_eval_count', '?')} input, "
            f"{stats.get('eval_count', '?')} output "
            f"in {stats.get('total_duration', 0) / 1e9:.0f}s"
        )

        if output_path is None:
            output_path = self._generate_output_path(transcript_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary)

        print(f"Saved to: {output_path}\n")

        return summary

    def _chat(
        self, system_prompt: str, user_message: str, num_ctx: int
    ) -> tuple[str, dict]:
        """Stream one chat request; return the answer text and Ollama's final stats."""
        body = {
            "model": self.model,
            "stream": True,
            "think": False if self.think == "off" else self.think,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "options": {"num_ctx": num_ctx},
        }
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        parts = []
        final = {}
        try:
            # No timeout: a long meeting on a partly CPU-hosted model can take minutes.
            with urllib.request.urlopen(request) as response:
                for line in response:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise RuntimeError(f"Ollama error: {chunk['error']}")
                    parts.append(chunk.get("message", {}).get("content", ""))
                    if chunk.get("done"):
                        final = chunk
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host} ({e.reason}). Is it running? Try: ollama serve"
            ) from e

        if final.get("done_reason") == "length":
            raise RuntimeError("Summary was cut off: the model ran out of context")

        summary = "".join(parts).strip()
        if not summary:
            raise RuntimeError("The model returned an empty summary")
        return summary, final

    def _generate_output_path(self, transcript_path: Path) -> Path:
        """Generate output path for summary based on transcript filename.

        Args:
            transcript_path: Path to transcript file

        Returns:
            Path for summary file
        """
        return notes_dir() / f"{transcript_path.stem}.md"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python summarizer.py <transcript_file> [prompt_file]")
        sys.exit(1)

    transcript_file = Path(sys.argv[1])
    prompt_file = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    summarizer = Summarizer()
    summarizer.summarize(transcript_file, prompt_path=prompt_file)
