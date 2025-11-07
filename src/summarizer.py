"""Summarization module using Claude API for Notulist."""

from pathlib import Path
import os
import sys
import time
from typing import Dict, Any
from anthropic import Anthropic


class Summarizer:
    """Handles meeting transcript summarization using Claude."""

    def __init__(
        self,
        api_key: str = None,
        model: str = "claude-sonnet-4-20250514",
    ):
        """Initialize summarizer with Claude API.

        Args:
            api_key: Anthropic API key (if None, reads from ANTHROPIC_API_KEY env var)
            model: Claude model to use
        """
        if api_key is None:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError(
                    "API key not found. Set ANTHROPIC_API_KEY environment variable "
                    "or pass api_key parameter."
                )

        self.client = Anthropic(api_key=api_key)
        self.model = model

    def load_prompt(self, prompt_path: Path = None) -> str:
        """Load summarization prompt from file.

        Args:
            prompt_path: Path to prompt file (if None, uses default)

        Returns:
            Prompt text
        """
        if prompt_path is None:
            # Use default prompt from project
            project_root = Path(__file__).parent.parent
            prompt_path = project_root / "prompts" / "default_prompt.txt"

        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    def summarize(
        self,
        transcript_path: Path,
        output_path: Path = None,
        prompt_path: Path = None,
        max_tokens: int = 4096,
    ) -> Dict[str, Any]:
        """Summarize meeting transcript using Claude.

        Args:
            transcript_path: Path to transcript file
            output_path: Path to save summary (if None, auto-generated)
            prompt_path: Path to prompt file (if None, uses default)
            max_tokens: Maximum tokens for response

        Returns:
            Dictionary containing:
            - summary: Summary text in markdown format
            - output_path: Path where summary was saved
            - metadata: Dictionary with summarization parameters and results
        """
        start_time = time.time()
        if not transcript_path.exists():
            raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

        # Load transcript
        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript = f.read()

        print(f"Summarizing: {transcript_path.name}")
        print(f"Transcript length: {len(transcript)} characters")

        # Load prompt
        system_prompt = self.load_prompt(prompt_path)

        # Call Claude API
        print(f"Calling Claude API ({self.model})...")
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": f"Here is the meeting transcript to analyze:\n\n{transcript}",
                    }
                ],
            )

            summary = message.content[0].text

            print(f"Summary generated!")
            print(f"Summary length: {len(summary)} characters")
            print(f"Tokens used: {message.usage.input_tokens} input, {message.usage.output_tokens} output")

        except Exception as e:
            print(f"Error calling Claude API: {e}")
            raise

        # Save to file
        if output_path is None:
            output_path = self._generate_output_path(transcript_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary)

        processing_time = time.time() - start_time
        print(f"Saved to: {output_path}")
        print(f"Processing time: {processing_time:.1f}s\n")

        # Return metadata along with summary
        return {
            "summary": summary,
            "output_path": output_path,
            "metadata": {
                "model_name": self.model,
                "prompt_path": prompt_path,
                "max_tokens": max_tokens,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
                "processing_time_seconds": processing_time
            }
        }

    def _generate_output_path(self, transcript_path: Path) -> Path:
        """Generate output path for summary based on transcript filename.

        Args:
            transcript_path: Path to transcript file

        Returns:
            Path for summary file
        """
        # Get project root (parent of src/)
        project_root = Path(__file__).parent.parent
        notes_dir = project_root / "meeting-notes"
        notes_dir.mkdir(exist_ok=True)

        # Use same filename but with .md extension
        return notes_dir / f"{transcript_path.stem}.md"


if __name__ == "__main__":
    # Simple test mode
    if len(sys.argv) < 2:
        print("Usage: python summarizer.py <transcript_file> [prompt_file]")
        sys.exit(1)

    transcript_file = Path(sys.argv[1])
    prompt_file = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    summarizer = Summarizer()
    summarizer.summarize(transcript_file, prompt_path=prompt_file)
