"""Glossary management for transcription corrections.

Supports loading glossary files to:
1. Provide hints to Whisper via initial_prompt (names)
2. Apply post-processing corrections (all terms)
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple


class Glossary:
    """Manages glossary terms and corrections for transcription."""

    def __init__(self, glossary_path: Path = None):
        """Initialize glossary.

        Args:
            glossary_path: Path to glossary file (optional)
        """
        self.names: List[str] = []
        self.corrections: List[Tuple[str, str]] = []  # (pattern, replacement)

        if glossary_path:
            self.load(glossary_path)

    def load(self, glossary_path: Path) -> None:
        """Load glossary from file.

        Format:
            # Comments start with hash
            John Smith                    # Single terms (names for initial_prompt)
            PET -> KET                   # Corrections (wrong -> correct)
            pet -> KET                   # Case-sensitive corrections
            Acme Corporation -> ACME Corp

        Args:
            glossary_path: Path to glossary file
        """
        if not glossary_path.exists():
            raise FileNotFoundError(f"Glossary file not found: {glossary_path}")

        with open(glossary_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                # Strip comments and whitespace
                line = line.split('#')[0].strip()
                if not line:
                    continue

                # Check if it's a correction (contains ->)
                if '->' in line:
                    parts = line.split('->')
                    if len(parts) != 2:
                        print(f"Warning: Invalid correction on line {line_num}: {line}")
                        continue
                    wrong, correct = parts[0].strip(), parts[1].strip()
                    if wrong and correct:
                        self.corrections.append((wrong, correct))
                else:
                    # Single term (name for initial_prompt)
                    self.names.append(line)

        print(f"Loaded glossary: {len(self.names)} names, {len(self.corrections)} corrections")

    def get_initial_prompt(self) -> str:
        """Get initial prompt for Whisper with names.

        Returns:
            Comma-separated list of names for Whisper initial_prompt
        """
        if not self.names:
            return ""

        # Whisper initial_prompt works best with natural sentences
        # But a list of names also helps guide transcription
        return ", ".join(self.names[:20])  # Limit to avoid token limit

    def apply_corrections(self, text: str) -> str:
        """Apply corrections to transcribed text.

        Args:
            text: Original transcription

        Returns:
            Corrected text
        """
        if not self.corrections:
            return text

        corrected = text
        corrections_applied = []

        for wrong, correct in self.corrections:
            # Escape special regex characters in the wrong term
            pattern = re.escape(wrong)

            # Use word boundaries for whole-word matching (if it looks like a word)
            # For acronyms like PET, we want whole-word matching
            # For phrases, we don't need word boundaries
            if wrong.replace(' ', '').isalnum():
                # Single word or acronym - use word boundaries
                if ' ' not in wrong:
                    pattern = r'\b' + pattern + r'\b'

            # Count occurrences before replacement
            before_count = len(re.findall(pattern, corrected))
            if before_count > 0:
                corrected = re.sub(pattern, correct, corrected)
                corrections_applied.append(f"{wrong} -> {correct} ({before_count}x)")

        if corrections_applied:
            print(f"Applied {len(corrections_applied)} corrections:")
            for correction in corrections_applied[:10]:  # Show first 10
                print(f"  - {correction}")
            if len(corrections_applied) > 10:
                print(f"  ... and {len(corrections_applied) - 10} more")

        return corrected

    def apply_corrections_with_count(self, text: str) -> Tuple[str, int]:
        """Apply corrections to transcribed text and return count.

        Args:
            text: Original transcription

        Returns:
            Tuple of (corrected text, total corrections count)
        """
        if not self.corrections:
            return text, 0

        corrected = text
        total_corrections = 0
        corrections_applied = []

        for wrong, correct in self.corrections:
            # Escape special regex characters in the wrong term
            pattern = re.escape(wrong)

            # Use word boundaries for whole-word matching (if it looks like a word)
            # For acronyms like PET, we want whole-word matching
            # For phrases, we don't need word boundaries
            if wrong.replace(' ', '').isalnum():
                # Single word or acronym - use word boundaries
                if ' ' not in wrong:
                    pattern = r'\b' + pattern + r'\b'

            # Count occurrences before replacement
            before_count = len(re.findall(pattern, corrected))
            if before_count > 0:
                corrected = re.sub(pattern, correct, corrected)
                corrections_applied.append(f"{wrong} -> {correct} ({before_count}x)")
                total_corrections += before_count

        if corrections_applied:
            print(f"Applied {len(corrections_applied)} corrections (total: {total_corrections}):")
            for correction in corrections_applied[:10]:  # Show first 10
                print(f"  - {correction}")
            if len(corrections_applied) > 10:
                print(f"  ... and {len(corrections_applied) - 10} more")

        return corrected, total_corrections

    def save_template(self, output_path: Path) -> None:
        """Save a template glossary file with examples.

        Args:
            output_path: Path to save template
        """
        template = """# Notulist Glossary File
#
# This file contains terms for improving transcription accuracy.
#
# Format:
#   - Lines starting with # are comments
#   - Single terms (names) help guide Whisper's transcription
#   - Corrections use the format: wrong -> correct
#   - Corrections are case-sensitive
#
# Tips:
#   - Add people's names as single terms
#   - Add common misheard acronyms as corrections (e.g., PET -> KET)
#   - Add company names with corrections for consistency
#   - Test and iterate - add corrections as you find mistakes

# ============================================================================
# PEOPLE'S NAMES
# ============================================================================
# Add names of meeting participants (one per line)
# These help Whisper recognize names during transcription

John Smith
Jane Doe


# ============================================================================
# TECHNICAL TERMS & ACRONYMS
# ============================================================================
# Common mistakes in technical terms and environment names

PET -> KET
pet -> KET
Pet -> KET


# ============================================================================
# COMPANY & PRODUCT NAMES
# ============================================================================
# Ensure consistent formatting of company and product names

Acme Corporation -> ACME Corp
acme corp -> ACME Corp


# ============================================================================
# DOMAIN-SPECIFIC TERMS
# ============================================================================
# Add your industry/domain-specific terms here

API -> API
api -> API
"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(template)

        print(f"Saved glossary template to: {output_path}")


def create_glossary_template(output_path: Path = None) -> None:
    """Create a template glossary file.

    Args:
        output_path: Where to save template (default: .glossary.txt in project root)
    """
    if output_path is None:
        # Save to project root
        project_root = Path(__file__).parent.parent
        output_path = project_root / ".glossary.txt"

    glossary = Glossary()
    glossary.save_template(output_path)


if __name__ == "__main__":
    # Create template when run directly
    create_glossary_template()
