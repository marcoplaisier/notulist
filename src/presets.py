"""Meeting preset management for notulist."""

import json
from pathlib import Path
from typing import Dict, Optional, Any


class MeetingPreset:
    """Represents a meeting preset configuration."""

    def __init__(
        self,
        name: str,
        language: str,
        num_speakers: Optional[int],
        description: str,
    ):
        self.name = name
        self.language = language
        self.num_speakers = num_speakers
        self.description = description

    def to_dict(self) -> Dict[str, Any]:
        """Convert preset to dictionary."""
        return {
            "language": self.language,
            "num_speakers": self.num_speakers,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, name: str, data: Dict[str, Any]) -> "MeetingPreset":
        """Create preset from dictionary."""
        return cls(
            name=name,
            language=data["language"],
            num_speakers=data.get("num_speakers"),
            description=data.get("description", ""),
        )


class PresetManager:
    """Manages meeting presets."""

    DEFAULT_PRESETS = {
        "standup": {
            "language": "en",
            "num_speakers": 4,
            "description": "English standup meeting with 2-6 participants",
        },
        "checkin": {
            "language": "nl",
            "num_speakers": 3,
            "description": "Dutch check-in with 2-4 participants",
        },
        "general": {
            "language": "nl",
            "num_speakers": None,
            "description": "Dutch meeting with many participants (auto-detect)",
        },
        "dutch-1on1": {
            "language": "nl",
            "num_speakers": 2,
            "description": "Dutch one-on-one meeting",
        },
        "english-1on1": {
            "language": "en",
            "num_speakers": 2,
            "description": "English one-on-one meeting",
        },
    }

    def __init__(self, config_dir: Path):
        """Initialize preset manager.

        Args:
            config_dir: Directory to store presets file
        """
        self.config_dir = config_dir
        self.presets_file = config_dir / "presets.json"
        self._ensure_presets_exist()

    def _ensure_presets_exist(self) -> None:
        """Create default presets file if it doesn't exist."""
        if not self.presets_file.exists():
            self.config_dir.mkdir(parents=True, exist_ok=True)
            with open(self.presets_file, "w") as f:
                json.dump(self.DEFAULT_PRESETS, f, indent=2)

    def load_presets(self) -> Dict[str, MeetingPreset]:
        """Load all presets from file.

        Returns:
            Dictionary mapping preset names to MeetingPreset objects
        """
        try:
            with open(self.presets_file) as f:
                data = json.load(f)
            return {
                name: MeetingPreset.from_dict(name, preset_data)
                for name, preset_data in data.items()
            }
        except (FileNotFoundError, json.JSONDecodeError):
            # If file is corrupted, recreate with defaults
            self._ensure_presets_exist()
            with open(self.presets_file) as f:
                data = json.load(f)
            return {
                name: MeetingPreset.from_dict(name, preset_data)
                for name, preset_data in data.items()
            }

    def get_preset(self, name: str) -> Optional[MeetingPreset]:
        """Get a specific preset by name.

        Args:
            name: Name of the preset

        Returns:
            MeetingPreset if found, None otherwise
        """
        presets = self.load_presets()
        return presets.get(name)

    def list_presets(self) -> Dict[str, MeetingPreset]:
        """List all available presets.

        Returns:
            Dictionary of all presets
        """
        return self.load_presets()

    def add_preset(
        self,
        name: str,
        language: str,
        num_speakers: Optional[int],
        description: str = "",
    ) -> None:
        """Add or update a preset.

        Args:
            name: Preset name
            language: Meeting language (e.g., 'en', 'nl')
            num_speakers: Expected number of speakers (None for auto-detect)
            description: Human-readable description
        """
        presets = self.load_presets()
        presets[name] = MeetingPreset(name, language, num_speakers, description)

        # Convert back to dict format for JSON
        data = {name: preset.to_dict() for name, preset in presets.items()}

        with open(self.presets_file, "w") as f:
            json.dump(data, f, indent=2)

    def delete_preset(self, name: str) -> bool:
        """Delete a preset.

        Args:
            name: Name of preset to delete

        Returns:
            True if deleted, False if preset didn't exist
        """
        presets = self.load_presets()
        if name not in presets:
            return False

        del presets[name]

        # Convert back to dict format for JSON
        data = {name: preset.to_dict() for name, preset in presets.items()}

        with open(self.presets_file, "w") as f:
            json.dump(data, f, indent=2)

        return True
