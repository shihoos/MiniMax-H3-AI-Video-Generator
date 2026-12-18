from __future__ import annotations

from dataclasses import dataclass
from typing import Any


IN_PERSON_DELIVERIES = {"in_person", "on_screen", "onscreen", "visible", "live"}
DELIVERY_ALIASES = {
    "in-person": "in_person",
    "in person": "in_person",
    "onscreen": "in_person",
    "on_screen": "in_person",
    "visible": "in_person",
    "live": "in_person",
    "off_screen": "remote",
    "offscreen": "remote",
    "off-screen": "remote",
    "voice_over": "voice_over",
    "voiceover": "voice_over",
    "radio": "remote",
    "intercom": "remote",
    "phone": "remote",
    "hologram": "remote",
    "recording": "recorded",
    "recorded": "recorded",
    "playback": "recorded",
    "inner_monologue": "inner_monologue",
    "internal": "inner_monologue",
}


def normalize_delivery(value: Any) -> str:
    """Normalize a Qwen-authored delivery label without discarding unknown values."""
    raw = str(value or "in_person").strip()
    if not raw:
        return "in_person"
    key = raw.casefold().replace(" ", "_")
    if key in {"in_person"}:
        return "in_person"
    aliased = DELIVERY_ALIASES.get(key) or DELIVERY_ALIASES.get(raw.casefold())
    if aliased:
        return aliased
    return key


def is_remote_delivery(value: Any) -> bool:
    """True when a typed delivery describes non-in-person/audio-only speech."""
    return normalize_delivery(value) not in IN_PERSON_DELIVERIES


@dataclass
class DialogueEvent:
    """Production-owned dialogue event.

    Qwen supplies speaker/text/continuation intent. Deterministic scheduling
    supplies exact timing after canonical speaker resolution.
    """

    dialogue_id: str
    speaker_id: str
    speaker_name: str
    text: str
    start_seconds: float = 0.0
    end_seconds: float = 0.0
    pre_roll_seconds: float = 0.0
    post_roll_seconds: float = 0.0
    continues_from_previous_shot: bool = False
    continues_to_next_shot: bool = False
    expected_duration_ms: int | None = None
    duration_source: str = "wpm_estimate"
    delivery: str = "in_person"
    delivery_channel: str = ""
    quote_id: int | None = None
    source_start: int | None = None
    source_end: int | None = None

    def __post_init__(self) -> None:
        self.dialogue_id = str(self.dialogue_id or "").strip()
        self.speaker_id = str(self.speaker_id or "").strip()
        self.speaker_name = str(self.speaker_name or "").strip()
        self.text = str(self.text or "")
        if not self.dialogue_id:
            raise ValueError("dialogue_id cannot be empty.")
        if not self.speaker_id:
            raise ValueError("speaker_id cannot be empty.")
        if not self.speaker_name:
            raise ValueError("speaker_name cannot be empty.")
        if not self.text.strip():
            raise ValueError("Dialogue text cannot be empty.")
        for name in (
            "start_seconds",
            "end_seconds",
            "pre_roll_seconds",
            "post_roll_seconds",
        ):
            value = float(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
            setattr(self, name, value)
        if self.end_seconds < self.start_seconds:
            raise ValueError("Dialogue end cannot precede start.")
        if self.expected_duration_ms is not None:
            self.expected_duration_ms = int(self.expected_duration_ms)
            if self.expected_duration_ms <= 0:
                raise ValueError("expected_duration_ms must be greater than zero.")
        self.duration_source = str(self.duration_source or "wpm_estimate").strip()
        self.delivery = normalize_delivery(self.delivery)
        self.delivery_channel = str(self.delivery_channel or "").strip()
        for name in ("quote_id", "source_start", "source_end"):
            value = getattr(self, name)
            if value is not None:
                try:
                    setattr(self, name, int(value))
                except (TypeError, ValueError):
                    setattr(self, name, None)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dialogue_id": self.dialogue_id,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "text": self.text,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "pre_roll_seconds": self.pre_roll_seconds,
            "post_roll_seconds": self.post_roll_seconds,
            "continues_from_previous_shot": self.continues_from_previous_shot,
            "continues_to_next_shot": self.continues_to_next_shot,
            "expected_duration_ms": self.expected_duration_ms,
            "duration_source": self.duration_source,
            "delivery": self.delivery,
            "delivery_channel": self.delivery_channel,
            "quote_id": self.quote_id,
            "source_start": self.source_start,
            "source_end": self.source_end,
        }

    @staticmethod
    def json_schema() -> dict:
        return {
            "type": "object",
            "properties": {
                "speaker": {"type": "string"},
                "text": {"type": "string"},
                "continues_from_previous_shot": {"type": "boolean"},
                "continues_to_next_shot": {"type": "boolean"},
                "delivery": {"type": "string", "minLength": 1},
                "delivery_channel": {"type": "string"},
                "quote_id": {"type": "integer"},
                "source_start": {"type": "integer"},
                "source_end": {"type": "integer"},
            },
            "required": [
                "speaker",
                "text",
                "continues_from_previous_shot",
                "continues_to_next_shot",
            ],
            "additionalProperties": False,
        }
