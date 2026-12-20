"""Shared story contract vocabulary constants (no model/schema imports)."""
from __future__ import annotations

STORY_PLAN_SCHEMA_VERSION = "4.2"
EVIDENCE_FIELD_SEPARATOR = "\u241e"

PLOT_TEXT_FIELDS = (
    "logline", "protagonist_goal", "opposition", "pressure", "story_engine", "reversal",
    "climax_choice", "resolution", "relationships", "named_entities", "key_objects",
)
FATE_STATUSES = frozenset({"alive", "dead", "unknown", "terminated", "destroyed"})
APPEARANCE_CONTEXTS = frozenset({
    "physical", "flashback", "recording", "hologram", "memory", "remote_voice",
})
CAST_EMBODIMENTS = frozenset({"embodied", "non_embodied", "uncertain"})
SOURCE_FACT_CATEGORIES = frozenset({
    "character", "relationship", "setting_or_entity", "chronology",
    "decision_or_consequence", "reveal_or_twist", "character_outcome",
    "must_not_contradict",
})
SOURCE_FACT_CERTAINTIES = frozenset({"fixed", "optional", "ambiguous"})
EVIDENCE_FIELDS = frozenset({
    "event", "purpose", "next_cause", "entry_location", "entry_character_ids",
    "on_screen_character_ids", "exit_location", "exit_present_ids", "scene_location",
    "opening", "state_event", "plot_field", "cast",
})
SCENE_ORDER = (
    "purpose", "entry_location", "entry_present", "on_screen_present",
    "event", "exit_location", "exit_present", "next_cause",
)
AUTHORED_SCENE_FIELDS = (
    "purpose", "on_screen_character_ids", "event", "exit_location", "exit_present_ids", "next_cause",
)
OPENING_FIELDS = ("location", "present_character_ids")
SCENE_STATE_SOURCES = {
    "purpose": "purpose", "entry_location": "entry_location",
    "entry_present": "entry_character_ids", "on_screen_present": "on_screen_character_ids",
    "event": "event", "exit_location": "exit_location",
    "exit_present": "exit_present_ids", "next_cause": "next_cause",
}
