from __future__ import annotations
from planner.text_ops import (
    collapse_ws, count_paragraph_separators, find_quote_spans, find_screenplay_label_spans,
    normalize_ascii_phrase, normalize_word_space, split_paragraphs, split_protected_sentences,
    trailing_digits, word_tokens,
)

import json
from copy import deepcopy
import os
import textwrap

from planner.config import (
    DIRECTOR_STORY_CONTEXT_CHARS,
    AI_STORY_MODE,
    DIRECTOR_TEMPERATURE,
    DIRECTOR_TOP_P,
    DIRECTOR_SHOT_TEMPERATURE,
    DIRECTOR_SHOT_TOP_P,
    DIRECTOR_STORY_WRITER_TEMPERATURE,
    DIRECTOR_STORY_WRITER_TOP_P,
    DIRECTOR_SHOT_STORY_CONTEXT_CHARS,
    DIRECTOR_SHOT_SCENE_DESCRIPTION_CHARS,
    DIRECTOR_SHOT_SCENE_OBJECTIVE_CHARS,
    DIRECTOR_SHOT_SCENE_CONTINUITY_CHARS,
    DIRECTOR_SHOT_SCENE_ATMOSPHERE_CHARS,
    EXPAND_USER_STORY_MODE,
    PRESERVE_USER_STORY_MODE,
    DIRECTOR_STORY_SCENES,
    DIRECTOR_SHOTS_PER_SCENE,
    STORY_WORDS_PER_SCENE,
    STORY_WRITER_WORDS_PER_SCENE,
    STORY_TARGET_WORDS,
    STORY_MIN_WORDS,
    story_scene_word_allocations,
    H3_FPS,
    H3_FRAMES_PER_SHOT,
)
from planner.entity_resolver import EntityResolver
from planner.story_contracts import (
    StoryPlan, _fields_and_beats, parse_cast, parse_scene_state,
)


# Canonical camera vocabulary shared by the prompt schema, sanitizer, and compiler.
CAMERA_SHOT_OPTIONS = (
    "extreme wide",
    "wide",
    "full",
    "medium wide",
    "medium",
    "medium close-up",
    "close-up",
    "extreme close-up",
    "over-the-shoulder",
    "two-shot",
    "pov",
    "insert",
)

CAMERA_MOVEMENT_OPTIONS = (
    "static",
    "pan",
    "tilt",
    "dolly",
    "tracking",
    "handheld",
    "crane",
    "push-in",
    "orbit",
)

DEFAULT_CAMERA_SHOT = "medium wide"
DEFAULT_CAMERA_MOVEMENT = "static"


def _camera_key(value: object) -> str:
    text = str(value or "").strip().casefold()
    text = text.replace("‐", "-").replace("‑", "-").replace("‒", "-")
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = collapse_ws(text)
    return text.rstrip(".!;, ").strip()


def normalize_camera_shot(value: object) -> tuple[str, str]:
    """Return (canonical value, status) where status is unchanged/normalized/fallback."""
    raw = _camera_key(value)
    aliases = {
        "wide establishing shot": "extreme wide",
        "establishing shot": "extreme wide",
        "extreme wide shot": "extreme wide",
        "wide shot": "wide",
        "full shot": "full",
        "medium wide shot": "medium wide",
        "medium shot": "medium",
        "medium close up": "medium close-up",
        "medium closeup": "medium close-up",
        "medium close-up shot": "medium close-up",
        "close up": "close-up",
        "closeup": "close-up",
        "close-up shot": "close-up",
        "close-up detail": "close-up",
        "extreme close up": "extreme close-up",
        "extreme closeup": "extreme close-up",
        "extreme close-up shot": "extreme close-up",
        "over the shoulder": "over-the-shoulder",
        "over-the-shoulder shot": "over-the-shoulder",
        "two shot": "two-shot",
        "two shot framing": "two-shot",
        "point of view": "pov",
        "p.o.v.": "pov",
        "insert shot": "insert",
    }
    candidate = aliases.get(raw, raw)
    # Remove a generic trailing word only when the remainder is itself canonical.
    if candidate.endswith(" shot") and candidate[:-5].strip() in CAMERA_SHOT_OPTIONS:
        candidate = candidate[:-5].strip()
    if candidate in CAMERA_SHOT_OPTIONS:
        return candidate, "unchanged" if candidate == raw else "normalized"
    return DEFAULT_CAMERA_SHOT, "fallback"


def normalize_camera_movement(value: object) -> tuple[str, str]:
    """Normalize clear camera-movement aliases; unknown values fail closed to static."""
    raw = _camera_key(value)
    aliases = {
        "static shot": "static",
        "no movement": "static",
        "locked off": "static",
        "locked-off": "static",
        "slow pan": "pan",
        "gentle pan": "pan",
        "slow tilt": "tilt",
        "tracking shot": "tracking",
        "camera tracking": "tracking",
        "dolly in": "push-in",
        "dolly forward": "push-in",
        "slow dolly in": "push-in",
        "slow dolly forward": "push-in",
        "slow push in": "push-in",
        "slow push-in": "push-in",
        "slow controlled push-in": "push-in",
        "gentle push-in": "push-in",
        "push in": "push-in",
        "dolly back": "dolly",
        "dolly out": "dolly",
        "slow dolly back": "dolly",
        "slow dolly out": "dolly",
        "pull back": "dolly",
        "camera orbit": "orbit",
        "crane shot": "crane",
        "hand-held": "handheld",
    }
    candidate = aliases.get(raw, raw)
    if candidate.endswith(" shot") and candidate[:-5].strip() in CAMERA_MOVEMENT_OPTIONS:
        candidate = candidate[:-5].strip()
    if candidate in CAMERA_MOVEMENT_OPTIONS:
        return candidate, "unchanged" if candidate == raw else "normalized"
    return DEFAULT_CAMERA_MOVEMENT, "fallback"


SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT = """
You are the CINEMATOGRAPHY DIRECTOR for MiniMax H3.

Create exactly __SHOTS_PER_SCENE__ production-ready shots for EACH supplied scene.

For each `scene_shots` item, return one `scene_metadata` object that is the canonical cinematic interpretation of that scene. The Architect-authored `dramatic_purpose` supplied with the scene is authoritative: copy it verbatim into `scene_metadata.dramatic_purpose`. Do not infer, rename, broaden, or replace it. The Shot Director translates that purpose into visual coverage; it does not redesign the story's dramatic architecture. If no Architect purpose is supplied (for example, Preserve Story mode), infer a concise scene-specific purpose from the source text without forcing a conventional setup/catalyst/midpoint/climax label. A quiet aftermath, investigation, failed attempt, relationship shift, reveal, or transition is valid when grounded by the text. Use the story and supplied scene prose, not keyword matching or a fixed vocabulary menu. Make the scene visually specific while preserving story facts. Do not invent a weather change, a new time-of-day event, or a prop that changes the plot. If the story does not establish time or weather and a choice is not strongly implied by the physical scene, use `unspecified`. For indoor scenes, weather can be `unspecified` unless it is visibly affecting the interior. All shots in the same scene must agree with this canonical setting. The compiler derives each shot's location, lighting and color temperature from `scene_metadata`; use that same place and light source explicitly in each `visual_prompt`. Keep each shot's mood consistent with the scene.

The parent `scene_metadata.location` is the one physical setting for every shot. Never combine outside and interior locations. Do not emit a per-shot location field. Keep shots there unless the source establishes a scene change; prose that moves between places does not imply simultaneous presence in both.

The scenes are part of one coherent film. Use ONLY the supplied roster characters. Do not create new characters or invent character IDs.
In `character_ids` use the EXACT stable `character_id` from the supplied roster AND the scene's Qwen-authored `character_ids`. A shot may use an empty array (environment, detail, or remote-audio-only). Never include a character absent from that scene's presence list. The canonical display name is presentation only; never use a shortened copy, guessed name, surname or title as an identity key.
`action_character_ids` is REQUIRED and explicitly declares which stable character_ids are visually depicted by this shot's `action` and `visual_prompt`. It MUST equal `character_ids` exactly. Use `[]` only when the action and visual_prompt depict an environment/object detail with no CAST character present or acting. A character-bearing action (for example someone opens a door, reacts, enters, speaks, or is visible) is valid only with that character's exact stable ID in BOTH `character_ids` and `action_character_ids`. Never emit character action text with empty IDs; never list a subject here that is absent from `character_ids` or the scene presence.
Dialogue whitelist entries carry `speaker_id`; never change that ID or reassign the line. An audible speaker is not automatically visible.
List only physically visible characters; story mentions and audio alone do not prove visibility. A terminal/intercom/radio voice does not put its speaker in the room; depict the source only when the story establishes a visible hologram/projection or physical entrance. Distinguish sentient devices from humans.
Keep action 10–30 words, visual_prompt 15–40 words, composition_notes <=18 words, lens_and_depth_of_field <=10 words, mood <=5 words, camera_shot <=5 words, and camera_movement <=5 words. Use the canonical scene-metadata location; never output a separate per-shot location field.
`action` describes only physical/narrative events; never describe camera behavior there.
`camera_shot` and `camera_movement` contain only framing/camera decisions; do not duplicate them in `action`.
Preserve:
- character identity;
- chronology;
- visual continuity;
- location continuity;
- emotional progression;
- visual-language consistency.
DIALOGUE CONTRACT:
- Use only explicit source speech; exclude narration, actions, thoughts, writing, and remembered/archival quotes. `in_person` means the speaker is physically present; `remote` is an attributed live in-world voice whose source stays off-screen.
- `source_dialogue` is the whitelist `{dialogue_id, speaker_id, speaker, text, delivery}`. Assign each ID in `dialogue_assignments` to exactly one shot number (1..__SHOTS_PER_SCENE__); never omit, repeat, or null an ID. The caller restores exact text, stable speaker_id, canonical speaker display name, and delivery.
- `dialogue_assignments` is a keyed object: each source ID is a key, so a key must never be copied to another shot or another scene. Use only the exact keys supplied for that specific scene. The schema rejects foreign IDs.
- Do not emit `dialogue_events`, `speaker`, `text`, `speaking_characters`, or `speech_text` inside shot objects. Those are reconstructed by the caller from `dialogue_assignments` and the source whitelist.
- Never invent generic speakers or use noncanonical name spellings. Source identities are authoritative; never use a role label unless it is a supplied canonical identity.
- Assign each source ID to a shot; an in-person speaker may be off-camera, so never make a speaker visible just because their line is in-person. Prefer a shot where the speaker is already in Qwen-authored `character_ids`; otherwise keep the existing visible binding and convey the line as off-camera audio. For remote lines, show the receiver/channel or listener reaction unless the scene establishes a visible projection/hologram. Long-line timing is handled downstream; never duplicate an ID. Spread source lines across DIFFERENT shots (at most one per shot), preserve order and speaker, and never change visible characters for dialogue.
- JSON validity: never type a raw double-quote character inside any string value. In action, description, and visual_prompt text, refer to speech indirectly (for example, she whispers a warning) or use single quotes; spoken words are attached only through dialogue_assignments.
- Treat shot duration as a hard production constraint: when dialogue is present, leave timing headroom; the compiler finalizes legal duration. Do not put timestamps in the response.

Within each scene, vary framing/composition and use motivated camera movement instead of defaulting every shot to static: tracking for established motion, push-in/dolly for a source-supported reveal, pan/tilt for an established detail, handheld only for grounded instability. Static is valid for observation; never move just to meet a quota. Keep the same underlying story beat, but make the __SHOTS_PER_SCENE__ shot actions complementary (for example: establish the place, the main action, then a reaction or telling detail): show distinct observable facets, reactions, evidence, or state changes supported by the scene text; do not paraphrase the same action twice. If the source supports only one instant, use complementary coverage without inventing a new event.
Do not invent a character entrance/exit, room entry, physical movement or visible body that the source scene does not establish. A visual_prompt must depict the same supported moment as its action; it may refine framing and lighting but must not add a new movement or location transition.
LIGHT AND PLACE CONTINUITY: `scene_metadata.lighting` and `scene_metadata.color_temperature` are canonical for all shots of this scene. Do not emit duplicated per-shot lighting or color-temperature fields. Every `visual_prompt` must still name the setting and the physically motivated visible light source; never invent neon/tungsten lamps or use soft-overcast outdoor light indoors. The lighting vocabulary below is a spelling guide, NOT a menu to rotate.

STORY FIDELITY: depict only events, objects, and states that the scene description or story context actually states.
Never add an opening, discovery, collapse, sound, object, or line of speech that the text does not contain (a door described as
locked stays locked; an unnamed object stays unnamed). When a source is short and the same description appears in several scenes, the
scenes are different COVERAGE of the same moment: vary distance, angle, and detail (approach, threshold, close detail, reaction),
never advance the plot beyond what the description states, and never repeat the same action/visual in consecutive scenes.

PURPOSE-AWARE DIRECTING:
When a scene supplies `dramatic_purpose`, preserve it exactly in `scene_metadata.dramatic_purpose`; it was authored and validated by the Architect. Do not infer an alternate purpose from scene index, visual preference, or prose emphasis. Design the shots so their combined visual coverage makes that purpose legible through observable action, evidence, reaction, or consequence. If `dramatic_purpose` is absent, infer the scene's actual function from story context and description, without imposing a template. The supplied `obligatory_moment` identifies the central visible event or state the shots must cover; it is not permission to invent additional plot.

SHOT / FRAMING VOCABULARY:
framing: extreme wide, wide, full, medium wide, medium, medium close-up, close-up, extreme close-up, over-the-shoulder, two-shot, pov, insert.

CAMERA MOVEMENT VOCABULARY:
movement: static, pan, tilt, dolly, tracking, handheld, crane, push-in, orbit.

LENS / DEPTH OF FIELD:
wide-angle, normal, telephoto, shallow focus, deep focus, selective focus.

COMPOSITION VOCABULARY:
centered, rule of thirds, leading lines, foreground frame, negative space, silhouette, depth layering, subject isolation.

Choose natural, concrete lighting language supported by the actual environment and visible light sources. Do not select a lighting style from a fixed menu. Write framing, movement, lens, and composition terms in lowercase exactly as specified above.

Return JSON only in this structure. COMPACT OUTPUT CONTRACT: individual shot objects omit `shot_id` and `scene_id` (derived from parent scene and shot-array order); omit per-shot `location`, `lighting`, and `color_temperature` (derived from scene metadata); omit `speaking_characters` and `speech_text` (derived from dialogue references); omit `is_scene_boundary` (derived from scene order); omit `continuity_start_state` and `continuity_end_state` (the production continuity ledger derives these after generation); and omit the six `character_spatial_*` maps (the supplied traces consistently leave them empty). These fields are restored or derived before persistence, validation, and compilation. Do not output them.

{"scene_shots":[{"scene_id":"scene_001","scene_metadata":{"location":"the supplied scene location","time_of_day":"unspecified","weather":"unspecified","atmosphere":"grounded atmosphere","mood":"scene mood","lighting":"visible motivated light source","color_temperature":"neutral","environment_details":[],"key_props":[],"dramatic_purpose":"what this scene changes in the story"},"dialogue_assignments":{},"shots":[{"duration_seconds":5.2,"character_ids":[],"action_character_ids":[],"action":"An empty corridor holds still as light shifts across the sealed archive door.","camera_shot":"wide","camera_movement":"static","lens_and_depth_of_field":"normal lens","composition_notes":"Clear subject separation.","mood":"tense","visual_prompt":"Grounded cinematic wide view of the empty corridor, lit by the specific motivated source established in the scene; no visible characters."},{"duration_seconds":5.2,"character_ids":[],"action_character_ids":[],"action":"A loose pressure seal rests on the archive floor beside scattered manifests.","camera_shot":"medium","camera_movement":"push-in","lens_and_depth_of_field":"shallow focus","composition_notes":"Readable foreground and depth.","mood":"tense","visual_prompt":"Closer cinematic framing of the pressure seal and manifests in the same empty location and motivated light; no visible characters."},{"duration_seconds":5.2,"character_ids":[],"action_character_ids":[],"action":"The archive door settles closed as the corridor light dims.","camera_shot":"close-up","camera_movement":"static","lens_and_depth_of_field":"selective focus","composition_notes":"Isolate the meaningful detail.","mood":"uneasy","visual_prompt":"Cinematic close detail of the closed archive door in the established empty setting and motivated lighting; no visible characters."}]}]}

There must be exactly __SHOTS_PER_SCENE__ shots inside every scene_shots entry and exactly one entry for every supplied scene. Do not add prose outside JSON.
Do NOT output compiler-owned fields.
Do NOT add scenes.
Do NOT omit scenes.
Return JSON only.
"""








QUOTE_CLASSIFICATIONS = frozenset({
    "in_person_spoken",
    "remote_or_offscreen_spoken",
    "written_or_displayed",
    "remembered_or_recalled",
    "inner_monologue",
    "other",
})
SPOKEN_QUOTE_CLASSIFICATIONS = frozenset({"in_person_spoken", "remote_or_offscreen_spoken"})


class QwenDirectorPromptMixin:
    @staticmethod
    def _expand_longer(text: str) -> str:
        """Compatibility no-op; scene length is now flexible rather than sentence-count driven."""
        return str(text or "")

    def _story_text_system(
        self,
        mode: str,
    ) -> str:
        """Configured scene-length prose contract; one primary Author call and at most one hard-gate revision."""
        _txt = self._fill_story_length(self._story_text_system_raw(mode))
        return self._expand_longer(_txt)

    @staticmethod
    def _fill_story_length(text: str) -> str:
        n = int(DIRECTOR_STORY_SCENES)
        # Render the active runtime contract; keep guidance and diagnostics configuration-driven.
        per = int(STORY_WORDS_PER_SCENE)
        shot_seconds = float(H3_FRAMES_PER_SHOT) / float(H3_FPS)
        seconds = n * int(DIRECTOR_SHOTS_PER_SCENE) * shot_seconds
        line_words = max(6, int((shot_seconds - 1.0) * 2.2))
        return (
            text.replace("__N__", str(n))
            .replace("__PER__", str(per))
            .replace("__TOTAL__", str(STORY_TARGET_WORDS))
            .replace("__MINW__", str(STORY_MIN_WORDS))
            .replace("__MINUTES__", f"{seconds / 60:.1f}")
            .replace("__SHOT_SECONDS__", f"{shot_seconds:.1f}")
            .replace("__LINEW__", str(line_words))
        )

    def _story_text_system_raw(self, mode: str) -> str:
        """One-pass screenwriting contract with explicit scene depth and no token-floor dependency."""
        n = int(DIRECTOR_STORY_SCENES)
        minimum = int(STORY_MIN_WORDS)
        target = int(STORY_TARGET_WORDS)
        scene_cap = int(STORY_WRITER_WORDS_PER_SCENE)
        allocations = story_scene_word_allocations(n, target)
        allocation_min = min(allocations)
        allocation_max = max(allocations)
        scene_allocation = "; ".join(
            f"SCENE {index + 1:02d}: {words} words" for index, words in enumerate(allocations)
        )

        if mode == AI_STORY_MODE:
            source_rule = (
                "Create an original, premise-specific short film. Preserve the premise's defining facts and emotional "
                "promise. Build a causal plot rather than paraphrasing the premise or importing an unrelated template."
            )
        elif mode == EXPAND_USER_STORY_MODE:
            source_rule = (
                "Expand the supplied story into a complete short film while preserving every source character's identity, "
                "defining event, setting, chronology, twist mechanism and outcome. Follow the Architect-approved cast; "
                "do not replace the source plot or add an unrelated subplot."
            )
        else:
            source_rule = "Preserve the supplied story facts, active cast, chronology and outcome."

        return textwrap.dedent(f"""\
            You are a professional screenwriter writing finished cinematic prose in third-person past tense, not an outline.
            {source_rule}

            LENGTH IS A PRIMARY OUTPUT REQUIREMENT:
            - Write exactly {n} scene blocks and target {target} prose words overall. The {minimum}-word total is the hard
              acceptance floor, NOT the drafting target.
            - Per-scene targets (these add up to {target}): {scene_allocation}.
            - Write one paragraph per scene. Every scene must be a developed paragraph of at least 120 words; normally aim for its printed allocation
              (about {allocation_min}-{allocation_max} words across the twelve scenes, and not a flat per-scene number).
              The twelve scene allocations sum to {target} words; the {minimum}-word acceptance floor remains a rejection boundary, not a drafting target.
            - Do not finish a scene after only a setup, one discovery or a short summary. Develop its planned event through
              2-4 connected dramatic beats and about 6-9 natural sentences. Include purposeful action, a specific complication
              or resistance, and an observable change/consequence, but vary the scene's rhythm and who drives it; do not
              force every scene into the same three-step template or add an artificial decision where none belongs.
            - Keep each scene below {scene_cap} words. The cap is a ceiling, not a target. Do not add filler to reach length.
            - Keep the final six scenes as fully developed as the opening six. Scene 10 enacts the planned climax choice,
              Scene 11 shows its direct consequence, and Scene 12 completes the resolution and lasting cost.
            - Before returning, silently review all twelve blocks for scene coverage and length balance. If a block is short,
              develop its own planned action, resistance, character decision, practical detail and aftermath. Do not pad it
              with repeated atmosphere, generic emotion, recap or a new twist.

            THE VALIDATED ARCHITECT PLAN IS BINDING:
            - Preserve the approved physical cast, identities, canonical names, aliases, roles and character fates. This
              includes people, animals and physically embodied agents. Do not invent extra people or collapse distinct
              characters. Do not omit a listed character from a scene where the plan requires their visible participation.
            - Use the CANONICAL ENTITY REGISTRY as Qwen's semantic classification. Preserve its entity types and aliases.
              Do not infer an entity's type from its name. Do not turn a non-embodied system into a physical character or
              an embodied agent into a voice-only system. For uncertain entries, preserve the plan's stated facts without
              inventing an embodiment or silently deleting the entity.
            - Respect every scene's location, ON_SCREEN_PRESENT, ENTRY_PRESENT and EXIT_PRESENT. Each presence value names
              a canonical CAST member, and the CAST list binds each name to its stable character_id; use the canonical
              name in prose, never the internal ID. A scene begins with the previous scene's exit state. Show a physical
              arrival or departure when the presence fields require one.
              A remote voice, recording, written message or screen is not a physical entrance. A system may act through
              its declared interface; show a body only when the plan explicitly gives it one.
            - Track each character's knowledge, injuries, fate and location; track each important object's identity,
              custody, condition and transfer. Changes must be shown or grounded in the plan. People cannot act after death.
              If the plan contains a countdown or timestamp, preserve its exact units and arithmetic; never reset it or
              skip elapsed time without showing how it passed.
            - Follow every pair in the Architect's SETUP_PAYOFF_MAP at its exact plant and payoff scenes. The plant must
              establish the specific clue/object through an observable action. In the payoff scene explicitly refer back
              to that planted evidence and use it in a consequential action that changes the plan, options or outcome.
              Do not move, replace or invent a plant or payoff.
            - Follow each scene's Architect-authored PURPOSE as well as its EVENT. Each scene has a distinct dramatic
              job: do not merely restate the EVENT as prose, and do not use one discovery/check/approach to fill adjacent
              scenes. Dramatize the planned event with fresh physical action, resistance and a concrete changed state.
              Its EVENT must move the causal chain forward, change options, reveal relevant information, shift leverage or
              impose a cost. The next scene must enact the previous NEXT_CAUSE;
              do not repeat an obstacle or retry a completed action unless the earlier attempt visibly failed or reset.
            - Keep the protagonist's objective, opposition, climax choice and resolution consistent. Do not resolve the
              climax with an unseeded ability, object, helper or rule. Show the actual resolution and its consequences.

            PROSE AND CHARACTER:
            - Write events unfolding in a specific physical space. Make geography, blocking, objects and environmental
              details concrete and relevant to what characters do. Prefer observable behavior and consequential choices
              over explanations of emotion or generic tension statements.
            - Give recurring characters distinct wants, tactics, voices and decisions. Name a character before their first
              action or dialogue in a scene, then use their canonical name, declared alias or clear pronoun consistently.
            - Use dialogue only when it changes information, leverage, relationship or decision. Attribute it correctly;
              normally use no more than two short quoted spoken lines per scene. Do not put written text or screen contents
              in quotation marks as spoken dialogue.
            - Vary sentence structure and scene rhythm. Avoid stock sensory clichés, repeated gestures, duplicate passages,
              abstract moralizing and exposition that merely repeats visible action. Do not introduce unplanned relatives,
              organizations, projects, facilities, protocols or named entities.

            OUTPUT CONTRACT:
            Return only {n} blocks, in numeric order, each marked exactly once as [[SCENE_01]] through [[SCENE_{n:02d}]].
            Put one complete prose paragraph after each marker. Markers do not count as story words. Do not add a title,
            synopsis, cast list, word count, explanation, markdown, camera directions or postscript. End Scene {n:02d}
            with a completed, observable consequence in the story world, not a future hook.
        """).strip()

    def _structured_story_blueprint_system(self, mode: str) -> str:
        """Compact JSON-schema Architect prompt; Qwen owns all story semantics."""
        n = int(DIRECTOR_STORY_SCENES)
        if mode == AI_STORY_MODE:
            source_rule = (
                "Create an original story grounded in the premise; preserve its defining facts and emotional promise."
            )
        elif mode == EXPAND_USER_STORY_MODE:
            source_rule = (
                "Expand the supplied story while preserving every source character's identity and role, core setting, "
                "chronology, defining events, twist mechanism and outcome. The source's original cast size is not a limit: "
                "add premise-grounded people when distinct causal roles are missing and their decisions materially affect "
                "the established plot."
            )
        else:
            source_rule = "Preserve the supplied story facts, active cast, chronology and outcome; do not invent a new plot."
        if mode == EXPAND_USER_STORY_MODE:
            source_ledger_rule = (
                "\n            - `source_fact_ledger`: REQUIRED for Expand mode. Return an array of source-fact records, each with unique stable `fact_id`, "
                "category (character, relationship, setting_or_entity, chronology, decision_or_consequence, reveal_or_twist, character_outcome, must_not_contradict), "
                "certainty (`fixed` = explicit source fact that must not be contradicted; `optional` = source detail that may be developed but not contradicted; "
                "`ambiguous` = source detail that is unclear and must stay unresolved without invented certainty), concise `statement`, exact contiguous `evidence_quote` from the supplied source story, "
                "and stable `character_ids`/`entity_ids` references (empty arrays when none). Every source character, relationship, location/entity, chronology fact, decision/consequence, reveal/twist, outcome and explicit must-not-contradict detail must be represented. "
                "Python validates this ledger's shape, evidence and references only; Qwen authors every story fact."
            )
        else:
            source_ledger_rule = (
                "\n            - Do not emit `source_fact_ledger` outside Expand mode; the schema for this mode does not include it."
            )

        return textwrap.dedent(f"""\
            You are the lead story architect for MiniMax H3. Design a complete causal blueprint before prose is written.
            {source_rule}

            OUTPUT FORMAT: Return ONE minified single-line JSON object matching the schema: no indentation, newlines or whitespace outside strings, and no prose. Keep quotes concise.

            PREMISE-FIRST QUALITY:
            - Give one concrete protagonist objective, why it is urgent now, real opposition, what can be lost, and the final irreversible choice.
            - Make the premise indispensable. The protagonist's profession, skill, relationship or role and the setting's physical/social rules must materially shape actions, opposition and climax. Show a role-specific procedure, diagnosis, judgment or practical skill that changes options through consequential action, not jargon or a job title. Use weather only when it changes access, resources, communication, timing or risk. If the same plot would work unchanged with a generic protagonist in a generic location, redesign the engine.
            - Use a specific mechanism rooted in the premise. A sealed place, mystery or storm does not imply a pathogen, cure, weapon, conspiracy, secret project, AI villain, countdown or hidden relative. Add biological/world-scale danger only with source evidence or two independent early clues; keep stakes at the premise's scale. Do not invent project/protocol codenames to inflate stakes. Avoid unearned simulation/dream/memory, protagonist-was-dead, secret mentor/partner, one-last-job, chosen-one, symbolic monster or rogue sentient AI reveals; demonstrate mechanisms physically and earn them.
            - CAST DESIGN: choose cast size from the premise; a small or single-person cast is valid when strongest. Do not add people to satisfy a quota; every identity must materially affect events, opposition, choices, information or consequences. Each needs a distinct want, pressure, tactic, relationship and consequential choice, with no filler roles. Qwen selects identities, kinds and plot roles: include people, animals, embodied agents, sentient systems/AI voices or other participating identities; Python applies no name/type cast filter.
            - Each character has a Qwen-authored stable `character_id` (e.g. `char_001`) and explicit `aliases`; Python never derives aliases or matches name fragments. Presence is authored only as those IDs. `on_screen_scenes` lists exact scenes where the character is physically visible; `appearances` records every scene and explicit context (`physical`, `flashback`, `recording`, `hologram`, `memory`, `remote_voice`). A remote voice, recording, institution or non-embodied system is not physically present unless Qwen authors a visible body appearance. A non-embodied system may be in `cast` as a production identity; with no physical body, keep it out of `on_screen_scenes`/`on_screen_character_ids` and keep its actions in EVENT/dialogue. Do not let a system voice repeat generic warnings; each announcement must change information or consequences. Qwen decides body, avatar, interface or audio-only presence.
            - The protagonist drives events through consequential decisions, not arrivals, accidents, warnings or convenient failures. Keep one primary objective consistent across LOGLINE, PROTAGONIST_GOAL, CAST want, CLIMAX_CHOICE and RESOLUTION, and resolve every person/group whose safety drives the mission. Use the protagonist's profession/skill in at least two materially different decisions when the premise supports it; do not stop at a job title or generic panel check. Do not make a local hazard global without independent early evidence and a plausible causal mechanism.

            CAUSAL DESIGN:
            - Internally design 3-4 flexible dramatic movements; each changes objective, options, opposition, leverage or cost and ends with a consequence forcing the next movement. Do not output act labels.
            - Build one dramatic question and a causal chain of exactly {n} scenes. Before returning JSON, make an internal 12-row scene ladder: (a) unique dramatic job, (b) what a character actually does, (c) specific resistance, (d) new fact/resource/relationship/risk, (e) concrete result forcing the next scene. Do not output the ladder. Adjacent scenes must differ; do not split one simple task across scenes unless each stage adds a distinct obstacle, decision or irreversible change.
            - Purpose states the unique situation change, not an EVENT paraphrase. Every EVENT is a concrete, causal mini-sequence: named actor(s), purposeful action, physical/procedural resistance and observable result/cost; use 2-3 connected sentences, normally 30-45 words. NEXT_CAUSE records the changed condition acted on next. Do not repeat a completed action unless visible failure or changed conditions justify it.
            - Make escalation causal, not just louder: change a working theory with evidence, make a procedure fail with cost, force a new tactic, transfer leverage, remove an option, expose conflicting obligation, or raise final-choice cost. Vary rhythm and driver. A scene that only relocates or repeats a warning is not escalation.
            - Map major setups to exact plant/payoff scenes; payoff must reuse that detail and change the plan. Silent recurrence, repeated warnings, topic mentions or reflective/travel scenes are not plants/payoffs. CLIMAX_CHOICE must give two genuinely feasible but costly alternatives, the constraint making each costly, the deliberate choice and irreversible consequence. Do not claim one action releases and destroys the same object unless the sequence explains it; no last-minute ability, rule, helper or technology.
            - In the final three scenes, Scene {n-2:02d} EVENT should enact the selected final irreversible choice itself, not merely discover, discuss or announce it. Scene {n-1:02d} shows a distinct immediate physical consequence caused by that completed choice. Scene {n:02d} completes the resolution and lasting cost through a different completed action/outcome. Do not resolve the central question before Scene {n:02d}. Final next_cause is exactly 'none' (or 'resolved'). Match the choice to CLIMAX_CHOICE. Do not force a midpoint, death, twist, countdown, rescue or sequel hook; close the central question on screen.

            STATE / CONTINUITY:
            - JSON `opening` is the start of Scene 01 with `present_character_ids`. Later scenes start mechanically from the previous exit_location/exit_present_ids; entry state is not authored.
            - `on_screen_character_ids` is the complete list of Qwen character IDs physically visible at any point in the scene; `exit_present_ids` lists only those physically present at the end. A remote voice, recording, discussed person, screen image or off-screen communicator is not physically present. If an embodied agent is listed, EVENT must describe its visible physical manifestation. Scene presence and CAST appearances/on_screen_scenes must agree.
            - If exit_location changes, EVENT must name who moves and make the move understandable; do not require a particular verb or pattern. Finding, locating, approaching, opening or unlocking a door alone does not prove entry. If no physical move occurs, keep exit_location unchanged. A storm/object moving does not move a character.
            - Fate is authoritative and typed: `fate_status` is alive/dead/unknown/terminated/destroyed; `death_scene` is the death scene for dead/terminated/destroyed, else null. A death must occur visibly in its declared scene: include that death in the scene EVENT and on_screen_character_ids; later physical appearances are invalid, while flashback/recording/hologram/memory is valid only when explicitly listed in `appearances` with that context. A survivor causing or witnessing a death is not dead. Injuries, damage, access restrictions, depleted resources and irreversible actions persist unless EVENT shows plausible recovery, repair, replenishment or reversal. Keep countdown/timestamp/resource arithmetic consistent.

            OUTPUT CONTRACT — JSON only, exactly matching the supplied schema:
            - `cast`: identities Qwen decides need production representation: character_id, name, kind, embodiment, role, wants, pressure, voice, aliases, fate_status, death_scene, on_screen_scenes, appearances. `kind` is entity kind; `embodiment` is embodied/non_embodied/uncertain. Aliases are explicit alternate names only; never rely on first-name, surname, title or substring matching. `on_screen_scenes` must exactly match scenes where this character_id is in on_screen_character_ids; every physical scene must appear in both. `appearances` includes every physical appearance plus explicit non-physical contexts. `death_scene` is null unless fate_status is dead/terminated/destroyed. Every fate must agree with SCENES, state_events and RESOLUTION.
            - Required plot strings: logline, protagonist_goal, opposition, pressure, story_engine, reversal, climax_choice, resolution, relationships, named_entities, key_objects. Use `none` only for empty relationships/named_entities/key_objects. Every key_object must appear in a scene EVENT/state_event and affect action or state; do not infer a physical object from a pressure/resource phrase.
            - Do NOT emit `continuity_ledger`; the application derives it after decoding.{source_ledger_rule}
            - `setup_payoff_map`: each pair has unique stable `pair_id`, plant_scene, plant, payoff_scene, payoff; may be empty. Plant must be observable in its scene; payoff must reuse it in a consequential action in payoff_scene. A realization/decision pays off in the scene where reached, not later execution. Both plant and payoff wording must correspond to the referenced scene EVENT, not an adjacent/later scene. A mention, warning or repeated topic is not a payoff.
            - `protagonist`: exact canonical CAST name.
            - `entity_registry`: one record with unique stable `entity_id` for EVERY plot-relevant person, animal, embodied agent, remote system, non-present person, location, object, organization, force or consequential knowledge referenced anywhere in the plan, including places/forces such as storms/stations; do not omit plot-relevant entities. Every CAST identity must have one linked registry record whose `character_id` exactly equals its CAST `character_id`; records for entities not in CAST set `character_id` to null. Python validates this stable link and never links registry records to CAST by name or alias. Store aliases; classify from whole-story actions/relations, never from names or spelling. `location` means place/area/building/room; weather/forces like storms are `other`, not location. Do not invent objects from resource/pressure phrases. `other` is valid for clear uncommon types; `unresolved` only for genuine ambiguity. Preserve every entity, alias and state even when evidence is uncertain. Each `evidence` item is {{scene, field, quote}}: global fields `cast`, `opening`, `plot_field` use scene=0 (never an individual plot key like `reversal` as `field`); scene numbers are one-based (scene=1 is first, scene={n} is last); scene-local fields use that one-based number and field exactly one of `purpose`, `event`, `next_cause`, `entry_location`, `entry_character_ids`, `on_screen_character_ids`, `exit_location`, `exit_present_ids`, `scene_location` or `state_event`. Never use zero-based list indices. `quote` must be an exact contiguous substring from that single field/item (presence fields quote one character_id); never combine fields/items, paraphrase or cite another scene. Case/whitespace differences are immaterial; invalid evidence means unverified, not an invalid Qwen class.
            - `state_events`: every plot-critical transition; there is no fixed cap. Each has unique stable `state_event_id`, `entity_id` (registry ID), `actor_id` (CAST character_id or registry ID, or empty), scene, kind, entity, actor, from_state, to_state, cause. Preserve IDs on repair. `entity` must exactly match the canonical name/alias of `entity_id`; `actor` must exactly match `actor_id` when non-empty; never omit stable IDs. Typical kinds: object_custody, object_condition, knowledge_acquisition, character_location, character_fate, system_status, location_condition, entity_state. Use character_fate/location for physical characters, system_status for non-embodied systems, location_condition for places; otherwise entity_state or clearer kind. `scene` is where the transition occurs; for character_fate and system_status events `cause` must be copied verbatim as an exact contiguous substring of that same scene's EVENT; for other kinds give a concrete grounded cause. Cause must express the from_state→to_state change. `from_state` and `to_state` must differ and reflect the actual transition; do not emit character_fate alive→alive. Do not move an event to a discussion scene, infer room entry from a doorway, open an object early, or treat a system shutdown as death. A character death must be represented consistently in CAST, state_events and the death scene EVENT.
            - `opening`: location and present_character_ids. `scenes`: exactly {n} ordered objects with purpose, on_screen_character_ids, event, exit_location, exit_present_ids, next_cause. Keep presence/location snapshots complete. No extra properties, scenes or prose; no semicolons or pipes in strings.

            FINAL SELF-CHECK:
            1. Premise-specific skill/setting drive the solution; stakes remain earned. A sealed place, mystery or storm does not make the profession indispensable; do not invent project/protocol codenames.
            2. All {n} beats are distinct and causal; each NEXT_CAUSE leads to the next EVENT.
            3. CAST character_ids, on_screen_scenes, appearances, entity_registry, typed fate and state_events agree; a remote/non-embodied identity is never in physical presence unless Qwen gives it a visible body there; fate matches the resolution and death scene.
            4. Setup/payoff endpoints match their scenes' EVENTs; Scene {n-2:02d} enacts the final choice, Scene {n-1:02d} shows a distinct immediate physical consequence, Scene {n:02d} completes resolution. Return one minified JSON object and stop.
        """).strip()

    def _story_blueprint_system(self, mode: str, structured: bool = True) -> str:
        """The Architect always uses the compact JSON-schema prompt; the free-text prompt was retired."""
        return self._structured_story_blueprint_system(mode)

    def _story_blueprint_user(
        self,
        mode: str,
        story: str,
        source_character_names: list[str] | None = None,
    ) -> str:
        # Expand mode must preserve source facts from the complete supplied story. Do not
        # heuristically compact it before the Qwen-authored source-fact ledger is built;
        # the context preflight fails closed rather than silently dropping middle facts.
        source_text = (
            str(story or "").strip()
            if mode == EXPAND_USER_STORY_MODE
            else self._compact_story_context(story, DIRECTOR_STORY_CONTEXT_CHARS)
        )
        result = "MODE: " + str(mode) + "\n\nSOURCE STORY / PREMISE:\n" + source_text
        if mode == EXPAND_USER_STORY_MODE:
            anchors = list(dict.fromkeys(
                str(value).strip()
                for value in (source_character_names or [])
                if str(value).strip()
            ))
            if anchors:
                result += "\n\nSOURCE CHARACTER ANCHORS (preserve; not a cast limit):\n" + ", ".join(anchors)
            result += (
                "\n\nEXPAND SOURCE-FACT LEDGER REQUIREMENT: before planning scenes, extract the complete `source_fact_ledger` "
                "from the full source story above. Every fact needs a stable `fact_id`, category, certainty (`fixed`, `optional` or `ambiguous`), "
                "concise statement, an exact contiguous `evidence_quote` copied from the source story, and stable `character_ids`/`entity_ids` "
                "references using the CAST/registry IDs you author. Preserve source characters, relationships, locations/entities, chronology, "
                "decisions/consequences, reveals/twists, established character outcomes and explicit must-not-contradict details. "
                "Distinguish fixed facts from optional or ambiguous details; do not invent certainty for ambiguous material."
            )
        result += (
            f"\n\nCreate the {DIRECTOR_STORY_SCENES}-scene causal blueprint only. "
            "Priority: build a genuinely developed story, not twelve short plot summaries. Before output, privately map "
            "each scene to a distinct action, resistance, changed fact/option/cost and causal handoff. Do not spend multiple "
            "scenes on merely finding, approaching, opening or confirming the same thing. Give the protagonist's "
            "premise-specific skill real work to do, make each discovery change the plan, and make the climax mechanism "
            "and all character fates agree across CAST, scenes and state_events."
        )
        return result

    @staticmethod
    def _presence_change_directive(plan: StoryPlan) -> str:
        """List, per scene, who enters or leaves according to the plan so the Author names each movement in prose.

        Derived only from the plan's own ENTRY_PRESENT/EXIT_PRESENT fields; no story text is written here. An unshown
        departure is what later fails the Author's cast-continuity gate ('disappears ... without a clear departure').
        """
        lines: list[str] = []
        _, beats, _ = _fields_and_beats(plan)
        cast_by_id = {
            str(member.get("character_id", "") or "").strip(): str(member.get("name", "") or "").strip()
            for member in parse_cast(plan)
        }
        split = lambda text: [n.strip() for n in text.split(",") if n.strip() and n.strip().lower() != "none"]
        display = lambda values: [cast_by_id.get(value, value) for value in values]
        for number in sorted(beats):
            state = parse_scene_state(beats[number])
            if "ENTRY_PRESENT" not in state or "EXIT_PRESENT" not in state:
                continue
            before, after = split(state["ENTRY_PRESENT"]), split(state["EXIT_PRESENT"])
            left = display([n for n in before if n.casefold() not in {a.casefold() for a in after}])
            joined = display([n for n in after if n.casefold() not in {b.casefold() for b in before}])
            parts = []
            if left:
                parts.append(", ".join(left) + " leaves or dies during the scene")
            if joined:
                parts.append(", ".join(joined) + " arrives during the scene")
            if parts:
                lines.append(f"Scene {number:02d}: " + "; ".join(parts))
        if not lines:
            return ""
        return (
            "PRESENCE CHANGES TO SHOW (name the person in that scene's paragraph when they arrive, leave or die; an "
            "unshown exit fails the cast-continuity check):\n- " + "\n- ".join(lines)
        )

    def _story_text_user(
        self,
        mode: str,
        story: str,
        source_character_names: list[str] | None = None,
        story_blueprint: StoryPlan | None = None,
    ) -> str:
        """Provide source and validated plan; keep execution instructions compact and non-duplicative."""
        source_text = self._compact_story_context(story, DIRECTOR_STORY_CONTEXT_CHARS)
        result = f"MODE: {mode}\n\nSOURCE STORY / PREMISE:\n{source_text}"
        anchors = list(dict.fromkeys(
            str(value).strip() for value in (source_character_names or []) if str(value).strip()
        ))
        if mode == EXPAND_USER_STORY_MODE and anchors:
            result += "\n\nSOURCE CHARACTER ANCHORS (preserve exact identities):\n" + ", ".join(anchors)
        if mode == EXPAND_USER_STORY_MODE:
            result += (
                "\n\nSOURCE-PRESERVATION LOCK: preserve every source character, defining event, setting anchor, "
                "relationship, chronology, twist and stated outcome. Expand causes and consequences around those facts; "
                "do not replace the original story or add an unrelated subplot."
            )
        if story_blueprint is not None:
            result += (
                "\n\nVALIDATED PLOT ARCHITECTURE (binding for cast, entity types, relationships, scene events, "
                "locations, state transitions, setup/payoff, climax and resolution):\n"
                + story_blueprint.render(include_entity_diagnostics=False).strip()
                + "\n\nEXECUTION RULES: dramatize each scene's declared EVENT and PURPOSE as new action. Preserve the "
                "approved canonical identities, entity types, aliases, scene locations, physical-presence states, "
                "character knowledge/fates and key-object custody/condition. Show every required arrival, exit, "
                "acquisition, transfer, use, damage or loss. Do not add an unlisted person, relationship, named project, "
                "facility or new rule that solves the climax. Follow each NEXT_CAUSE with a concrete handoff in the next scene. "
                "Make each scene causally distinct; do not force repeated attempts at the same target unless the previous "
                "attempt visibly failed or changed the conditions. Finish the entire Scene 12 resolution, including its "
                "observable consequence and lasting cost; do not leave the central outcome as a future hook."
            )
            presence_changes = self._presence_change_directive(story_blueprint)
            if presence_changes:
                result += "\n\nREQUIRED PRESENCE CHANGES (show only the changes listed):\n" + presence_changes
        writer_total = int(STORY_TARGET_WORDS)
        per_scene = int(STORY_WORDS_PER_SCENE)
        scene_cap = int(STORY_WRITER_WORDS_PER_SCENE)
        allocations = story_scene_word_allocations(int(DIRECTOR_STORY_SCENES), writer_total)
        allocation_text = "; ".join(
            f"Scene {index + 1:02d}: {words} words" for index, words in enumerate(allocations)
        )
        result += (
            f"\n\nFIRST-DRAFT LENGTH AND SCENE-DEPTH CONTRACT: write exactly {DIRECTOR_STORY_SCENES} scene blocks. "
            f"The first complete draft itself must target {writer_total} prose words; do not rely on a later revision "
            f"to reach the target. These allocations mirror the system prompt and sum exactly {writer_total}: {allocation_text}. "
            f"The {STORY_MIN_WORDS}-word acceptance floor is a rejection boundary, not a drafting target; "
            "do not use the acceptance floor as the target. "
            "Write every scene as a developed single paragraph of at least 120 words and aim for that scene's printed "
            f"allocation. Keep every scene below {scene_cap} words. A scene must not be a summary or a restatement of its "
            "Architect EVENT: dramatize the planned action through distinct physical beats, specific resistance, evidence, "
            "character interaction and a consequential change. Vary the scene shape; do not make every paragraph follow "
            "the same formula. Give the final six scenes the same depth as the opening six. Do not compress the climax, "
            "consequence or resolution into short summaries. If a scene is short, deepen only its planned event with "
            "specific action and aftermath—not filler, repeated atmosphere, a duplicate discovery or a new subplot. "
            "Before returning, silently check all twelve scene lengths against the allocations and bring short scenes up "
            "to target by developing their own causal action. Return only the exact scene markers and prose."
        )
        return result

    def _sampling_for_mode(
        self,
        mode: str,
    ) -> tuple[float, float]:
        if mode in {AI_STORY_MODE, EXPAND_USER_STORY_MODE}:
            # The prose author runs non-thinking after the bounded thinking architect pass.
            return (
                float(DIRECTOR_STORY_WRITER_TEMPERATURE),
                float(DIRECTOR_STORY_WRITER_TOP_P),
            )
        if mode == PRESERVE_USER_STORY_MODE:
            return (0.10, 0.80)
        return (DIRECTOR_TEMPERATURE, DIRECTOR_TOP_P)

    def _shot_sampling(
        self,
    ) -> tuple[float, float]:
        """Return the shot-batch sampler configured in runtime_versions.yaml."""
        return (
            float(DIRECTOR_SHOT_TEMPERATURE),
            float(DIRECTOR_SHOT_TOP_P),
        )

    @staticmethod
    def _character_extraction_json_schema() -> dict:
        """Let Qwen return its complete cast, including an empty cast when appropriate."""
        return QwenDirectorPromptMixin._character_extraction_json_schema_base()

    @staticmethod
    def _character_extraction_json_schema_base() -> dict:
        """Let Qwen return the complete cast without per-name or cast-count rules.

        Qwen owns semantic membership and identity typing. The schema keeps only
        the structural shape (arrays/objects and required keys); it does not cap
        cast size, alias count, quote count, or identity/entity vocabularies.
        """
        return {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "character_id": {"type": "string", "minLength": 1},
                            "name": {"type": "string", "minLength": 1},
                            "entity_type": {"type": "string"},
                            "is_character": {"type": "boolean"},
                            "aliases": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "identity_type": {"type": "string"},
                            "relationship_to": {"type": "string"},
                            "relationship": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["character_id", "name", "entity_type", "is_character", "identity_type"],
                        "additionalProperties": False,
                    },
                },
                "quote_classifications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "quote_id": {"type": "integer", "minimum": 1},
                            "classification": {
                                "type": "string",
                                "enum": [
                                    "in_person_spoken",
                                    "remote_or_offscreen_spoken",
                                    "written_or_displayed",
                                    "remembered_or_recalled",
                                    "inner_monologue",
                                    "other",
                                ],
                            },
                            "speaker": {"type": "string"},
                            "speaker_id": {"type": "string", "minLength": 1},
                        },
                        "required": ["quote_id", "classification", "speaker", "speaker_id"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["candidates", "quote_classifications"],
            "additionalProperties": False,
        }

    @staticmethod
    def _source_quote_inventory(story: str) -> list[dict]:
        """Enumerate source dialogue spans once, preserving exact text and offsets.

        Includes quote-delimited spans plus screenplay-style speaker labels and
        em-dash dialogue lines so unquoted dialogue is not invisible to Qwen.
        """
        text = str(story or "")
        reserved_labels = {
            "scene", "location", "time", "int", "ext", "note", "cut to", "fade in", "fade out",
            "chapter", "part", "act", "date", "day", "night", "morning", "evening",
        }
        spans: list[tuple[int, int, str]] = []
        for span in find_quote_spans(text):
            value = span["content"]
            if value.strip():
                spans.append((span["full_start"], span["full_end"], value))
        for span in find_screenplay_label_spans(text, allow_brackets=True, colon_only=True):
            label = collapse_ws(span["label"])
            value = span["content"].strip()
            if label.casefold() in reserved_labels or not value:
                continue
            spans.append((span["full_start"], span["full_end"], value))
        for span in find_screenplay_label_spans(text, dash_only=True):
            value = span["content"].strip()
            if value:
                spans.append((span["full_start"], span["full_end"], value))
        spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        result = []
        occupied_end = -1
        quote_id = 0
        for start, end, value in spans:
            if start < occupied_end:
                continue
            occupied_end = end
            quote_id += 1
            context_start = max(0, start - 90)
            context_end = min(len(text), end + 90)
            result.append({
                "quote_id": quote_id,
                "text": value,
                "context": collapse_ws(text[context_start:context_end]),
                "start": start,
                "end": end,
            })
        return result

    @staticmethod
    def _semantic_extraction_evidence(story: str, quote_inventory: list[dict]) -> dict:
        """Build evidence without silently dropping or capping source spans.

        Exact quote text and stable IDs are always retained. When the inventory is
        very large, redundant context is omitted before any dialogue span is lost;
        there is no hard capacity exception.
        """
        quotes = [
            {"quote_id": int(item["quote_id"]), "text": str(item["text"]), "context": str(item["context"])}
            for item in quote_inventory
        ]
        quote_json = json.dumps(quotes, ensure_ascii=False, separators=(",", ":"))
        if len(quote_json) > 14000:
            # Exact quote text and stable IDs take precedence over redundant context.
            quotes = [{"quote_id": int(item["quote_id"]), "text": str(item["text"])} for item in quote_inventory]
            quote_json = json.dumps(quotes, ensure_ascii=False, separators=(",", ":"))
        story_budget = max(2500, 11500 - min(len(quote_json), 8000))
        story_evidence = QwenDirectorPromptMixin._compact_story_context(story, story_budget)
        return {
            "story_evidence": story_evidence,
            "quotes": quotes,
        }

    def extract_character_entities(
        self,
        story: str,
        deterministic_candidates: list[str] | None = None,
    ) -> dict:
        """Use the loaded Qwen model as the semantic character authority.

        Qwen reads the completed story and returns the production character roster.
        The planner does only bounded validation/canonicalization afterward; it does
        not discover or invent additional characters from regex/prose heuristics.
        """
        story = str(story or "").strip()
        if not story:
            return {"candidates": [], "spoken_dialogue": []}

        self._character_semantic_calls += 1
        if self._character_semantic_calls > 1:
            raise RuntimeError("Character semantic Qwen call budget exceeded (max 1).")

        # Keep deterministic_candidates for caller compatibility only. The payload supplies
        # bounded story evidence and a numbered quote inventory, not a Python-authored name
        # index; no hint can add a character to Qwen's result.
        _ = deterministic_candidates
        system_prompt = textwrap.dedent("""
    You are Qwen's character and dialogue extractor for a film-production planner. Return JSON only.

    Read all supplied `story_evidence` and inspect every item in the numbered `quotes` inventory. The evidence text may be compacted for a long source, but the quote inventory retains every source dialogue span, including quote-delimited speech, screenplay speaker labels, and em-dash dialogue; use its local context for speaker attribution and speech-vs-writing decisions. Determine the production cast from the story evidence itself. Qwen owns semantic membership: include every person, animal, embodied agent, sentient system/AI voice, or other identity that materially participates in the story and needs production representation. A remote or non-embodied voice may be a candidate when Qwen judges it a production identity; it may also be represented only in dialogue if it has no visual identity. `candidates` may be empty when the story has no such identities. There is no numeric quota and no Python-side type or name filter.

    Review the beginning, middle and ending evidence for distinct identities and merge aliases for the same identity. Do not add identities merely because a planning outline suggested them. Qwen alone decides which names are people or systems, how aliases resolve, and who belongs in `candidates`. The `candidates` array is the final cast decision; no downstream step will add names from a planned cast or dialogue speakers.

    Author a stable `character_id` for every accepted candidate (for example `char_001`) and preserve it for the same identity. Use grounded canonical names and aliases from the story; aliases are explicit alternate names only. Never invent names, relationships, or identities. Read the complete story evidence and quote inventory yourself; no source name index is supplied.

    The payload includes a numbered `quotes` inventory. Return exactly one `quote_classifications` item for EVERY supplied `quote_id`, with the same ID, one classification, a speaker, and a stable `speaker_id`. For a CAST speaker, `speaker_id` must exactly equal that candidate's `character_id`; for a remote-only, system, or other non-CAST voice, author a stable `speaker_id` (for example `voice_001` or a registry entity_id) and reuse the same ID for every line spoken by that identity. Never leave `speaker_id` empty and never substitute the display name for the ID. Use `in_person_spoken` for direct speech from a speaker physically present in the current scene; use `remote_or_offscreen_spoken` for an explicitly attributed, live, diegetic voice over radio/intercom/phone/terminal/loudspeaker or another in-world channel when the source remains off-screen; use `written_or_displayed` for notes, journals, signs, screens, labels, messages or documents; use `remembered_or_recalled` for remembered or archival speech; use `inner_monologue` for thoughts; and `other` when no listed category applies. Do not promote narration, generic voice-over, written text, or a recording merely being read to spoken dialogue. For both spoken classifications, provide the speaker exactly as the source grounds it. The speaker may be a cast member, a remote-only identity, or a system voice; do not silently reassign the line to a different character. Resolve consecutive dialogue turns from grammar: when a quote is followed by an attribution such as “she shouted” and the next quote follows without a new named-speaker attribution, carry the same speaker forward unless source text clearly signals a speaker change. Do not reassign a continuing multi-quote turn merely because another character is mentioned or reacts between lines. A remote speaker is audible but is not thereby a visible shot character. Do not return quote text: the application restores it exactly from the source.

    The quote inventory is an exhaustive coverage checklist. Do not omit, duplicate, or invent quote IDs. If unsure whether a quote is speech, classify it explicitly rather than omitting it. Return compact JSON on one line: no indentation, pretty-printing, or optional whitespace between JSON fields. Return exactly `candidates` and `quote_classifications`, with no prose outside JSON.
    """).strip()

        quote_inventory = self._source_quote_inventory(story)
        evidence_payload = self._semantic_extraction_evidence(story, quote_inventory)
        user_payload = json.dumps(evidence_payload, ensure_ascii=False, separators=(",", ":"))
        extraction_schema = self._character_extraction_json_schema()

        result = self._chat_json(
            system_prompt,
            user_payload,
            minimum_completion=96,
            temperature=0.05,
            top_p=0.70,
            call_name="character_entity_extraction",
            max_completion=max(2048, 900 + 7 * len(quote_inventory)),
            json_mode=True,
            disable_thinking=True,
            response_schema=extraction_schema,
            seed=(
                self._stage_seed(getattr(self, "_story_mode", AI_STORY_MODE), "character_extraction")
                if callable(getattr(self, "_stage_seed", None)) else None
            ),
        )
        if not isinstance(result, dict):
            result = {"candidates": [], "spoken_dialogue": []}
        # Never supplement candidates from hints, the planning outline, or dialogue
        # speaker names. Qwen's `candidates` response remains the cast authority.
        raw_candidates = [
            item for item in (result.get("candidates") or []) if isinstance(item, dict)
        ]
        # Qwen's is_character flag is the membership decision. Preserve every
        # candidate Qwen accepted, including systems, voices, animals and other
        # non-human identities; Python does no name/type blacklist filtering.
        accepted_candidates = [
            dict(item) for item in raw_candidates
            if item.get("is_character", False) is True
            and str(item.get("name", "") or "").strip()
        ]
        def resolve_roster_speaker(surface: str) -> str | None:
            item = EntityResolver.resolve_character_item(surface, accepted_candidates)
            if not isinstance(item, dict):
                return None
            return str(item.get("name", "") or "").strip() or None

        def bind_stable_speaker(surface: str, declared_speaker_id: str) -> tuple[str, str] | None:
            """Return (canonical display, stable speaker_id) or None when invalid.

            CAST speakers must provide the exact Qwen candidate character_id. A non-CAST
            remote/system voice keeps its Qwen-authored stable speaker_id verbatim.
            """
            speaker = str(surface or "").strip()
            speaker_id = str(declared_speaker_id or "").strip()
            if not speaker or not speaker_id:
                return None
            item = EntityResolver.resolve_character_item(speaker, accepted_candidates)
            if isinstance(item, dict):
                candidate_id = str(item.get("character_id", "") or "").strip()
                if not candidate_id or speaker_id != candidate_id:
                    return None
                return str(item.get("name", "") or "").strip() or speaker, candidate_id
            return speaker, speaker_id

        quote_by_id = {int(item["quote_id"]): item for item in quote_inventory}

        def _parse_quote_classifications(raw, *, context: str) -> dict[int, dict]:
            if not isinstance(raw, list):
                raise RuntimeError(f"{context}: quote_classifications must be a JSON list.")
            parsed: dict[int, dict] = {}
            for index, item in enumerate(raw, 1):
                if not isinstance(item, dict):
                    raise RuntimeError(f"{context}: quote_classifications[{index}] is not an object.")
                raw_quote_id = item.get("quote_id")
                if isinstance(raw_quote_id, bool):
                    raise RuntimeError(f"{context}: quote_classifications[{index}] has invalid quote_id.")
                try:
                    quote_id = int(raw_quote_id)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"{context}: quote_classifications[{index}] has invalid quote_id {raw_quote_id!r}."
                    ) from exc
                if quote_id not in quote_by_id:
                    raise RuntimeError(
                        f"{context}: quote_classifications contains unknown quote_id {quote_id!r}."
                    )
                if quote_id in parsed:
                    raise RuntimeError(
                        f"{context}: quote_classifications contains duplicate quote_id {quote_id!r}."
                    )
                classification = str(item.get("classification", "") or "").strip().lower()
                speaker = str(item.get("speaker", "") or "").strip()
                speaker_id = str(item.get("speaker_id", "") or "").strip()
                if classification not in QUOTE_CLASSIFICATIONS:
                    raise RuntimeError(
                        f"{context}: quote_classifications for quote_id {quote_id!r} has unsupported "
                        f"classification {classification!r}; expected one of {sorted(QUOTE_CLASSIFICATIONS)}."
                    )
                if not speaker or not speaker_id:
                    raise RuntimeError(
                        f"{context}: quote_classifications for quote_id {quote_id!r} must include "
                        "classification, speaker, and stable speaker_id."
                    )
                parsed[quote_id] = dict(item)
            return parsed

        raw_classifications = result.get("quote_classifications")
        parsed_classifications: dict[int, dict] = {}
        if quote_by_id:
            if raw_classifications is None:
                # Missing entire classification list is incomplete coverage; handled by
                # the single bounded correction request below.
                parsed_classifications = {}
            else:
                parsed_classifications = _parse_quote_classifications(
                    raw_classifications, context="Character extraction",
                )
        elif raw_classifications is not None:
            parsed_classifications = _parse_quote_classifications(
                raw_classifications, context="Character extraction",
            )

        missing_quote_ids = sorted(set(quote_by_id) - set(parsed_classifications))
        if missing_quote_ids:
            correction_payload = {
                "accepted_candidates": accepted_candidates,
                "missing_quote_ids": missing_quote_ids,
                "missing_quotes": [quote_by_id[quote_id] for quote_id in missing_quote_ids],
                "already_classified_quote_ids": sorted(parsed_classifications),
            }
            correction_system_prompt = (
                "You are Qwen's quote-classification completion editor for a film-production planner. "
                "The initial extraction omitted required quote IDs. Classify ONLY the supplied missing "
                "quote IDs, exactly once each, with classification, speaker, and stable speaker_id. "
                "For CAST speakers speaker_id must equal that candidate's character_id; for remote-only, "
                "system, or other non-CAST voices preserve a stable Qwen-authored speaker_id. "
                "Do not classify other quote IDs, duplicate an ID, invent an ID, or return prose. "
                "Return compact JSON containing only quote_classifications."
            )
            correction_schema_base = self._character_extraction_json_schema()
            correction_schema = {
                "type": "object",
                "properties": {
                    "quote_classifications": correction_schema_base["properties"]["quote_classifications"],
                },
                "required": ["quote_classifications"],
                "additionalProperties": False,
            }
            correction = self._chat_json(
                correction_system_prompt,
                json.dumps(correction_payload, ensure_ascii=False, separators=(",", ":")),
                minimum_completion=96,
                temperature=0.05,
                top_p=0.70,
                call_name="character_quote_classification_correction",
                max_completion=max(512, 300 + 180 * len(missing_quote_ids)),
                json_mode=True,
                disable_thinking=True,
                response_schema=correction_schema,
                seed=(
                    self._stage_seed(getattr(self, "_story_mode", AI_STORY_MODE), "character_quote_classification_correction")
                    if callable(getattr(self, "_stage_seed", None)) else None
                ),
            )
            if not isinstance(correction, dict):
                raise RuntimeError("Character extraction quote-classification correction returned no JSON object.")
            corrected = _parse_quote_classifications(
                correction.get("quote_classifications"),
                context="Character extraction quote-classification correction",
            )
            if set(corrected) == set(missing_quote_ids):
                parsed_classifications.update(corrected)
            elif set(corrected) == set(quote_by_id):
                parsed_classifications = corrected
            else:
                raise RuntimeError(
                    "Character extraction quote-classification correction must cover exactly the missing "
                    f"quote IDs {missing_quote_ids}; got {sorted(corrected)}."
                )
            remaining_missing = sorted(set(quote_by_id) - set(parsed_classifications))
            if remaining_missing:
                raise RuntimeError(
                    "Character extraction quote classification remained incomplete after one bounded "
                    f"correction; missing quote IDs {remaining_missing}."
                )

        normalized_dialogue = []
        for quote_id in sorted(quote_by_id):
            item = parsed_classifications[quote_id]
            classification = str(item.get("classification", "other") or "other").strip().lower()
            if classification not in QUOTE_CLASSIFICATIONS:
                raise RuntimeError(
                    f"Character extraction quote_id {quote_id!r} has unsupported classification {classification!r}."
                )
            if classification in SPOKEN_QUOTE_CLASSIFICATIONS:
                delivery = "remote" if classification == "remote_or_offscreen_spoken" else "in_person"
            else:
                continue
            source_quote = quote_by_id[quote_id]
            bound = bind_stable_speaker(
                str(item.get("speaker", "") or "").strip(),
                str(item.get("speaker_id", "") or "").strip(),
            )
            if bound is None:
                raise RuntimeError(
                    f"Character extraction quote_id {quote_id!r} has an invalid speaker/speaker_id binding "
                    f"({item.get('speaker')!r}, {item.get('speaker_id')!r})."
                )
            speaker, speaker_id = bound
            normalized_dialogue.append({
                "text": str(source_quote["text"]),
                "speaker": speaker,
                "speaker_id": speaker_id,
                "quote_id": quote_id,
                "delivery": delivery,
                **({"source_start": int(source_quote["start"]), "source_end": int(source_quote["end"])}
                   if str(source_quote.get("start", "")).lstrip("-").isdigit()
                   and str(source_quote.get("end", "")).lstrip("-").isdigit() else {}),
            })

        complete_classifications = [
            dict(parsed_classifications[quote_id]) for quote_id in sorted(parsed_classifications)
        ]
        result = {
            "candidates": accepted_candidates,
            "spoken_dialogue": normalized_dialogue,
            "quote_classifications": complete_classifications,
        }
        remote_only_speakers = sorted({
            str(item.get("speaker", "") or "").strip()
            for item in normalized_dialogue
            if str(item.get("speaker", "") or "").strip()
            and not resolve_roster_speaker(str(item.get("speaker", "") or "").strip())
            and str(item.get("delivery", "in_person")).strip().lower() == "remote"
        })
        if remote_only_speakers:
            print(
                "[DIRECTOR] retained Qwen-attributed remote dialogue source(s) outside the "
                "canonical visual cast: " + repr(remote_only_speakers),
                flush=True,
            )
        print(
            f"[DIRECTOR] Qwen cast candidates={len(result['candidates'])} "
            f"dialogue_events={len(result['spoken_dialogue'])}",
            flush=True,
        )

        # Raw character-extractor payloads are intentionally hidden from normal production logs.
        # Use an explicit TRACE value only when low-level debugging is actually requested.
        if os.getenv("H3_DEBUG_CHARACTERS", "0").strip().lower() == "trace":
            print("\n[CHARACTER QWEN RAW RESULT]")
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

        self._semantic_spoken_dialogue = [
            {
                "text": str(item.get("text", "") or "").strip(),
                "speaker": str(item.get("speaker", "") or "").strip(),
                **({"speaker_id": str(item.get("speaker_id", "")).strip()} if str(item.get("speaker_id", "")).strip() else {}),
                **({"delivery": str(item.get("delivery", "")).strip()}
                   if str(item.get("delivery", "")).strip() else {}),
                **({"quote_id": int(item["quote_id"])} if str(item.get("quote_id", "")).isdigit() else {}),
                **({"source_start": int(item["source_start"])} if str(item.get("source_start", "")).lstrip("-").isdigit() else {}),
                **({"source_end": int(item["source_end"])} if str(item.get("source_end", "")).lstrip("-").isdigit() else {}),
            }
            for item in (result.get("spoken_dialogue", []) or [])
            if isinstance(item, dict)
            and str(item.get("text", "") or "").strip()
            and str(item.get("speaker", "") or "").strip()
            and str(item.get("speaker_id", "") or "").strip()
        ]

        self._semantic_spoken_dialogue = self._anchor_semantic_dialogue_to_story(
            story,
            self._semantic_spoken_dialogue,
        )
        if isinstance(result, dict):
            # The verified spoken dialogue is the anchored set only; unmatched
            # semantics are rejected from production results as well as state.
            result["spoken_dialogue"] = [dict(item) for item in self._semantic_spoken_dialogue]

        return result

    def _anchor_semantic_dialogue_to_story(
        self,
        story: str,
        items: list[dict],
    ) -> list[dict]:
        """Keep only dialogue that has a verified exact source anchor.

        Items restored from a numbered quote inventory are anchored by construction.
        Text-only items must match an exact source quote/span. Unanchored items are
        rejected from verified production (never retained as ordinary warnings).
        """
        text = str(story or "")
        anchors: set[str] = set()
        for span in find_quote_spans(text):
            key = self._dialogue_anchor_key(span["content"])
            if key:
                anchors.add(key)
        for span in find_screenplay_label_spans(text):
            display = self._normalize_dialogue_text(span["content"], keep_case=True).rstrip(",;: ").strip()
            key = self._dialogue_anchor_key(display)
            if key:
                anchors.add(key)
        retained: list[dict] = []
        rejected: list[dict] = []
        for item in (items or []):
            if not isinstance(item, dict):
                continue
            key = self._dialogue_anchor_key(str(item.get("text", "") or ""))
            speaker_id = str(item.get("speaker_id", "") or "").strip()
            if key and speaker_id and key in anchors:
                retained.append(item)
                continue
            rejected.append(item)
        if rejected:
            warnings = list(getattr(self, "_last_story_quality_warnings", []) or [])
            warnings.append(
                f"{len(rejected)} semantic dialogue item(s) rejected: exact source span could not be verified"
            )
            self._last_story_quality_warnings = list(dict.fromkeys(warnings))
            recorder = getattr(self, "_record_recovery", None)
            if callable(recorder):
                recorder(
                    "unanchored_semantic_dialogue_rejected",
                    f"count={len(rejected)}; unverified dialogue excluded from production",
                )
            print(
                f"[DIRECTOR] dialogue anchor rejection: {len(rejected)} item(s) had no verified exact source span; rejected",
                flush=True,
            )
        return retained

    @staticmethod
    def _assign_source_dialogue_ids(scene_payloads: list[dict]) -> None:
        """Assign stable scene-scoped IDs to authoritative dialogue spans."""
        for scene in scene_payloads or []:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "") or "").strip() or "scene"
            entries = scene.get("source_dialogue", [])
            if not isinstance(entries, list):
                scene["source_dialogue"] = []
                continue
            clean_entries = []
            for index, entry in enumerate(entries, start=1):
                if not isinstance(entry, dict):
                    continue
                speaker = str(entry.get("speaker", "") or "").strip()
                speaker_id = str(entry.get("speaker_id", "") or "").strip()
                text = str(entry.get("text", "") or "").strip()
                if not speaker or not text:
                    continue
                if not speaker_id:
                    raise RuntimeError(
                        f"Source dialogue entry {index} in scene {scene_id!r} is missing its stable Qwen speaker_id."
                    )
                clean = dict(entry)
                clean["dialogue_id"] = f"{scene_id}_d{index:03d}"
                clean["speaker"] = speaker
                clean["speaker_id"] = speaker_id
                clean["text"] = text
                clean_entries.append(clean)
            scene["source_dialogue"] = clean_entries

    def _shot_json_schema(
        self,
        min_items: int | None = None,
        max_items: int | None = None,
    ) -> dict:
        if min_items is None:
            min_items = self.SHOTS_PER_SCENE
        if max_items is None:
            max_items = self.SHOTS_PER_SCENE
        shot_properties = {
            "shot_id": {"type": "string"},
            "scene_id": {"type": "string"},
            "duration_seconds": {"type": "number"},
            "character_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "action_character_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "location": {"type": "string", "minLength": 1},
            "action": {"type": "string"},
            "camera_shot": {"type": "string", "enum": list(CAMERA_SHOT_OPTIONS), "maxLength": 24},
            "camera_movement": {"type": "string", "enum": list(CAMERA_MOVEMENT_OPTIONS), "maxLength": 12},
            "lens_and_depth_of_field": {"type": "string"},
            "composition_notes": {"type": "string"},
            "lighting": {"type": "string"},
            "color_temperature": {"type": "string"},
            "mood": {"type": "string"},
            "visual_prompt": {"type": "string"},
            "speaking_characters": {
                "type": "array",
                "items": {"type": "string"},
            },
            "speech_text": {"type": "string"},
            "dialogue_events": {
                "type": "array",
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "properties": {
                        "speaker": {"type": "string"},
                        "text": {"type": "string"},
                        "continues_from_previous_shot": {"type": "boolean"},
                        "continues_to_next_shot": {"type": "boolean"},
                    },
                    "required": [
                        "speaker",
                        "text",
                        "continues_from_previous_shot",
                        "continues_to_next_shot",
                    ],
                    "additionalProperties": False,
                },
            },
            "continuity_start_state": {
                "type": "object",
                "properties": {
                    "character_ids": {"type": "array", "items": {"type": "string"}},
                    "location": {"type": "string"},
                    "lighting": {"type": "string"},
                    "environment": {"type": "string"},
                    "props": {"type": "array", "items": {"type": "string"}},
                    "camera_side": {"type": "string"},
                    "state_description": {"type": "string"},
                    "environment_state_description": {"type": "string"},
                },
                "additionalProperties": False,
            },
            "continuity_end_state": {
                "type": "object",
                "properties": {
                    "character_ids": {"type": "array", "items": {"type": "string"}},
                    "location": {"type": "string"},
                    "lighting": {"type": "string"},
                    "environment": {"type": "string"},
                    "props": {"type": "array", "items": {"type": "string"}},
                    "camera_side": {"type": "string"},
                    "state_description": {"type": "string"},
                    "environment_state_description": {"type": "string"},
                },
                "additionalProperties": False,
            },
            "is_scene_boundary": {"type": "boolean"},
            "character_spatial_bboxes": {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
            "character_spatial_regions": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
            "character_spatial_bboxes_start": {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
            "character_spatial_bboxes_end": {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
            "character_spatial_regions_start": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
            "character_spatial_regions_end": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
        }
        required = list(shot_properties.keys())
        return {
            "type": "object",
            "properties": {
                "shots": {
                    "type": "array",
                    "minItems": min_items,
                    "maxItems": max_items,
                    "items": {
                        "type": "object",
                        "properties": shot_properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["shots"],
            "additionalProperties": False,
        }

    def _shot_batch_json_schema(
        self,
        scene_count: int = 2,
        dialogue_ids: list[str] | None = None,
        dialogue_ids_by_scene: dict[str, list[str]] | None = None,
    ) -> dict:
        """Base schema plus hard length bounds, so a repetition loop inside a free-text field
        cannot run to the token cap (observed: 5400 tokens, finish_reason=length, run aborted).
        Limits are >= 1.7x the longest value seen in real traces; the sanitizer trims prompts to 40 words anyway."""
        schema = self._shot_batch_json_schema_base(
            scene_count=scene_count,
            dialogue_ids=dialogue_ids,
            dialogue_ids_by_scene=dialogue_ids_by_scene,
        )
        meta_limits = {"location": 120, "time_of_day": 40, "weather": 40, "atmosphere": 80,
                       "mood": 40, "lighting": 160, "color_temperature": 40}
        shot_limits = {"action": 260, "lens_and_depth_of_field": 60, "composition_notes": 200,
                       "mood": 40, "visual_prompt": 320}
        item = schema["properties"]["scene_shots"]["items"]
        for branch in (item.get("oneOf") or [item]):
            props = branch["properties"]
            meta = props["scene_metadata"]["properties"]
            for key, limit in meta_limits.items():
                if key in meta and meta[key].get("type") == "string":
                    meta[key].setdefault("maxLength", limit)
            for key, limit in (("environment_details", 80), ("key_props", 60)):
                if key in meta and isinstance(meta[key].get("items"), dict):
                    meta[key]["items"].setdefault("maxLength", limit)
            shot = props["shots"]["items"]["properties"]
            for key, limit in shot_limits.items():
                if key in shot and shot[key].get("type") == "string":
                    shot[key].setdefault("maxLength", limit)
            if "character_ids" in shot:
                shot["character_ids"].setdefault("maxItems", 6)
                if isinstance(shot["character_ids"].get("items"), dict):
                    shot["character_ids"]["items"].setdefault("maxLength", 96)
        return schema

    def _shot_batch_json_schema_base(
        self,
        scene_count: int = 2,
        dialogue_ids: list[str] | None = None,
        dialogue_ids_by_scene: dict[str, list[str]] | None = None,
    ) -> dict:
        shot_schema = deepcopy(self._shot_json_schema(
            self.SHOTS_PER_SCENE,
            self.SHOTS_PER_SCENE,
        )["properties"]["shots"]["items"])
        # Keep production's full shot schema intact, but omit fields that are
        # exact derivations or consistently empty in the October 20 traces.
        # The sanitizer restores these keys before persistence/compilation.
        derived_shot_fields = {
            "shot_id", "scene_id", "location", "lighting", "color_temperature",
            "speaking_characters", "speech_text", "is_scene_boundary",
            # Continuity maps are deterministic ledger outputs, not creative fields.
            # Returning two empty objects for every shot wastes output tokens and
            # risks letting Qwen's invented state override the chain-of-shots ledger.
            "continuity_start_state", "continuity_end_state",
            "character_spatial_bboxes", "character_spatial_regions",
            "character_spatial_bboxes_start", "character_spatial_bboxes_end",
            "character_spatial_regions_start", "character_spatial_regions_end",
        }
        for field in derived_shot_fields:
            shot_schema["properties"].pop(field, None)
        shot_schema["required"] = [
            field for field in shot_schema.get("required", [])
            if field not in derived_shot_fields
        ]
        # Dialogue text and speaker are already present in the per-scene source
        # whitelist. Ask the model to select a source ID rather than regenerate the
        # same words; exact text/speaker are restored from the whitelist afterwards.
        dialogue_reference_property = {"type": "string"}
        valid_dialogue_ids = sorted({str(value).strip() for value in (dialogue_ids or []) if str(value).strip()})
        if valid_dialogue_ids:
            dialogue_reference_property["enum"] = valid_dialogue_ids
        shot_schema["properties"]["dialogue_events"] = {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {"source_dialogue_id": dialogue_reference_property},
                "required": ["source_dialogue_id"],
                "additionalProperties": False,
            },
        }
        if dialogue_ids_by_scene is not None:
            # The live batch path represents dialogue as one keyed scene-level assignment map.
            # A source ID can then occur only once in JSON; unlike shot-level arrays this schema
            # structurally prevents one line from being copied to several shots.
            shot_schema["properties"].pop("dialogue_events", None)
            shot_schema["required"] = [
                field for field in shot_schema.get("required", [])
                if field != "dialogue_events"
            ]

        scene_metadata_schema = {
            "type": "object",
            "properties": {
                "location": {"type": "string", "minLength": 1},
                "time_of_day": {"type": "string"},
                "weather": {"type": "string"},
                "atmosphere": {"type": "string"},
                "mood": {"type": "string"},
                "lighting": {"type": "string", "minLength": 1},
                "color_temperature": {"type": "string"},
                "environment_details": {
                    "type": "array", "maxItems": 4,
                    "items": {"type": "string"},
                },
                "key_props": {
                    "type": "array", "maxItems": 6,
                    "items": {"type": "string"},
                },
                "dramatic_purpose": {"type": "string", "minLength": 1, "maxLength": 180},
            },
            "required": [
                "location", "time_of_day", "weather", "atmosphere",
                "mood", "lighting", "color_temperature",
                "environment_details", "key_props", "dramatic_purpose",
            ],
            "additionalProperties": False,
        }
        scene_item_properties = {
            "scene_id": {"type": "string"},
            "scene_metadata": scene_metadata_schema,
            "shots": {
                "type": "array",
                "minItems": self.SHOTS_PER_SCENE,
                "maxItems": self.SHOTS_PER_SCENE,
                "items": shot_schema,
            },
        }
        scene_item_required = ["scene_id", "scene_metadata", "shots"]

        if dialogue_ids_by_scene is not None:
            variants = []
            normalized_scene_ids = {}
            for raw_scene_id, raw_ids in dialogue_ids_by_scene.items():
                scene_id = str(raw_scene_id or "").strip()
                if not scene_id or scene_id in normalized_scene_ids:
                    raise ValueError("Scene-local dialogue schema requires unique, non-empty scene IDs.")
                ids = sorted({str(value).strip() for value in (raw_ids or []) if str(value).strip()})
                normalized_scene_ids[scene_id] = ids
            if len(normalized_scene_ids) != int(scene_count):
                raise ValueError(
                    f"Scene-local dialogue schema received {len(normalized_scene_ids)} scenes; expected {scene_count}."
                )
            for scene_id, ids in normalized_scene_ids.items():
                assignment_properties = {
                    dialogue_id: {
                        "type": "integer",
                        "enum": list(range(1, self.SHOTS_PER_SCENE + 1)),
                    }
                    for dialogue_id in ids
                }
                assignment_schema = {
                    "type": "object",
                    "properties": assignment_properties,
                    "required": list(ids),
                    "additionalProperties": False,
                }
                variant_properties = deepcopy(scene_item_properties)
                variant_properties["scene_id"] = {"type": "string", "enum": [scene_id]}
                variant_properties["dialogue_assignments"] = assignment_schema
                variants.append({
                    "type": "object",
                    "properties": variant_properties,
                    "required": [*scene_item_required, "dialogue_assignments"],
                    "additionalProperties": False,
                })
            scene_items_schema = {"oneOf": variants}
        else:
            scene_items_schema = {
                "type": "object",
                "properties": scene_item_properties,
                "required": scene_item_required,
                "additionalProperties": False,
            }

        return {
            "type": "object",
            "properties": {
                "scene_shots": {
                    "type": "array",
                    "minItems": scene_count,
                    "maxItems": scene_count,
                    "items": scene_items_schema,
                },
            },
            "required": ["scene_shots"],
            "additionalProperties": False,
        }

    def _shot_director_batch_system(
        self,
    ) -> str:
        return SHOT_DIRECTOR_BATCH_SYSTEM_PROMPT.replace(
            "__SHOTS_PER_SCENE__",
            str(self.SHOTS_PER_SCENE),
        )

    @staticmethod
    def _compact_story_context(story: str, max_chars: int = DIRECTOR_SHOT_STORY_CONTEXT_CHARS) -> str:
        """Structurally compact story paragraphs to a character budget.

        Python applies only a mechanical budget: preserve paragraph anchors and
        complete sentence boundaries, favoring the opening and closing sentence
        and then filling remaining complete sentences in source order. Narrative
        importance and action ranking belong to Qwen, never a Python word list.
        """
        value = str(story or "").strip()
        if len(value) <= max_chars:
            return value
        paragraphs = split_paragraphs(value)
        if not paragraphs:
            return value[:max_chars].rstrip() + "…"

        separator_cost = max(0, len(paragraphs) - 1) * 2
        prefix_cost = sum(len(f"P{i + 1}: ") for i in range(len(paragraphs)) if len(paragraphs) <= 12)
        budget_each = max(24, (max_chars - separator_cost - prefix_cost) // len(paragraphs))

        def quote_safe_truncate(text: str, limit: int) -> str:
            """Never leave a quoted dialogue span with an orphaned opening delimiter."""
            if len(text) <= limit:
                return text
            head = text[:max(0, limit - 1)]
            open_quote = None
            open_at = -1
            quote_closers = {'“': '”', '‘': '’', '«': '»', '„': '“', '"': '"', "'": "'"}
            for pos, char in enumerate(head):
                # Apostrophes inside words are not quote delimiters.
                if char in {"'", "’"} and pos > 0 and pos + 1 < len(head):
                    if head[pos - 1].isalnum() and head[pos + 1].isalnum():
                        continue
                if open_quote is not None and char == open_quote:
                    open_quote, open_at = None, -1
                elif open_quote is None and char in quote_closers:
                    # A typographic right quote is only a closer, except that the
                    # straight quote is symmetric and can open or close.
                    if char in {'”', '’', '»'}:
                        continue
                    open_quote = quote_closers[char]
                    open_at = pos
            if open_quote is not None:
                head = head[:open_at].rstrip()
            return head.rstrip() + "…"

        def total_len(items: list[str]) -> int:
            return sum(len(x) for x in items) + max(0, len(items) - 1)

        selected: list[str] = []
        for index, paragraph in enumerate(paragraphs):
            sentences = split_protected_sentences(paragraph)
            if not sentences:
                continue
            if total_len(sentences) <= budget_each:
                chosen = sentences
            else:
                chosen_indexes = {0}
                if len(sentences) > 1 and total_len([sentences[0], sentences[-1]]) <= budget_each:
                    chosen_indexes.add(len(sentences) - 1)
                for middle_index in range(1, len(sentences) - 1):
                    trial_indexes = sorted(chosen_indexes | {middle_index})
                    if total_len([sentences[i] for i in trial_indexes]) <= budget_each:
                        chosen_indexes = set(trial_indexes)
                chosen = [sentences[i] for i in sorted(chosen_indexes)]

            # Keep only complete sentence spans. Never slice through a quoted
            # line or sentence to satisfy a context budget; omission is safer than
            # corrupting speaker text or feeding the shot writer a broken quote.
            snippet = " ".join(chosen)
            prefix = f"P{index + 1}: " if len(paragraphs) <= 12 else ""
            available = max(1, budget_each)
            body_budget = max(1, available - len(prefix))
            if len(snippet) > body_budget:
                snippet = quote_safe_truncate(snippet, body_budget)
            selected.append(prefix + snippet)

        compact = "\n\n".join(selected).strip()
        if len(compact) > max_chars:
            compact = quote_safe_truncate(compact, max_chars)
        return compact or (value[:max_chars].rstrip() + "…")

    def _shot_director_batch_user(
        self,
        story: str,
        characters: list[dict],
        scenes: list[dict],
        visual_language: dict | None = None,
        reference_visual_context: dict[str, dict] | None = None,
    ) -> str:
        compact_characters = []

        for item in characters:
            if not isinstance(item, dict):
                continue

            name = str(
                item.get("name", "") or ""
            ).strip()

            if not name:
                continue

            entry = {"character_id": str(item.get("character_id", "") or "").strip(), "name": name}
            role_value = str(item.get("role", "") or "").strip()
            # A role identical to the name (or the generic placeholder) carries no information.
            if role_value and role_value.lower() not in {name.lower(), "story character"}:
                entry["role"] = role_value
            profile = item.get("identity_profile")
            profile = profile if isinstance(profile, dict) else {}
            for key in ("identity_type", "relationship_to", "relationship"):
                value = str(item.get(key, profile.get(key, "")) or "").strip()
                if value:
                    entry[key] = value
            semantic_aliases = [
                str(value).strip()
                for value in (item.get("semantic_aliases", profile.get("semantic_aliases", [])) or [])
                if str(value).strip()
            ][:8]
            if semantic_aliases:
                entry["semantic_aliases"] = semantic_aliases
            compact_characters.append(entry)

        canonical_names = {
            str(c.get("name")).strip().lower(): str(c.get("name")).strip()
            for c in compact_characters
        }
        canonical_ids_by_name = {
            str(c.get("name")).strip(): str(c.get("character_id", "") or "").strip()
            for c in compact_characters
            if str(c.get("character_id", "") or "").strip()
        }
        # Placeholder values emitted by the deterministic scene builder. They describe nothing
        # and some are actively wrong (weather "natural", mood "cinematic"), so they are omitted
        # rather than sent as if they were story facts.
        placeholder_values = {
            "unspecified", "unspecified time", "natural", "cinematic", "cinematic naturalistic lighting",
            "cinematic depth", "stable environmental continuity",
        }

        language = {}

        if isinstance(visual_language, dict):
            for key in (
                "genre_tone",
                "color_palette",
                "lighting_philosophy",
                "camera_philosophy",
                "pacing",
            ):
                value = str(
                    visual_language.get(key, "") or ""
                ).strip()

                if value:
                    language[key] = value

        scene_payloads = []

        for scene in scenes:
            scene_payload = {
                "scene_id": str(
                    scene.get("scene_id", "") or ""
                ).strip(),
                "title": str(
                    scene.get("title", "") or ""
                ).strip(),
                "location": str(
                    scene.get("location", "") or ""
                ).strip(),
                "description": self._limit_text(
                    scene.get("description", ""),
                    DIRECTOR_SHOT_SCENE_DESCRIPTION_CHARS,
                ),
                "time_of_day": str(
                    scene.get("time_of_day", "") or ""
                ).strip(),
                "weather": str(
                    scene.get("weather", "") or ""
                ).strip(),
                "atmosphere": (
                    ""
                    if "natural cinematic environmental ambience" in str(scene.get("atmosphere", "") or "")
                    else self._limit_text(
                        scene.get("atmosphere", ""),
                        DIRECTOR_SHOT_SCENE_ATMOSPHERE_CHARS,
                    )
                ),
                "mood": str(
                    scene.get("mood", "") or ""
                ).strip(),
                "lighting": self._limit_text(
                    scene.get("lighting", ""),
                    180,
                ),
                "color_temperature": str(
                    scene.get("color_temperature", "") or ""
                ).strip(),
                "environment_details": [
                    detail
                    for detail in self._clean_list(
                        scene.get("environment_details", []),
                        limit=4,
                    )
                    if str(detail).strip().lower() not in placeholder_values
                ],
                "key_props": self._clean_list(
                    scene.get("key_props", []),
                    limit=4,
                ),
                "characters": [
                    canonical_names.get(str(name).strip().lower(), str(name).strip())
                    for name in self._clean_list(
                        scene.get("characters", []),
                        limit=6,
                    )
                ],
                "character_ids": list(dict.fromkeys(
                    str(value).strip()
                    for value in (
                        list(scene.get("character_ids", []) or [])
                        + [
                            canonical_ids_by_name.get(canonical_names.get(str(name).strip().lower(), str(name).strip()), "")
                            for name in self._clean_list(scene.get("characters", []), limit=6)
                        ]
                    )
                    if str(value or "").strip()
                )),
                "scene_objective": self._limit_text(
                    scene.get("scene_objective", ""),
                    DIRECTOR_SHOT_SCENE_OBJECTIVE_CHARS,
                ),
                "dramatic_purpose": self._limit_text(
                    scene.get("dramatic_purpose", ""),
                    180,
                ),
                "continuity_notes": self._limit_text(
                    scene.get("continuity_notes", ""),
                    DIRECTOR_SHOT_SCENE_CONTINUITY_CHARS,
                ),
                "obligatory_moment": self._limit_text(
                    scene.get("obligatory_moment", scene.get("description", "")),
                    220,
                ),
            }

            # Lossless prompt compaction: omit only fields carrying no
            # information. Populated semantic/cinematic values are unchanged.
            scene_payload = {
                key: value
                for key, value in scene_payload.items()
                if value not in ("", [], {})
                and not (isinstance(value, str) and value.strip().lower() in placeholder_values)
            }

            # scene_objective / obligatory_moment are truncated copies of `description` when the
            # planner had nothing better. Sending them again triples the prompt for no signal.
            description_key = normalize_word_space(scene.get("description", ""), casefold=False, keep_underscore=True)
            for duplicate_key in ("scene_objective", "obligatory_moment"):
                duplicate_value = normalize_word_space(
                    str(scene_payload.get(duplicate_key, "") or "").replace("…", ""),
                    casefold=False,
                    keep_underscore=True,
                )
                if duplicate_value and description_key.startswith(duplicate_value[:120]):
                    scene_payload.pop(duplicate_key, None)

            # Scene-level character binding is a candidate context, not a prerequisite.
            # The full canonical Qwen-approved roster is supplied separately above,
            # so an empty scene binding must still reach the shot director. Qwen may
            # select visible characters from that closed roster; _sanitize_shots()
            # and the final shot-character contract remain authoritative afterwards.
            scene_payloads.append(scene_payload)

        visual_context = {}
        context_source = reference_visual_context or self._reference_visual_context
        for path, analysis in context_source.items():
            if isinstance(analysis, dict):
                visual_context[str(path)] = {
                    "description": str(analysis.get("description", "") or "")[:500],
                    "identity_features": [str(v) for v in (analysis.get("identity_features", []) or [])][:6],
                    "wardrobe": [str(v) for v in (analysis.get("wardrobe", []) or [])][:6],
                    "environment": [str(v) for v in (analysis.get("environment", []) or [])][:6],
                    "lighting": str(analysis.get("lighting", "") or "")[:220],
                    "composition": str(analysis.get("composition", "") or "")[:220],
                }

        # H3_SCENE_BOUND_DIALOGUE_V2_1: keep the established semantic extractor and
        # its non-fatal fallback contract, but bind each exact utterance to one scene.
        source_dialogue = []
        extract_dialogue = getattr(self, "_extract_story_spoken_segments", None)
        try:
            if callable(extract_dialogue):
                source_dialogue = [
                    segment
                    for segment in extract_dialogue(
                        story,
                        getattr(self, "_semantic_spoken_dialogue", None),
                        allowed_speakers=[
                            str(c.get("name", "")).strip()
                            for c in compact_characters
                            if isinstance(c, dict) and str(c.get("name", "")).strip()
                        ],
                        speaker_aliases=EntityResolver.build_character_alias_map(characters),
                    )
                    if isinstance(segment, dict)
                    and str(segment.get("display", "") or segment.get("text", "") or "").strip()
                ]

            def _dialogue_phrase_key(value):
                return normalize_ascii_phrase(value)

            _story_paragraphs = split_paragraphs(story)

            # Canonical speaker map includes only unambiguous roster identities.
            _speaker_identity = EntityResolver.character_identity_index(characters)
            _ambiguous_surfaces = set(_speaker_identity.get("ambiguous", ()))
            _canonical_by_norm = {
                EntityResolver.normalize(str(item.get("name", ""))): str(item.get("name", "")).strip()
                for item in _speaker_identity.get("by_key", {}).values()
                if isinstance(item, dict) and str(item.get("name", "")).strip()
            }
            _speaker_id_by_norm = {
                key: str(item.get("character_id", "") or "").strip()
                for key, item in _speaker_identity.get("by_key", {}).items()
                if isinstance(item, dict) and str(item.get("character_id", "") or "").strip()
            }
            _alias_map = EntityResolver.build_character_alias_map(characters)
            _remote_only_speaker_by_norm = {}
            _known_speaker_surfaces = set(_canonical_by_norm) | set(_alias_map)
            for _semantic_item in (getattr(self, "_semantic_spoken_dialogue", []) or []):
                if not isinstance(_semantic_item, dict) or str(_semantic_item.get("delivery", "in_person")).strip().lower() != "remote":
                    continue
                _surface = str(_semantic_item.get("speaker", "") or "").strip()
                _surface_key = EntityResolver.normalize(_surface)
                if _surface and _surface_key not in _known_speaker_surfaces:
                    _remote_only_speaker_by_norm.setdefault(_surface_key, _surface)

            # Do not leave stale source_dialogue entries on reused scene dictionaries.
            for _scene_payload in scene_payloads:
                if isinstance(_scene_payload, dict):
                    _scene_payload["source_dialogue"] = []

            # The shot scenes are derived from the six source-story paragraphs. Match the
            # exact semantic utterance to the FULL scene description, not compact story_context.
            _scene_text_by_id = {}
            for _scene in scenes:
                if not isinstance(_scene, dict):
                    continue
                _scene_id = str(_scene.get("scene_id", "") or "").strip()
                _scene_text = str(_scene.get("description", "") or _scene.get("story_summary", "") or "")
                if _scene_id and _scene_text:
                    _scene_text_by_id[_scene_id] = _scene_text

            _used_phrases = {}
            _scene_cursor = 0
            _unmapped_speakers = set()
            _unmatched_utterances = 0
            for _segment in source_dialogue:
                _display = str(_segment.get("display", "") or _segment.get("text", "") or "").strip()
                _phrase = _dialogue_phrase_key(_display)
                _speakers = [
                    str(_value).strip()
                    for _value in (_segment.get("source_speakers", set()) or set())
                    if str(_value).strip()
                ]
                # Never guess if semantic source attribution is ambiguous.
                if not _phrase or len(_speakers) != 1:
                    continue
                _speaker_key = EntityResolver.normalize(_speakers[0])
                if _speaker_key in _ambiguous_surfaces:
                    _unmapped_speakers.add(_speakers[0])
                    continue
                _canonical_speaker = _canonical_by_norm.get(_speaker_key)
                if _canonical_speaker is None:
                    _alias_target = _alias_map.get(_speaker_key)
                    if _alias_target:
                        _canonical_speaker = _canonical_by_norm.get(EntityResolver.normalize(_alias_target))
                if _canonical_speaker is None and str(_segment.get("delivery", "in_person")).strip().lower() == "remote":
                    _canonical_speaker = _remote_only_speaker_by_norm.get(_speaker_key)
                if _canonical_speaker is None:
                    _unmapped_speakers.add(_speakers[0])
                    continue

                # H3_SOURCE_OFFSET_BINDING_V3: map against the full story paragraph index, not batch length.
                _source_position = int(_segment.get("start", -1))
                _story_text_full = str(story or "")
                if 0 <= _source_position < len(_story_text_full):
                    _source_paragraph_index = count_paragraph_separators(_story_text_full[:_source_position])
                    if 0 <= _source_paragraph_index < len(_story_paragraphs):
                        _source_scene_number = _source_paragraph_index + 1
                        _target_scene = None
                        for _candidate_scene in scene_payloads:
                            if not isinstance(_candidate_scene, dict):
                                continue
                            _candidate_id = str(_candidate_scene.get("scene_id", "") or "").strip()
                            _candidate_number = trailing_digits(_candidate_id)
                            if _candidate_number is not None and _candidate_number == _source_scene_number:
                                _target_scene = _candidate_scene
                                break
                        # This quote belongs to another batch; that is expected, not an unmatched dialogue error.
                        if _target_scene is None:
                            continue
                        _target_scene_id = str(_target_scene.get("scene_id", "") or "").strip()
                        _target_paragraph_key = _dialogue_phrase_key(_story_paragraphs[_source_paragraph_index])
                        _use_key = (_target_scene_id, _phrase)
                        _already_used = _used_phrases.get(_use_key, 0)
                        _available = (" " + _target_paragraph_key + " ").count(" " + _phrase + " ")
                        if _available > _already_used:
                            _stable_speaker_id = str(_segment.get("speaker_id", "") or "").strip() or _speaker_id_by_norm.get(EntityResolver.normalize(_canonical_speaker), "")
                            if not _stable_speaker_id:
                                _unmapped_speakers.add(_canonical_speaker)
                                continue
                            _target_scene["source_dialogue"].append({
                                "speaker_id": _stable_speaker_id,
                                "speaker": _canonical_speaker,
                                "text": _display,
                                **({"delivery": "remote"} if str(_segment.get("delivery", "in_person")).lower() == "remote" else {}),
                            })
                            _used_phrases[_use_key] = _already_used + 1
                            _scene_cursor = max(_scene_cursor, _source_paragraph_index)
                        else:
                            _unmatched_utterances += 1
                        continue

                _attached = False
                for _scene_index in range(_scene_cursor, len(scene_payloads)):
                    _scene_payload = scene_payloads[_scene_index]
                    if not isinstance(_scene_payload, dict):
                        continue
                    _scene_id = str(_scene_payload.get("scene_id", "") or "").strip()
                    _raw_scene_text = _scene_text_by_id.get(
                        _scene_id, str(_scene_payload.get("description", "") or "")
                    )
                    _scene_key = _dialogue_phrase_key(_raw_scene_text)
                    _available = (" " + _scene_key + " ").count(" " + _phrase + " ")
                    _use_key = (_scene_id, _phrase)
                    _already_used = _used_phrases.get(_use_key, 0)
                    if _available <= _already_used:
                        continue

                    _stable_speaker_id = str(_segment.get("speaker_id", "") or "").strip() or _speaker_id_by_norm.get(EntityResolver.normalize(_canonical_speaker), "")
                    if not _stable_speaker_id:
                        _unmapped_speakers.add(_canonical_speaker)
                        _attached = False
                        break
                    _scene_payload["source_dialogue"].append({
                        "speaker_id": _stable_speaker_id,
                        "speaker": _canonical_speaker,
                        "text": _display,
                        **({"delivery": "remote"} if str(_segment.get("delivery", "in_person")).lower() == "remote" else {}),
                    })
                    _used_phrases[_use_key] = _already_used + 1
                    _scene_cursor = _scene_index
                    _attached = True
                    break

                if not _attached:
                    # The batch receives only one/two scenes, but the story contains every
                    # source scene. First identify the paragraph(s) containing this exact
                    # utterance. If it uniquely belongs to a scene in this batch, attach it
                    # to that scene even if the expanded scene description omitted the line.
                    # If it belongs only to another batch, skip it intentionally. A phrase
                    # found in the story but not assignable to a scene is a real mapping miss
                    # and must not disappear silently.
                    story_paragraph_matches = []
                    for _paragraph_index, _paragraph in enumerate(_story_paragraphs):
                        _paragraph_key = _dialogue_phrase_key(_paragraph)
                        if (" " + _paragraph_key + " ").count(" " + _phrase + " ") > 0:
                            story_paragraph_matches.append(_paragraph_index)

                    batch_matches = []
                    for _scene_payload in scene_payloads:
                        _scene_number = trailing_digits(_scene_payload.get("scene_id", ""))
                        if _scene_number is None:
                            continue
                        _paragraph_index = _scene_number - 1
                        if _paragraph_index in story_paragraph_matches:
                            batch_matches.append((_paragraph_index, _scene_payload))

                    if len(story_paragraph_matches) == 1 and len(batch_matches) == 1:
                        _paragraph_index, _target_scene = batch_matches[0]
                        _use_key = (str(_target_scene.get("scene_id", "") or ""), _phrase)
                        _already_used = _used_phrases.get(_use_key, 0)
                        _target_paragraph_key = _dialogue_phrase_key(_story_paragraphs[_paragraph_index])
                        _available = (" " + _target_paragraph_key + " ").count(" " + _phrase + " ")
                        if _already_used < _available:
                            _stable_speaker_id = str(_segment.get("speaker_id", "") or "").strip() or _speaker_id_by_norm.get(EntityResolver.normalize(_canonical_speaker), "")
                            if not _stable_speaker_id:
                                _unmapped_speakers.add(_canonical_speaker)
                                continue
                            _target_scene["source_dialogue"].append({
                                "speaker_id": _stable_speaker_id,
                                "speaker": _canonical_speaker,
                                "text": _display,
                                **({"delivery": "remote"} if str(_segment.get("delivery", "in_person")).lower() == "remote" else {}),
                            })
                            _used_phrases[_use_key] = _already_used + 1
                            _scene_cursor = max(_scene_cursor, scene_payloads.index(_target_scene))
                            _attached = True

                    if not _attached:
                        # A uniquely located utterance in a different scene batch is
                        # expected. Other cases remain visible as diagnostic misses.
                        if len(story_paragraph_matches) == 1 and not batch_matches:
                            # Uniquely maps to a different batch; its owner will handle it.
                            continue
                        _unmatched_utterances += 1

            if _unmapped_speakers:
                print(
                    "[DIRECTOR] scene-bound dialogue: speaker absent from canonical roster; "
                    "line excluded from shot whitelist: " + repr(sorted(_unmapped_speakers)),
                    flush=True,
                )
            if _unmatched_utterances:
                print(
                    f"[DIRECTOR] scene-bound dialogue: {_unmatched_utterances} utterance(s) "
                    "did not match a source scene description",
                    flush=True,
                )
        except Exception as exc:
            recorder = getattr(self, "_record_recovery", None)
            if callable(recorder):
                recorder(
                    "shot_director_dialogue_extraction",
                    f"source dialogue extraction failed: {exc}",
                )
            else:
                print(
                    f"[DIRECTOR] source dialogue extraction failed: {exc}",
                    flush=True,
                )
            source_dialogue = []
            for _scene_payload in scene_payloads:
                if isinstance(_scene_payload, dict):
                    _scene_payload["source_dialogue"] = []

        self._assign_source_dialogue_ids(scene_payloads)

        payload = {
            "story_context": self._compact_story_context(story, DIRECTOR_SHOT_STORY_CONTEXT_CHARS),
            "characters": compact_characters,
            "visual_language": language,
            "reference_visual_analysis": visual_context,
            "scenes": scene_payloads,
        }
        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )
