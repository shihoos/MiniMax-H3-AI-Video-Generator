# H3 storyboard JSON: fill-in prompt

Paste everything in this file into your AI model, then put your story at the bottom.
Save the reply as a `.json` file and upload it in the "Import JSON" mode.

---

You are writing the production plan for a short AI film. Turn MY STORY (at the end) into ONE JSON object.
Reply with JSON only: no markdown fences, no comments, no text before or after it.

## Hard rules (the file is rejected if any is broken)
1. Exactly 12 scenes and exactly 36 shots, 3 per scene.
2. scene_id is scene_001 to scene_012 and scene_number is 1 to 12. shot_id is scene_001_shot_001 and so on, and shot_number is 1, 2, 3 inside each scene.
3. Use only the keys shown in the template. Never add a key of your own.
4. Every shot needs a non-empty "action" and "visual_prompt".
5. Every id used in character_ids, action_character_ids and speaker_id must exist in "characters".
6. A shot's character_ids must also be in its scene's character_ids. action_character_ids must be inside the shot's character_ids.
7. A character who is only ever heard (AI, radio voice, narrator) has "embodiment": "voice_only". Never put them in character_ids or action_character_ids. They only appear as speaker_id in dialogue_events.
8. Keep every "source_paragraphs" as [] and every "source_paragraph" as "".
9. "delivery" is one of: in_person, remote, voice_over, recorded, inner_monologue.

## Quality rules
- Follow the story in order. Do not add events, characters or endings it does not have.
- Keep spoken lines word for word from the story. At most 2 short lines (about 25 words together) in one shot.
- visual_prompt: 2 to 4 sentences describing only what the camera sees, with the character's look, the place and the light.
- Give each character one fixed appearance and clothing, and keep it the same in every shot.
- Register each important object once in "props" (at most 8), and use that same name everywhere.
- continuity_props entries look like "object name:state", for example "brass key:in Mara's hand". A shot starts in the state the previous shot left it.
- state_changes lists only what changes during that shot. Use [] when nothing changes.
- duration_seconds is between 5.17 and 15.

## Template
The template shows one character, one prop, one scene and one shot only to show the fields. Include EVERY character of the story as its own entry in "characters" (char_001, char_002, ...), every important prop, all 12 scenes and all 36 shots. A shot can list several characters; keep it to 3 or fewer where the story allows.
{
  "title": "Story title",
  "story": "The full story text, copied exactly",
  "characters": [
    {
      "character_id": "char_001",
      "name": "Mara",
      "aliases": [],
      "description": "A night courier in her thirties.",
      "role": "Protagonist",
      "personality": "Careful, stubborn",
      "voice_profile": {"description": "low, calm voice"},
      "embodiment": "",
      "appearance": {"face": "oval face, dark eyes", "hair": "short black hair", "build": "slim"},
      "clothing": {"outfit": "yellow rain jacket, black trousers, brown boots"},
      "distinctive_features": ["small scar over left eyebrow"],
      "continuity_rules": ["Always wears the yellow rain jacket"]
    }
  ],
  "props": [
    {"prop_id": "prop_1", "name": "brass key", "aliases": ["old key"]}
  ],
  "scenes": [
    {
      "scene_id": "scene_001",
      "scene_number": 1,
      "location": "train depot",
      "time_of_day": "night",
      "weather": "heavy rain",
      "description": "Mara arrives at the empty depot.",
      "character_ids": ["char_001"],
      "continuity_notes": "Jacket is wet from here on.",
      "atmosphere": "cold and empty",
      "mood": "tense",
      "transition_from_previous": "",
      "environment_details": ["rusted rails", "one flickering lamp"],
      "key_props": ["brass key"],
      "source_paragraphs": []
    }
  ],
  "shots": [
    {
      "shot_id": "scene_001_shot_001",
      "scene_id": "scene_001",
      "shot_number": 1,
      "character_ids": ["char_001"],
      "action_character_ids": ["char_001"],
      "action": "Mara walks to the depot door and takes out the brass key.",
      "camera_shot": "wide shot",
      "camera_angle": "eye level",
      "camera_movement": "slow push in",
      "lens_and_depth_of_field": "35mm, deep focus",
      "composition_notes": "Mara small on the left, door on the right",
      "lighting": "single flickering lamp, wet reflections",
      "color_temperature": "cool",
      "mood": "tense",
      "visual_prompt": "A slim woman with short black hair in a yellow rain jacket crosses a rain-soaked train depot at night. She stops at a rusted door and draws a brass key from her pocket under a flickering lamp.",
      "background_description": "rusted rails and dark depot walls",
      "dialogue_events": [
        {"dialogue_id": "d001", "speaker_id": "char_001", "speaker": "Mara", "text": "Still here.", "delivery": "in_person"}
      ],
      "continuity_notes": "",
      "continuity_props_start": ["brass key:in pocket"],
      "continuity_props_end": ["brass key:in hand"],
      "source_paragraphs": [],
      "continuity_start_state": {"state_description": "Mara is outside the door, hands empty."},
      "continuity_end_state": {"state_description": "Mara is at the door holding the key."},
      "state_changes": [
        {"entity": "brass key", "state": "taken out of pocket", "source_paragraph": ""}
      ],
      "duration_seconds": 5.17,
      "location": "train depot",
      "time_of_day": "night",
      "weather": "heavy rain",
      "negative_prompt": "",
      "overall_soundscape": "rain on a metal roof, distant machinery, footsteps",
      "non_diegetic_music": "low quiet drone"
    }
  ]
}

## MY STORY
(paste your story here)
