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
- visual_prompt: 60 to 100 words describing only what is seen: each visible character's look, clothing, pose and action, the place and the light.
- Give each character one fixed face, hair and build, and one default outfit in "clothing".
- Where the story changes a character's clothes, set that scene's "wardrobe", for example {"char_001": "grey hospital gown"}, and repeat it in every scene that wears it. Use {} for the default outfit. visual_prompt must describe the same outfit.
- visual_style is one line for the look of the whole film.
- When one spoken line is split across two shots, set continues_to_next_shot on the first part and continues_from_previous_shot on the second.
- Register each important object once in "props" (at most 8), and use that same name everywhere.
- continuity_props entries look like "object name:state", for example "brass key:in Mara's hand". A shot starts in the state the previous shot left it.
- state_changes lists only what changes during that shot. Use [] when nothing changes.
- duration_seconds is between 5.17 and 15. Keep 5.17 unless one continuous action or line needs longer.

## Shot direction (pick from these exact words)
Give EVERY shot: camera_shot, camera_angle, camera_movement, continuity_mode, and blocking with position, facing and movement for each visible character.
Change these only where a shot needs it; otherwise keep the default in brackets: camera_amplitude and camera_speed (normal), playback_speed (normal), transition_in (cut), camera_target (""), on_screen_text (""), duration_seconds (5.17), blocking depth.
- camera_shot: extreme close-up, close-up, medium close-up, medium shot, medium-wide shot, full shot, wide shot, extreme wide shot, over-the-shoulder shot, two-shot, point-of-view shot
- camera_angle: eye level, low angle, high angle, overhead, ground level, dutch angle
- camera_movement (one per shot): static shot, push in, pull out, zoom in, zoom out, pan left, pan right, truck left, truck right, tilt up, tilt down, pedestal up, pedestal down, arc shot, tracking shot, shake slightly, shake strongly, roll clockwise, roll counterclockwise
- camera_amplitude: normal, small, large. camera_speed: normal, slow, fast. camera_target: what the camera moves toward or follows, or "".
- blocking, one entry for each visible character:
  - position: left, center-left, center, center-right, right
  - depth: foreground, midground, background
  - facing: toward camera, away from camera, screen left, screen right
  - movement: still, moving screen left, moving screen right, toward camera, away from camera, entering from left, entering from right, exiting left, exiting right
- Inside a scene keep each character on the same side and facing the same way unless the action shows them moving. Someone who exits right next enters from the left.
- playback_speed: normal, slow motion, fast motion. Use an effect only where the story wants it, never on a shot with dialogue.
- continuity_mode: anchored (carries on the previous shot's action from the same framing), chained (same scene), hard_cut (new viewpoint).
- transition_in: cut, dissolve, fade. Use dissolve or fade only where the story asks (time passing, memory, dream, ending).
- on_screen_text: the exact words of a sign, screen or note that must be readable, otherwise "".
- Do not write camera moves in "action" or "visual_prompt"; the camera fields carry them.

## Template
The template shows one character, one prop, one scene and one shot only to show the fields. Include EVERY character of the story as its own entry in "characters" (char_001, char_002, ...), every important prop, all 12 scenes and all 36 shots. A shot can list several characters; keep it to 3 or fewer where the story allows.
{
  "title": "Story title",
  "visual_style": "live-action, cinematic, natural film colour",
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
      "continuity_rules": ["The scar is always over the left eyebrow"]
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
      "wardrobe": {},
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
      "camera_movement": "push in",
      "camera_amplitude": "small",
      "camera_speed": "slow",
      "camera_target": "the brass key",
      "playback_speed": "normal",
      "blocking": [
        {"character_id": "char_001", "position": "left", "depth": "midground", "facing": "screen right", "movement": "moving screen right"}
      ],
      "continuity_mode": "chained",
      "transition_in": "cut",
      "on_screen_text": "",
      "lens_and_depth_of_field": "35mm, deep focus",
      "composition_notes": "Mara small on the left, door on the right",
      "lighting": "single flickering lamp, wet reflections",
      "color_temperature": "cool",
      "mood": "tense",
      "visual_prompt": "A slim woman with short black hair in a yellow rain jacket crosses a rain-soaked train depot at night. She stops at a rusted door and draws a brass key from her pocket under a flickering lamp.",
      "background_description": "rusted rails and dark depot walls",
      "dialogue_events": [
        {"dialogue_id": "d001", "speaker_id": "char_001", "speaker": "Mara", "text": "Still here.", "delivery": "in_person", "continues_from_previous_shot": false, "continues_to_next_shot": false}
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
      "non_diegetic_music": "low synth drone, slow, quiet"
    }
  ]
}

## MY STORY
(paste your story here)
