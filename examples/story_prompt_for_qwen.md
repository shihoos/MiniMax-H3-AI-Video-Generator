# Story prompt for Local Qwen

Local Qwen takes **no prompt**. It converts a finished story into the production plan.
Use the prompt below to get that story from any AI model.

1. Fill in the five values in `[BRACKETS]`.
2. Paste the prompt into the AI model.
3. Paste only the **story it returns** into the Local Qwen story box.
4. Press **Generate Storyboard**, then review the storyboard before rendering.

(To use Groq mode instead, paste the filled prompt into the Groq brief.)

## Prompt

```
Write a finished, cinematic [GENRE] story set in [PLACE] during [WEATHER AND TIME],
about [CENTRAL MYSTERY OR GOAL]. It must end with [HOW IT ENDS].
It will be turned into a 3-minute film of 12 scenes with 3 shots each.

Begin with the title, then a short section headed "Cast".
- Exactly 3 characters who appear on screen.
- For each: name, age, face and hair, clothing, one distinctive item, and how the voice sounds.
- Also list any radio, AI, narrator or recorded voice, and how it sounds.

Then write exactly 12 numbered sections.
- Each section has a title, one location, the time of day and the weather.
- Describe the background and important objects in one or two sentences.
- Show 3 clear visual moments, one for each shot, each with a single main action.
- Say who is visible and what they do. Use names, not "he" or "she", when it could be unclear.
- At most 4 spoken lines per section, each 10 words or fewer.
  Write each as: Name: "line"
  Add (off screen), (radio) or (recording) after the name when the speaker is not seen.
- Sections without dialogue are welcome.
- Say how the scene changes from the one before (cut, later that night, same moment).
- Only where the story needs it, ask for slow motion, fast motion, a dissolve or a fade in plain words.
- Note important sounds, such as rain, footsteps or a machine.

Rules
- Keep every character's face, hair and clothing the same unless the story shows a change.
- Show feelings through faces and actions, not inner thoughts.
- No signs or text that the viewer must read to follow the story.
- Explain every clue by the end.
- Keep the whole story under 2,000 words.
- Return only the story, with no comments before or after it.
```

## Filled example

```
GENRE: mystery drama
PLACE: a remote lighthouse on a rocky island
WEATHER AND TIME: a night storm that clears by dawn
CENTRAL MYSTERY OR GOAL: a distress call from a ship that sank 20 years ago
HOW IT ENDS: the call is explained and the keeper finally lets the ship go
```

## Before you press Generate

- 12 numbered sections are present.
- Every speaking voice is in the Cast.
- No section has more than 4 spoken lines.
- The story is under 2,000 words.
