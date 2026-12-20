"""Three simplified production-input modes for the storyboard UI."""
from __future__ import annotations

import json

from planner.production_compiler import compile_production_plan
from planner.production_schema import parse_production_json
from ui.storyboard_modes import (
    convert_story_with_groq,
    convert_story_with_qwen,
    generate_story_with_groq,
)


def _json_text(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False)


def build_production_modes_app():
    import gradio as gr

    with gr.Blocks(title="MiniMax H3 Production") as demo:
        gr.Markdown("# MiniMax H3 — Production Input")
        with gr.Tab("1 · Convert my story with local Qwen"):
            story = gr.Textbox(label="Completed story", lines=14)
            convert_qwen = gr.Button("Convert Story to Production JSON", variant="primary")
            qwen_json = gr.Code(label="Production JSON", language="json", lines=24)
            convert_qwen.click(
                lambda text: _json_text(convert_story_with_qwen(text)),
                inputs=[story], outputs=[qwen_json],
            )
        with gr.Tab("2 · Create a story with Groq"):
            instruction = gr.Textbox(label="Genre, concept, characters, setting, tone", lines=8)
            groq_story = gr.Textbox(label="Editable generated story", lines=16)
            generate = gr.Button("Generate Story with Groq", variant="primary")
            convert_groq = gr.Button("Convert Story to Production JSON")
            groq_json = gr.Code(label="Production JSON", language="json", lines=24)
            generate.click(generate_story_with_groq, inputs=[instruction], outputs=[groq_story])
            convert_groq.click(
                lambda text: _json_text(convert_story_with_groq(text)),
                inputs=[groq_story], outputs=[groq_json],
            )
        with gr.Tab("3 · Paste production JSON"):
            pasted = gr.Code(label="Production JSON", language="json", lines=24)
            validate = gr.Button("Validate and Preview", variant="primary")
            compiled = gr.Code(label="Compiled H3 runtime plan", language="json", lines=24)
            status = gr.Markdown()
            def _validate(raw):
                parsed = parse_production_json(raw)
                runtime = compile_production_plan(parsed)
                return _json_text(runtime), f"Valid: {len(parsed.scenes)} scenes, {len(parsed.shots)} shots."
            validate.click(_validate, inputs=[pasted], outputs=[compiled, status])
        with gr.Tab("Production JSON for review"):
            review = gr.Code(label="Canonical production JSON", language="json", lines=28)
            gr.Markdown("Review this plan, then use Approve & Generate in the existing H3 storyboard.")
        for output in (qwen_json, groq_json):
            output.change(lambda value: value, inputs=[output], outputs=[review])
    return demo
