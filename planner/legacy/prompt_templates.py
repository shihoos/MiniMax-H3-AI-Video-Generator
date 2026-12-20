"""Jinja2 prompt-template environment (StrictUndefined, plain text, no HTML autoescape)."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
GOLDEN_PROMPT_TEMPLATE_HASHES = {
    "architect_system.j2": "bc41306ccd03800281d2a7c9243a2d36fe563c50a6743d5ed1fde1a33348cc2a",
    "author_length_contract.j2": "ecd189c2f4cba4650f74d93f793942f8383fb35d1bc8c98d26963423f97fe0c7",
    "author_system.j2": "2dddf9fc0ed4f6d17a9cd74ad2fab8554d3a447a55407897e4c273df056299fd",
    "shot_director_system.j2": "be2eb8679fdca641625d9f46683c5cc64ebf6c1670ecdfdb795c6e7016eaf5c6",
}
# Stable fixture independent of runtime story configuration.
AUTHOR_LENGTH_TEMPLATE_FIXTURE = {'n': 3, 'minimum': 90, 'target': 300, 'scene_cap': 120, 'scene_allocation': 'SCENE 01: 100 words; SCENE 02: 100 words; SCENE 03: 100 words', 'allocation_min': 100, 'allocation_max': 100}


@lru_cache(maxsize=1)
def prompt_environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        undefined=StrictUndefined,
        autoescape=False,
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )
    return env


def render_prompt_template(name: str, **context) -> str:
    template = prompt_environment().get_template(name)
    return template.render(**context)


def prompt_template_hash(name: str, **context) -> str:
    rendered = render_prompt_template(name, **context)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def list_prompt_templates() -> list[str]:
    if not TEMPLATES_DIR.is_dir():
        return []
    return sorted(path.name for path in TEMPLATES_DIR.glob("*.j2"))
