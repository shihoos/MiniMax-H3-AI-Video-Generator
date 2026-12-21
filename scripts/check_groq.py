#!/usr/bin/env python3
"""Verify Groq authentication/model access without printing the API key."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle.env import load_project_env
from planner.groq_provider import GroqProvider


def main() -> int:
    load_project_env(ROOT)
    provider = GroqProvider()
    if not provider.available:
        print("Groq API connection: NOT CONFIGURED")
        print(provider.configuration_warning or "Set GROQ_API_KEY, GROQ_MODEL and GROQ_BASE_URL.")
        return 1
    print("Checking Groq API authentication and model access:")
    print(provider.model)
    print()
    try:
        reply = provider.check_connection()
    except Exception as exc:
        print(f"Groq API connection: FAILED ({type(exc).__name__}: {exc})")
        return 1
    print("Groq API connection: OK")
    print(f"Model: {provider.model}")
    print(f"Test reply: {reply}")
    print("The API key was not printed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
