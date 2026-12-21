"""Dependency-tolerant project-root .env loader.

Used before optional packages such as python-dotenv or pydantic-settings are
installed (for example during Kaggle bootstrap), and by application modules so
``os.getenv()`` and Pydantic Settings observe the same environment values.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse a simple .env file without external dependencies.

    Supports comments, blank lines, optional ``export`` prefixes, and single/
    double quoted values. Existing process environment values are not modified.
    """
    values: dict[str, str] = {}
    target = Path(path)
    if not target.is_file():
        return values
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not (key[0].isalpha() or key[0] == "_"):
            continue
        if not all(char.isalnum() or char == "_" for char in key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            quote = value[0]
            value = value[1:-1]
            if quote == '"':
                value = (
                    value.replace("\\n", "\n")
                    .replace("\\r", "\r")
                    .replace("\\t", "\t")
                    .replace('\\"', '"')
                    .replace("\\\\", "\\")
                )
        else:
            # Strip an unquoted inline comment preceded by whitespace.
            for marker in (" #", "\t#"):
                if marker in value:
                    value = value.split(marker, 1)[0].rstrip()
        values[key] = value
    return values


def load_project_env(
    project_root: str | Path | None = None,
    *,
    env_file: str | Path | None = None,
    override: bool = False,
) -> dict[str, str]:
    """Load project-root .env values into os.environ without requiring dotenv.

    Uses python-dotenv when available and falls back to the standard-library
    parser. Returns the values loaded from the file (keys in the file).
    """
    root = Path(project_root).expanduser() if project_root is not None else PROJECT_ROOT
    target = Path(env_file) if env_file is not None else root / ".env"
    parsed = parse_env_file(target)
    process_key = str(os.environ.get("GROQ_API_KEY", "") or "").strip()
    file_key = str(parsed.get("GROQ_API_KEY", "") or "").strip()

    # Precedence: non-empty process environment > non-empty project .env >
    # Kaggle Secret. An unrelated .env setting must never suppress Secret lookup.
    if process_key:
        pass
    elif file_key:
        # An empty process variable should not mask a usable .env value.
        os.environ["GROQ_API_KEY"] = file_key
    else:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore
            secret = UserSecretsClient().get_secret("GROQ_API_KEY")
            if secret and str(secret).strip():
                os.environ["GROQ_API_KEY"] = str(secret).strip()
                parsed["GROQ_API_KEY"] = str(secret).strip()
        except Exception:
            # Local environments do not have Kaggle Secrets; .env/process env
            # remains the supported configuration path there.
            pass
    if not parsed:
        return {}
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(dotenv_path=target, override=override, encoding="utf-8")
    except Exception:
        for key, value in parsed.items():
            if override or key not in os.environ:
                os.environ[key] = value
    return parsed


def loaded_env_keys(project_root: str | Path | None = None) -> list[str]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    return sorted(parse_env_file(root / ".env"))
