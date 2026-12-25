"""Groq provider for story generation and story-to-production conversion."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

import requests

from planner.production_schema import ProductionPlan
from planner.config import (
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_CONVERSION_MAX_COMPLETION_TOKENS,
    GROQ_MODEL,
    GROQ_TIMEOUT,
    GROQ_CONVERSION_TEMPERATURE,
    GROQ_STORY_MAX_TOKENS,
    GROQ_STORY_TEMPERATURE,
    STORY_MIN_WORDS,
    STORY_TARGET_WORDS,
)


class GroqAPIError(RuntimeError):
    """HTTP error returned by the Groq API, retaining safe classification data."""

    def __init__(self, status_code: int, response_text: str) -> None:
        self.status_code = int(status_code)
        self.response_text = str(response_text or "")
        super().__init__(
            f"Groq request failed with HTTP {self.status_code}: {self.response_text[:2000]}"
        )


# Waiting for Groq's per-minute quota to refill is not a story retry: the same request is simply sent again.
_MAX_QUOTA_ATTEMPTS = 6
_MAX_QUOTA_WAIT_SECONDS = 120.0


def _request_exceeds_minute_limit(body: str) -> tuple[int, int] | None:
    """Return (limit, requested) only when this single request cannot fit in an empty minute."""
    message = str(body or "")
    if not re.search(r"(?:input |output )?tokens per minute|\bTPM\b|\bITPM\b|\bOTPM\b", message, re.IGNORECASE):
        return None
    match = re.search(
        r"Limit\s*([\d,]+).*?Requested\s*([\d,]+)",
        message,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    limit = int(match.group(1).replace(",", ""))
    requested = int(match.group(2).replace(",", ""))
    return (limit, requested) if requested > limit else None


def _rate_limit_wait(headers: Any) -> float:
    """Read Groq's retry-after first, then its token-window reset header."""
    values = {str(key).lower(): str(value).strip() for key, value in (headers or {}).items()}
    for name in ("retry-after", "x-ratelimit-reset-tokens"):
        raw = values.get(name, "")
        if not raw:
            continue
        match = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m)?", raw, re.IGNORECASE)
        if match:
            amount = float(match.group(1))
            unit = (match.group(2) or "s").lower()
            return amount / 1000.0 if unit == "ms" else amount * 60.0 if unit == "m" else amount
    return 30.0


class GroqProvider:
    """OpenAI-compatible Groq client; no separate planning architecture."""

    # Requested together, the batches would only queue behind the same per-minute quota and use up retries.
    supports_parallel_batches = False
    scenes_per_shot_batch = 2
    # Groq's completion allowance is shared with the prompt under TPM limits.
    # Keep the 12-scene overview below the account's usual per-minute ceiling.
    # Qwen continues to use its larger runtime-configured budget.
    overview_max_completion_tokens = 4200

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = (
            str(api_key).strip()
            if api_key is not None and str(api_key).strip()
            else (
                GROQ_API_KEY.get_secret_value()
                if GROQ_API_KEY is not None else ""
            )
        )
        self.model = GROQ_MODEL
        self.base_url = GROQ_BASE_URL
        self.timeout = float(GROQ_TIMEOUT)
        self.configuration_warning = ""
        if not self.api_key:
            self.configuration_warning = "GROQ_API_KEY is not configured; Groq story generation and conversion are unavailable."
        elif not self.model:
            self.configuration_warning = "GROQ_MODEL is not configured; Groq story generation and conversion are unavailable."

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def _post(self, messages: list[dict[str, str]], *, response_format: dict[str, Any] | None = None,
              max_completion_tokens: int = 4096, temperature: float = 0.7,
              top_p: float | None = None, seed: int | None = None) -> str:
        if not self.available:
            raise RuntimeError(self.configuration_warning or "Groq is not configured.")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_completion_tokens": int(max_completion_tokens),
        }
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if seed is not None:
            payload["seed"] = int(seed)
        if response_format is not None:
            payload["response_format"] = response_format
        if response_format is not None and "gpt-oss" in self.model:
            # Reasoning tokens share the completion budget; keep them small for structured conversion.
            payload["reasoning_effort"] = "low"

        for attempt in range(1, _MAX_QUOTA_ATTEMPTS + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.Timeout as exc:
                raise RuntimeError("Groq request timed out.") from exc
            except requests.RequestException as exc:
                raise RuntimeError(f"Groq request failed: {exc}") from exc
            if response.status_code not in (413, 429):
                break

            if response.status_code == 413:
                break

            error_text = str(getattr(response, "text", "") or "")
            lower_error = error_text.lower()
            if any(marker in lower_error for marker in ("requests per day", "tokens per day", "daily limit", "rpd", "tpd")):
                raise RuntimeError(
                    "Groq's daily quota for this model is exhausted. Wait for the daily reset or use Local Qwen."
                )

            oversized = _request_exceeds_minute_limit(error_text)
            if oversized is not None:
                limit, requested = oversized
                raise RuntimeError(
                    f"This Groq request needs {requested:,} tokens, exceeding the per-minute limit of "
                    f"{limit:,} even when the quota is empty. The application kept the requested completion "
                    "budget unchanged to avoid truncating production JSON. Reduce the prompt/request size, "
                    "use Local Qwen, or use a Groq plan with a higher token limit."
                )

            wait = _rate_limit_wait(getattr(response, "headers", None))
            if attempt == _MAX_QUOTA_ATTEMPTS or wait > _MAX_QUOTA_WAIT_SECONDS:
                raise RuntimeError(
                    f"Groq per-minute rate limit remains active (retry in about {wait:.0f}s). "
                    "The original request budget was preserved; use Local Qwen if the quota does not reset."
                )
            print(f"[GROQ] per-minute limit reached; waiting {wait:.0f}s for quota (completion budget unchanged)", flush=True)
            time.sleep(wait + 1.0)

        if response.status_code == 429:
            raise RuntimeError("Groq rate limit reached; wait and retry.")
        if response.status_code >= 400:
            raise GroqAPIError(response.status_code, response.text)
        try:
            data = response.json()
            choice = data["choices"][0]
            finish_reason = str(choice.get("finish_reason", "") or "").strip().lower()
            if finish_reason == "length":
                raise RuntimeError(
                    "Groq completion was truncated (finish_reason=length); "
                    "the response was rejected instead of silently repairing it."
                )
            return str(choice["message"]["content"] or "")
        except RuntimeError:
            raise
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Groq returned an unexpected completion response.") from exc

    def check_connection(self) -> str:
        """Make one small authenticated chat request to verify key/model access."""
        return self._post(
            [{"role": "user", "content": "Reply with the text GROQ_API_OK."}],
            max_completion_tokens=128,
            temperature=0.0,
        ).strip()

    def generate_story(
        self,
        instruction: str,
        *,
        target_words: int = STORY_TARGET_WORDS,
        min_words: int = STORY_MIN_WORDS,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> str:
        if not str(instruction or "").strip():
            raise ValueError("A non-empty Groq story instruction is required.")
        if callable(progress_callback):
            progress_callback("Groq story", "generating complete story")
        system = (
            "You are a professional screenwriter. Write one complete cinematic short story in prose. "
            f"Target {int(target_words)} words; never return fewer than {int(min_words)} words. "
            "Return only the finished story, with no outline, notes, title or markdown. Keep a clear causal "
            "plot, developed scenes and a complete resolution. Follow every constraint in the request exactly: "
            "use only the characters it names or allows, never add another named or speaking character, and keep "
            "ages, appearance and who is only a voice. Put spoken lines in quotation marks, short and natural."
        )
        text = self._post(
            [{"role": "system", "content": system}, {"role": "user", "content": str(instruction)}],
            max_completion_tokens=int(GROQ_STORY_MAX_TOKENS),
            temperature=float(GROQ_STORY_TEMPERATURE),
        ).strip()
        if not text:
            raise RuntimeError("Groq returned an empty story.")
        words = len(re.findall(r"\S+", text))
        if words < int(min_words):
            # The film's length is set by its 36 shots, so a shorter story is still usable.
            print(f"[GROQ] story has {words} words, under the {int(min_words)}-word target; keeping it", flush=True)
        return text

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        response_schema: dict[str, Any] | None = None,
        call_name: str = "groq_json",
        max_completion: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        json_mode: bool = True,
        minimum_completion: int | None = None,
        disable_thinking: bool | None = None,
        creative: bool | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Groq's OpenAI-compatible chat API has no equivalent for these
        # Qwen-only presentation flags; shared StoryDirector calls pass them.
        del disable_thinking, creative, kwargs
        if not json_mode:
            raise ValueError("Groq _chat_json requires json_mode=True.")
        effective_temperature = float(
            GROQ_CONVERSION_TEMPERATURE if temperature is None else temperature
        )
        schema_text = ""
        if response_schema is not None:
            schema_text = "\nReturn only a JSON object matching this schema:\n" + json.dumps(
                response_schema, ensure_ascii=False, separators=(",", ":")
            )
        # Native JSON Schema mode already sends the schema through response_format.
        # Repeating the whole schema in the system prompt needlessly consumes TPM.
        messages = [
            {"role": "system", "content": str(system_prompt)},
            {"role": "user", "content": str(user_prompt)},
        ]
        fallback_messages = [
            {"role": "system", "content": str(system_prompt) + schema_text},
            {"role": "user", "content": str(user_prompt)},
        ]
        response_format: dict[str, Any] = {"type": "json_object"}
        if response_schema is not None:
            schema_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(call_name or "")).strip("_")[:64]
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name or "production_plan",
                    "strict": False,
                    "schema": response_schema,
                },
            }
        completion_budget = int(
            max_completion if max_completion is not None else GROQ_CONVERSION_MAX_COMPLETION_TOKENS
        )
        if completion_budget < 1:
            raise ValueError(f"Groq JSON completion budget must be positive, got {completion_budget}.")
        if minimum_completion is not None:
            required_completion = int(minimum_completion)
            if required_completion < 0:
                raise ValueError(
                    f"Groq JSON minimum completion must be non-negative, got {required_completion}."
                )
            if completion_budget < required_completion:
                raise ValueError(
                    f"Groq JSON completion budget {completion_budget} is below the required minimum "
                    f"{required_completion} for {call_name}."
                )
        try:
            content = self._post(
                messages,
                response_format=response_format,
                # StoryDirector owns a separate cap for the compact overview
                # and each four-scene shot batch. Honor that explicit stage cap.
                max_completion_tokens=completion_budget,
                temperature=effective_temperature,
                top_p=top_p,
                seed=seed,
            ).strip()
        except GroqAPIError as exc:
            # Fall back only when the API explicitly reports that this model
            # does not support JSON Schema. Invalid schemas and unrelated 400s
            # must remain visible instead of being hidden by JSON-object mode.
            error_text = exc.response_text.lower()
            mentions_schema = any(
                marker in error_text
                for marker in (
                    "json_schema",
                    "json schema",
                    "response_format",
                    "structured output",
                )
            )
            says_unsupported = any(
                marker in error_text
                for marker in (
                    "not supported",
                    "unsupported",
                    "does not support",
                    "not available for this model",
                )
            )
            if (
                response_format.get("type") != "json_schema"
                or exc.status_code != 400
                or not (mentions_schema and says_unsupported)
            ):
                raise
            response_format = {"type": "json_object"}
            content = self._post(
                fallback_messages,
                response_format=response_format,
                max_completion_tokens=completion_budget,
                temperature=effective_temperature,
                top_p=top_p,
                seed=seed,
            ).strip()
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content).strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Groq {call_name} returned invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Groq {call_name} must return a JSON object.")
        return parsed

    def convert_story(
        self,
        story: str,
        *,
        title: str = "",
        progress_callback: Callable[[str, str], None] | None = None,
        brief: str = "",
    ) -> ProductionPlan:
        from planner.story_director import StoryDirector

        if callable(progress_callback):
            progress_callback("Groq conversion", "building production JSON")
        return StoryDirector(backend=self).convert_story(
            story, title=title, progress_callback=progress_callback, brief=brief,
        )
