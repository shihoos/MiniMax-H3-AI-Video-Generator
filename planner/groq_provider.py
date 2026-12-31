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
    setting,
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


# A 429 retry waits for Groq's quota window to reset and resends the same request.
# Token budgets come from configs/runtime_versions.yaml. The one exception: a request
# larger than a whole minute's limit can never be accepted, so its completion cap is
# lowered just enough to fit.
_MAX_QUOTA_ATTEMPTS = 6
_MAX_QUOTA_WAIT_SECONDS = 120.0
_MIN_FITTED_COMPLETION = 1200
# Measured on a refused request: schema-heavy JSON runs at about 2.9 characters per token.
_CHARS_PER_TOKEN = 2.9


class GroqLimitError(RuntimeError):
    """A request that can only succeed if it asks for less."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


def _lean_schema(node: Any) -> Any:
    """The schema without its "default" notes: they count against the quota and Python applies them anyway."""
    if isinstance(node, dict):
        return {key: _lean_schema(value) for key, value in node.items()
                if not (key == "default" and not isinstance(value, dict))}
    if isinstance(node, list):
        return [_lean_schema(item) for item in node]
    return node


def _tokens_over_limit(body: str) -> int:
    """How far one request is above the tokens-per-minute limit (0 if it fits in an empty minute)."""
    match = re.search(r"tokens per minute.*?Limit ([\d,]+).*?Requested ([\d,]+)", str(body), re.IGNORECASE | re.DOTALL)
    if not match:
        return 0
    limit, requested = (int(value.replace(",", "")) for value in match.groups())
    return max(0, requested - limit)


def _parse_quota_wait(value: Any) -> float | None:
    """Parse Groq durations such as ``7.66s`` or ``2m59.56s``."""
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        seconds = -1.0
    if seconds >= 0:
        return seconds

    parts = list(re.finditer(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", raw))
    if not parts or "".join(match.group(0).replace(" ", "") for match in parts) != raw.replace(" ", ""):
        return None
    scales = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(match.group(1)) * scales[match.group(2)] for match in parts)


def _quota_wait_seconds(headers: Any) -> float:
    """Use Retry-After, then Groq's token-window reset header."""
    normalized = {
        str(key).strip().lower(): value
        for key, value in (headers or {}).items()
    }
    for name in ("retry-after", "x-ratelimit-reset-tokens"):
        parsed = _parse_quota_wait(normalized.get(name))
        if parsed is not None:
            return parsed
    return 30.0


def _is_daily_quota_error(body: str) -> bool:
    """Identify daily quota exhaustion so it is not retried as a per-minute 429."""
    message = str(body or "").lower()
    return (
        "daily quota" in message
        or "daily limit" in message
        or "per day" in message
        or bool(re.search(r"\b(?:rpd|tpd)\b", message))
    )


class GroqProvider:
    """OpenAI-compatible Groq client; no separate planning architecture."""

    # Requested together, the batches would only queue behind the same per-minute quota and use up retries.
    supports_parallel_batches = False
    supports_sequential_continuity = True
    scenes_per_shot_batch = 2
    reply_attempts = 2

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
        self.tokens_per_minute = int(setting("groq.tokens_per_minute"))
        self.configuration_warning = ""
        if not self.api_key:
            self.configuration_warning = "GROQ_API_KEY is not configured; Groq story generation and conversion are unavailable."
        elif not self.model:
            self.configuration_warning = "GROQ_MODEL is not configured; Groq story generation and conversion are unavailable."

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def fits(self, system: str, user: str, schema: dict, completion: int) -> bool:
        """Whether the prompt and the expected reply are likely to fit one minute's token allowance."""
        characters = len(system) + len(user) + len(json.dumps(_lean_schema(schema), separators=(",", ":")))
        return characters / _CHARS_PER_TOKEN + completion <= self.tokens_per_minute

    def _post(self, messages: list[dict[str, str]], *, response_format: dict[str, Any] | None = None,
              max_completion_tokens: int | None = None, temperature: float = 0.7,
              top_p: float | None = None, seed: int | None = None) -> str:
        if not self.available:
            raise RuntimeError(self.configuration_warning or "Groq is not configured.")
        effective_completion_tokens = (
            GROQ_CONVERSION_MAX_COMPLETION_TOKENS
            if max_completion_tokens is None
            else int(max_completion_tokens)
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_completion_tokens": int(effective_completion_tokens),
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
            retryable = response.status_code in (500, 502, 503, 504) or (
                response.status_code == 400 and "json_validate_failed" in str(getattr(response, "text", ""))
            )
            if retryable and attempt < 3:
                print(f"[GROQ] temporary HTTP {response.status_code}; sending the request again", flush=True)
                time.sleep(2.0 * attempt)
                continue
            if response.status_code not in (413, 429):
                break

            over = _tokens_over_limit(getattr(response, "text", ""))
            if over:
                fitted = int(payload["max_completion_tokens"]) - over - 200
                if fitted < min(_MIN_FITTED_COMPLETION, effective_completion_tokens):
                    raise GroqLimitError(
                        "This story is too long for your Groq per-minute token limit. Use Local Qwen, "
                        "shorten the story, or raise the limit in the Groq console.",
                        "REQUEST_TOO_LARGE",
                    )
                print(f"[GROQ] request over the per-minute limit; completion cap lowered to {fitted}", flush=True)
                payload["max_completion_tokens"] = fitted
                continue
            if response.status_code == 413:
                break

            error_text = str(getattr(response, "text", "") or "")
            if _is_daily_quota_error(error_text):
                raise RuntimeError(
                    "Groq's daily quota for this model is exhausted. Wait for the daily reset or use Local Qwen."
                )

            wait = _quota_wait_seconds(getattr(response, "headers", None))
            if attempt == _MAX_QUOTA_ATTEMPTS or wait > _MAX_QUOTA_WAIT_SECONDS:
                raise RuntimeError(
                    f"Groq per-minute rate limit remains active (retry in about {wait:.0f}s). "
                    "The original request and runtime-configured completion budget were preserved; "
                    "wait for the quota window to reset and try again."
                )
            print(
                f"[GROQ] per-minute limit reached; waiting {wait:.2f}s for quota "
                "(request and completion budget unchanged)",
                flush=True,
            )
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
                raise GroqLimitError(
                    "Groq completion was truncated (finish_reason=length); "
                    "the response was rejected instead of silently repairing it.",
                    "OUTPUT_TRUNCATED",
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
            f"Target {int(target_words)} words; never return fewer than {int(min_words)} words and never more than "
            f"{int(target_words) + 200}. The story becomes a film of about three minutes: use at most 30 spoken lines, "
            "each at most 12 words, and no more than 300 spoken words in total. "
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
        if response_schema is not None:
            response_schema = _lean_schema(response_schema)
        schema_text = ""
        if response_schema is not None:
            schema_text = "\nReturn only a JSON object matching this schema:\n" + json.dumps(
                response_schema, ensure_ascii=False, separators=(",", ":")
            )
        # Native JSON Schema mode sends the schema through response_format;
        # only the JSON-object fallback needs the schema repeated in the prompt.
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
