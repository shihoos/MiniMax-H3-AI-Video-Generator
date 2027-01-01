"""Groq provider for story generation and story-to-production conversion."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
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
# A director reply needs about this much (three directed shots plus a little reasoning). Below it the reply
# is cut off, so the director is told to ask for less in one request instead.
_MIN_JSON_COMPLETION = 2600
# Finished replies are kept so that a failed or interrupted conversion resumes without spending quota again.
_CACHE_ROOT = Path(__file__).resolve().parents[1] / "data" / "production" / "groq_cache"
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


def _signature(node: Any, defs: dict[str, Any]) -> str:
    """One JSON Schema node as a short type signature; a fraction of the size of the schema itself."""
    if not isinstance(node, dict):
        return "any"
    if "$ref" in node:
        return _signature(defs.get(str(node["$ref"]).rsplit("/", 1)[-1], {}), defs)
    for key in ("anyOf", "oneOf", "allOf"):
        if node.get(key):
            return "|".join(dict.fromkeys(_signature(item, defs) for item in node[key]))
    if "const" in node:
        return json.dumps(node["const"])
    if "enum" in node:
        return "|".join(json.dumps(value) for value in node["enum"])
    kind = node.get("type")
    if kind == "object" or "properties" in node:
        required = set(node.get("required", []))
        return "{" + ",".join(
            f"{name}{'*' if name in required else ''}:{_signature(value, defs)}"
            for name, value in node.get("properties", {}).items()
        ) + "}"
    if kind == "array":
        low, high = node.get("minItems"), node.get("maxItems")
        size = str(low) if low is not None and low == high else (f"<={high}" if high is not None else "")
        return f"[{_signature(node.get('items', {}), defs)}]{size}"
    if kind == "string":
        return f"str<={node['maxLength']}" if node.get("maxLength") else "str"
    return {"integer": "int", "number": "num", "boolean": "bool", "null": "null"}.get(str(kind), "any")


def _compact_contract(schema: dict[str, Any]) -> str:
    return (
        "\nReturn only one JSON object of this shape. * marks a required key; leave other keys out when they "
        "do not apply; str<=N is a string of at most N characters; [x]N is exactly N items; a|b means one of "
        "those values. Add no other keys.\n" + _signature(schema, schema.get("$defs", {}))
    )


def _prune(value: Any, node: Any, defs: dict[str, Any]) -> Any:
    """Drop keys the contract does not have; best-effort JSON mode sometimes adds one."""
    if not isinstance(node, dict):
        return value
    if "$ref" in node:
        node = defs.get(str(node["$ref"]).rsplit("/", 1)[-1], {})
    if isinstance(value, dict) and node.get("properties"):
        return {key: _prune(item, node["properties"][key], defs)
                for key, item in value.items() if key in node["properties"]}
    if isinstance(value, list) and "items" in node:
        return [_prune(item, node["items"], defs) for item in value]
    return value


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
    # The author brief is repeated in every request, so it is shortened to these lengths (characters).
    outline_brief_limit = 2400
    shot_brief_limit = 900
    # Send only what a request needs: empty character fields and absent cast members are left out.
    compact_payloads = True
    use_cache = True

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
        self._served_from_cache: set[str] = set()
        if not self.api_key:
            self.configuration_warning = "GROQ_API_KEY is not configured; Groq story generation and conversion are unavailable."
        elif not self.model:
            self.configuration_warning = "GROQ_MODEL is not configured; Groq story generation and conversion are unavailable."

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def fits(self, system: str, user: str, schema: dict, completion: int) -> bool:
        """Whether the prompt and the expected reply are likely to fit one minute's token allowance."""
        characters = len(system) + len(user) + len(_compact_contract(schema))
        return characters / _CHARS_PER_TOKEN + completion <= self.tokens_per_minute

    def _post(self, messages: list[dict[str, str]], *, response_format: dict[str, Any] | None = None,
              max_completion_tokens: int | None = None, temperature: float = 0.7,
              top_p: float | None = None, seed: int | None = None,
              completion_floor: int = _MIN_FITTED_COMPLETION) -> str:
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

        raised_cap = False
        attempt = 0
        while attempt < _MAX_QUOTA_ATTEMPTS:
            attempt += 1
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
            if response.status_code in (413, 429):

                over = _tokens_over_limit(getattr(response, "text", ""))
                if over:
                    fitted = int(payload["max_completion_tokens"]) - over - 200
                    if fitted < min(completion_floor, effective_completion_tokens):
                        raise GroqLimitError(
                            "This story is too long for your Groq per-minute token limit. Use Local Qwen, "
                            "shorten the story, or raise the limit in the Groq console.",
                            "REQUEST_TOO_LARGE",
                        )
                    print(f"[GROQ] request over the per-minute limit; completion cap lowered to {fitted}", flush=True)
                    payload["max_completion_tokens"] = fitted
                    continue
                if response.status_code == 413:
                    raise GroqAPIError(response.status_code, response.text)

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
                continue

            if response.status_code == 429:
                raise RuntimeError("Groq rate limit reached; wait and retry.")
            if response.status_code >= 400:
                raise GroqAPIError(response.status_code, response.text)
            try:
                data = response.json()
                choice = data["choices"][0]
                finish_reason = str(choice.get("finish_reason", "") or "").strip().lower()
                if finish_reason != "length":
                    return str(choice["message"]["content"] or "")
                used = int((data.get("usage") or {}).get("prompt_tokens") or 0)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise RuntimeError("Groq returned an unexpected completion response.") from exc
            # Cut off. If the minute's allowance still has room for a longer reply, ask once more with it.
            room = self.tokens_per_minute - used - 200
            if used and not raised_cap and room >= int(payload["max_completion_tokens"]) + 300:
                raised_cap = True
                payload["max_completion_tokens"] = room
                attempt = 0
                print(f"[GROQ] reply was cut off; asking again with room for {room} tokens", flush=True)
                continue
            raise GroqLimitError(
                "Groq completion was truncated (finish_reason=length); "
                "the response was rejected instead of silently repairing it.",
                "OUTPUT_TRUNCATED",
            )
        raise RuntimeError("Groq rate limit reached; wait and retry.")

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
        # JSON-object mode with a short type signature: the full JSON Schema cost about 1,800 of the
        # 8,000 tokens a minute on every shot request, which left too little room for the reply.
        contract = _compact_contract(response_schema) if response_schema is not None else ""
        messages = [
            {"role": "system", "content": str(system_prompt) + contract},
            {"role": "user", "content": str(user_prompt)},
        ]
        response_format: dict[str, Any] = {"type": "json_object"}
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
        key = hashlib.sha256(json.dumps(
            [self.base_url, self.model, messages, effective_temperature, top_p, seed], ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        cached = self._cache_read(key)
        if cached is not None:
            print(f"[GROQ] {call_name}: using the saved reply from an earlier run (no quota used)", flush=True)
            return cached
        # Size the reply to what is left of the minute before sending, instead of spending a refused request.
        left = int(self.tokens_per_minute - sum(len(m["content"]) for m in messages) / _CHARS_PER_TOKEN - 200)
        if _MIN_JSON_COMPLETION <= left < completion_budget:
            completion_budget = left
        content = self._post(
            messages,
            response_format=response_format,
            # StoryDirector owns a separate cap for the compact overview
            # and each shot batch. Honor that explicit stage cap.
            max_completion_tokens=completion_budget,
            temperature=effective_temperature,
            top_p=top_p,
            seed=seed,
            completion_floor=_MIN_JSON_COMPLETION,
        ).strip()
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content).strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Groq {call_name} returned invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Groq {call_name} must return a JSON object.")
        if response_schema is not None:
            parsed = _prune(parsed, response_schema, response_schema.get("$defs", {}))
        self._cache_write(key, parsed)
        return parsed

    def _cache_read(self, key: str) -> dict[str, Any] | None:
        # Served once per conversion: if the director rejects a reply and asks again, Groq is really asked.
        if not self.use_cache or os.getenv("H3_GROQ_CACHE", "1") == "0" or key in self._served_from_cache:
            return None
        self._served_from_cache.add(key)
        try:
            value = json.loads((_CACHE_ROOT / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def _cache_write(self, key: str, value: dict[str, Any]) -> None:
        self._served_from_cache.add(key)
        if not self.use_cache or os.getenv("H3_GROQ_CACHE", "1") == "0":
            return
        try:
            _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
            (_CACHE_ROOT / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # Saving a reply is a convenience; it must never fail a conversion.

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
