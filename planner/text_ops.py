"""Plain-string text helpers. No regex module is used anywhere in this project."""
from __future__ import annotations

from typing import Any, Iterable


def as_text(value: Any) -> str:
    return str(value if value is not None else "")


def collapse_ws(value: Any) -> str:
    return " ".join(as_text(value).split())


def collapse_ws_untrimmed(value: Any) -> str:
    text = as_text(value)
    if not text:
        return ""
    out: list[str] = []
    in_ws = False
    for char in text:
        if char.isspace():
            if not in_ws:
                out.append(" ")
                in_ws = True
        else:
            out.append(char)
            in_ws = False
    return "".join(out)


def collapse_horizontal_ws(value: Any) -> str:
    out: list[str] = []
    in_run = False
    for char in as_text(value):
        if char in " \t":
            if not in_run:
                out.append(" ")
                in_run = True
        else:
            out.append(char)
            in_run = False
    return "".join(out)


def collapse_newlines(value: Any) -> str:
    out: list[str] = []
    run = 0
    for char in as_text(value):
        if char == "\n":
            run += 1
            if run <= 2:
                out.append(char)
        else:
            run = 0
            out.append(char)
    return "".join(out)


def normalize_newlines(value: Any) -> str:
    return as_text(value).replace("\r\n", "\n").replace("\r", "\n")


def split_paragraph_parts(value: Any) -> list[str]:
    text = as_text(value)
    parts: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        if text[index] == "\n":
            cursor = index + 1
            newlines = 1
            last_newline = index
            while cursor < length and text[cursor].isspace():
                if text[cursor] == "\n":
                    newlines += 1
                    last_newline = cursor
                cursor += 1
            if newlines >= 2:
                parts.append(text[start:index])
                start = last_newline + 1
                index = start
                continue
        index += 1
    parts.append(text[start:])
    return parts


def split_paragraphs(value: Any) -> list[str]:
    return [part.strip() for part in split_paragraph_parts(value) if part.strip()]


def count_paragraph_separators(value: Any) -> int:
    text = as_text(value)
    count = 0
    index = 0
    length = len(text)
    while index < length:
        if text[index] == "\n":
            cursor = index + 1
            newlines = 1
            while cursor < length and text[cursor].isspace():
                if text[cursor] == "\n":
                    newlines += 1
                cursor += 1
            if newlines >= 2:
                count += 1
                while index < length and text[index].isspace():
                    if text[index] == "\n":
                        break
                    index += 1
        index += 1
    return count


def split_sentences_ws(value: Any) -> list[str]:
    text = as_text(value)
    parts: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index + 1 < length:
        if text[index] in ".!?" and text[index + 1].isspace():
            parts.append(text[start:index + 1])
            cursor = index + 1
            while cursor < length and text[cursor].isspace():
                cursor += 1
            start = cursor
            index = cursor
            continue
        index += 1
    parts.append(text[start:])
    return parts


def split_sentence_terminators(value: Any) -> list[str]:
    text = as_text(value)
    parts: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        if text[index] in ".!?":
            parts.append(text[start:index])
            while index < length and text[index] in ".!?":
                index += 1
            start = index
        else:
            index += 1
    parts.append(text[start:])
    return parts


def split_char_runs(value: Any, chars: str | set[str]) -> list[str]:
    text = as_text(value)
    delimiters = set(chars)
    parts: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        if text[index] in delimiters:
            parts.append(text[start:index])
            while index < length and text[index] in delimiters:
                index += 1
            start = index
        else:
            index += 1
    parts.append(text[start:])
    return parts


def split_lines(value: Any) -> list[str]:
    return as_text(value).split("\n")


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _is_token_char(char: str) -> bool:
    return _is_word_char(char) or char in "'’-"


def word_token_spans(value: Any) -> list[tuple[int, int, str]]:
    text = as_text(value)
    spans: list[tuple[int, int, str]] = []
    index = 0
    length = len(text)
    while index < length:
        if _is_token_char(text[index]):
            end = index
            while end < length and _is_token_char(text[end]):
                end += 1
            left = index
            right = end
            while left < right and not _is_word_char(text[left]):
                left += 1
            while right > left and not _is_word_char(text[right - 1]):
                right -= 1
            if left < right:
                spans.append((left, right, text[left:right]))
            index = end
        else:
            index += 1
    return spans


def word_tokens(value: Any) -> list[str]:
    return [token for _start, _end, token in word_token_spans(value)]


def word_count(value: Any) -> int:
    return len(word_token_spans(value))


def greedy_token_count(value: Any) -> int:
    text = as_text(value)
    count = 0
    index = 0
    length = len(text)
    while index < length:
        if _is_token_char(text[index]):
            count += 1
            while index < length and _is_token_char(text[index]):
                index += 1
        else:
            index += 1
    return count


def ascii_letter_count(value: Any) -> int:
    return sum(1 for char in as_text(value) if ("A" <= char <= "Z") or ("a" <= char <= "z"))


def non_whitespace_tokens(value: Any) -> list[str]:
    return as_text(value).split()


def digit_runs(value: Any) -> list[str]:
    text = as_text(value)
    runs: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index].isdigit():
            end = index
            while end < length and text[end].isdigit():
                end += 1
            runs.append(text[index:end])
            index = end
        else:
            index += 1
    return runs


def truncate_words(value: Any, maximum: int) -> str:
    text = as_text(value)
    spans = word_token_spans(text)
    if len(spans) <= maximum:
        return text
    return text[:spans[maximum - 1][1]].rstrip(" ,;:.") + "…"


def truncate_words_period(value: Any, maximum: int = 70) -> str:
    text = as_text(value)
    spans = word_token_spans(text)
    if len(spans) > maximum:
        text = text[:spans[maximum - 1][1]].rstrip(" ,;:.") + "."
    return collapse_ws(text)


def strip_trailing_chars(value: Any, chars: str) -> str:
    return as_text(value).rstrip(chars)


def strip_leading_chars(value: Any, chars: str) -> str:
    return as_text(value).lstrip(chars)


def sanitize_allowed(value: Any, allowed_chars: str | set[str], replacement: str = "_", strip_chars: str = "") -> str:
    allowed = set(allowed_chars)
    out: list[str] = []
    in_run = False
    for char in as_text(value):
        if char in allowed:
            out.append(char)
            in_run = False
        elif not in_run:
            out.append(replacement)
            in_run = True
    return "".join(out).strip(strip_chars)


def is_ascii_lower_alnum(char: str) -> bool:
    return ("a" <= char <= "z") or ("0" <= char <= "9")


def is_ascii_alnum(char: str) -> bool:
    return ("a" <= char <= "z") or ("A" <= char <= "Z") or ("0" <= char <= "9")


def identifier_slug(value: Any, allowed: str = "abcdefghijklmnopqrstuvwxyz0123456789_-", strip_chars: str = "_") -> str:
    return sanitize_allowed(as_text(value).casefold(), allowed, "_", strip_chars)


def path_slug(value: Any) -> str:
    return sanitize_allowed(as_text(value), "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-", "_", "._-")


def lower_slug(value: Any, strip_chars: str = "_") -> str:
    return sanitize_allowed(as_text(value).strip().casefold(), "abcdefghijklmnopqrstuvwxyz0123456789", "_", strip_chars)


def normalize_word_space(value: Any, *, casefold: bool = True, keep_underscore: bool = True) -> str:
    text = as_text(value)
    if casefold:
        text = text.casefold()
    out: list[str] = []
    in_run = False
    for char in text:
        keep = char.isalnum() or (keep_underscore and char == "_")
        if keep:
            out.append(char)
            in_run = False
        elif not in_run:
            out.append(" ")
            in_run = True
    return "".join(out).strip()


def normalize_ascii_phrase(value: Any, *, separator: str = " ") -> str:
    text = as_text(value).casefold()
    out: list[str] = []
    in_run = False
    for char in text:
        if ("a" <= char <= "z") or ("0" <= char <= "9"):
            out.append(char)
            in_run = False
        elif not in_run:
            out.append(separator)
            in_run = True
    return "".join(out).strip(separator)


def find_quote_spans(text: Any, *, include_single: bool = True) -> list[dict[str, Any]]:
    value = as_text(text)
    spans: list[dict[str, Any]] = []
    index = 0
    length = len(value)

    def add(full_start: int, full_end: int, start: int, end: int) -> None:
        spans.append({
            "full_start": full_start,
            "full_end": full_end,
            "content_start": start,
            "content_end": end,
            "content": value[start:end],
        })

    while index < length:
        char = value[index]
        if char in ('"', '“', '‘'):
            closer = {'"': '"', '“': '”', '‘': '’'}[char]
            end = value.find(closer, index + 1)
            newline = value.find("\n", index + 1)
            if end > index + 1 and (newline < 0 or end < newline):
                add(index, end + 1, index + 1, end)
                index = end + 1
                continue
        elif include_single and char == "'":
            previous = value[index - 1] if index > 0 else ""
            if not previous or not _is_word_char(previous):
                end = value.find("'", index + 1)
                newline = value.find("\n", index + 1)
                after = value[end + 1] if end >= 0 and end + 1 < length else ""
                if (
                    end > index + 1
                    and (newline < 0 or end < newline)
                    and (not after or not _is_word_char(after))
                ):
                    add(index, end + 1, index + 1, end)
                    index = end + 1
                    continue
        index += 1
    return spans


def _valid_speaker_label(label: str) -> bool:
    tokens = label.split()
    if not tokens or len(tokens) > 5:
        return False
    for token in tokens:
        if not token or not ("A" <= token[0] <= "Z"):
            return False
        for char in token[1:]:
            if not (_is_word_char(char) or char in ".'’-"):
                return False
    return True


def find_screenplay_label_spans(
    text: Any,
    *,
    allow_brackets: bool = False,
    colon_only: bool = False,
    dashes: bool = False,
    dash_only: bool = False,
    content_can_start_space: bool = False,
) -> list[dict[str, Any]]:
    value = as_text(text)
    spans: list[dict[str, Any]] = []
    line_start = 0
    for line in value.split("\n"):
        line_end = line_start + len(line)
        raw = line
        stripped = raw.strip()
        leading = len(raw) - len(raw.lstrip(" \t"))
        trailing = len(raw) - len(raw.rstrip(" \t"))
        content_start = line_start + leading
        content_end = line_end - trailing
        body = raw[leading:len(raw) - trailing if trailing else len(raw)]
        if not body:
            line_start = line_end + 1
            continue
        if dash_only:
            if body[0] in "—–":
                content = body[1:].strip()
                if content:
                    cstart = value.find(content, content_start + 1, content_end)
                    spans.append({
                        "full_start": line_start, "full_end": line_end,
                        "label_start": line_start, "label_end": line_start,
                        "content_start": cstart, "content_end": cstart + len(content),
                        "label": "", "content": content,
                    })
            line_start = line_end + 1
            continue
        label = ""
        content = ""
        label_start = content_start
        content_offset = None
        if allow_brackets and body.startswith("[") and "]" in body:
            close = body.find("]")
            candidate = body[1:close]
            remainder = body[close + 1:]
            if remainder.startswith(":"):
                label = candidate.strip()
                after = remainder[1:].lstrip(" \t")
                content = after.rstrip(" \t")
                label_start = content_start + 1
                content_offset = content_start + close + 1 + (len(remainder[1:]) - len(remainder[1:].lstrip(" \t")))
        if not label:
            if colon_only:
                separator_index = body.find(":")
                if separator_index < 0:
                    line_start = line_end + 1
                    continue
                label_part = body[:separator_index]
                rest = body[separator_index + 1:]
                if not content_can_start_space and rest and rest[0] in " \t":
                    pass
                label = label_part.strip()
                if not allow_brackets:
                    content = rest.strip()
                else:
                    content = rest.strip()
                content_offset = content_start + body.find(":") + 1 + (len(rest) - len(rest.lstrip(" \t")))
            else:
                separator_index = -1
                for idx, char in enumerate(body):
                    if char == ":" or (not colon_only and char in "—–"):
                        separator_index = idx
                        break
                if separator_index < 0:
                    line_start = line_end + 1
                    continue
                label = body[:separator_index].strip()
                rest = body[separator_index + 1:]
                content = rest.strip()
                content_offset = content_start + separator_index + 1 + (len(rest) - len(rest.lstrip(" \t")))
        if not label or not content or not _valid_speaker_label(label):
            line_start = line_end + 1
            continue
        if content_offset is None:
            content_offset = value.find(content, content_start, content_end)
        spans.append({
            "full_start": line_start, "full_end": line_end,
            "label_start": label_start, "label_end": label_start + len(label),
            "content_start": content_offset, "content_end": content_offset + len(content),
            "label": label, "content": content,
        })
        line_start = line_end + 1
    return spans


def find_flexible_phrase(text: Any, phrase: Any, *, ignore_case: bool = True) -> tuple[int, int, str] | None:
    source = as_text(text)
    parts = as_text(phrase).split()
    if not parts:
        return None
    hay = source.casefold() if ignore_case else source
    needles = [part.casefold() if ignore_case else part for part in parts]
    length = len(hay)
    first = needles[0]
    start = 0
    while True:
        pos = hay.find(first, start)
        if pos < 0:
            return None
        cursor = pos + len(first)
        matched = True
        for part in needles[1:]:
            ws_start = cursor
            while cursor < length and hay[cursor].isspace():
                cursor += 1
            if cursor == ws_start or not hay.startswith(part, cursor):
                matched = False
                break
            cursor += len(part)
        if matched:
            return pos, cursor, source[pos:cursor]
        start = pos + 1


def strip_code_fence(text: Any, *, allow_json_label: bool = True) -> str:
    value = as_text(text).strip()
    lower = value.lower()
    if lower.startswith("```"):
        value = value[3:]
        if allow_json_label and value[:4].lower() == "json":
            value = value[4:]
        value = value.lstrip()
    if value.endswith("```"):
        value = value[:-3].rstrip()
    return value.strip()


def strip_think_blocks(text: Any) -> str:
    value = as_text(text).strip()
    lower = value.lower()
    while True:
        start = lower.find("<think>")
        if start < 0:
            break
        end = lower.find("</think>", start + 7)
        if end < 0:
            break
        value = (value[:start] + value[end + 8:]).strip()
        lower = value.lower()
    lower = value.lower()
    start = lower.find("<think>")
    if start >= 0:
        value = value[:start].strip()
    return value


def contains_think_tag(text: Any) -> bool:
    return "<think>" in as_text(text).lower()


def first_json_object(content: Any) -> str | None:
    text = as_text(content)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    return text[start:end + 1]


def strip_orphan_space_before_period(value: Any) -> str:
    chars = list(as_text(value))
    out: list[str] = []
    index = 0
    length = len(chars)
    while index < length:
        if chars[index].isspace():
            cursor = index
            while cursor < length and chars[cursor].isspace():
                cursor += 1
            if cursor < length and chars[cursor] == "." and (cursor + 1 == length or chars[cursor + 1].isspace()):
                out.append(".")
                index = cursor + 1
                continue
        out.append(chars[index])
        index += 1
    return "".join(out)


def is_emoji_pictograph(char: str) -> bool:
    code = ord(char)
    return (
        0x1F000 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or 0x2B00 <= code <= 0x2BFF
        or code in {0xFE0F, 0x200D}
    )


def strip_emoji_pictographs(value: Any) -> str:
    return "".join(char for char in as_text(value) if not is_emoji_pictograph(char))


def strip_emphasis_marker(value: Any, marker: str = "*") -> str:
    text = as_text(value)
    if len(marker) != 1:
        return text
    # Double marker first, then single marker with word-boundary guards.
    out: list[str] = []
    index = 0
    length = len(text)
    double = marker + marker
    while index < length:
        if text.startswith(double, index):
            newline = text.find("\n", index + 2)
            close = text.find(double, index + 2)
            if close > index + 2 and (newline < 0 or close < newline) and marker not in text[index + 2:close]:
                out.append(text[index + 2:close])
                index = close + 2
                continue
        out.append(text[index])
        index += 1
    text = "".join(out)
    out = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] == marker:
            prev = text[index - 1] if index > 0 else ""
            prev_bad = bool(prev) and (_is_word_char(prev) or prev == marker)
            if not prev_bad:
                newline = text.find("\n", index + 1)
                close = text.find(marker, index + 1)
                if close > index + 1 and (newline < 0 or close < newline) and marker not in text[index + 1:close]:
                    after = text[close + 1] if close + 1 < length else ""
                    if not (after and (_is_word_char(after) or after == marker)):
                        out.append(text[index + 1:close])
                        index = close + 1
                        continue
        out.append(text[index])
        index += 1
    return "".join(out)


def strip_markdown_emphasis(value: Any, *, single_star: bool = True, double_star: bool = True) -> str:
    return strip_emphasis_marker(value, "*")

def trim_to_last_sentence(value: Any) -> str:
    text = normalize_newlines(value).strip()
    closers = set("\"'\u2019\u201d\u00bb)]")
    last_end = -1
    index = 0
    length = len(text)
    while index < length:
        if text[index] in ".!?":
            cursor = index + 1
            while cursor < length and text[cursor] in closers:
                cursor += 1
            if cursor == length or text[cursor].isspace():
                last_end = cursor
        index += 1
    if last_end < 0:
        return ""
    return text[:last_end].strip()


def ends_cleanly(value: Any) -> bool:
    text = as_text(value).rstrip()
    if not text:
        return False
    closers = set("\"'\u2019\u201d\u00bb\u203a)]}")
    index = len(text) - 1
    while index >= 0 and text[index] in closers:
        index -= 1
    return index >= 0 and text[index] in ".!?"


def is_none_like(value: Any) -> bool:
    text = as_text(value)
    index = 0
    while index < len(text) and text[index] in " \t\r\n*_`\"'([":
        index += 1
    low = text[index:].casefold()
    for prefix in ("none", "n/a", "na", "nil", "not applicable"):
        if low.startswith(prefix):
            rest = low[len(prefix):]
            if not rest or not (rest[0].isalnum() or rest[0] == "_"):
                return True
    if low.startswith("no"):
        rest = low[2:]
        if rest and rest[0] in " \t":
            words = word_tokens(rest)
            allowed_modifiers = {
                "material", "significant", "relevant", "personal", "family",
                "named", "key", "physical", "specific",
            }
            position = 0
            while position < len(words) and words[position] in allowed_modifiers:
                position += 1
            if position < len(words):
                target = words[position]
                targets = {
                    "relationship", "relationships", "entity", "entities",
                    "object", "objects", "prop", "props", "evidence",
                }
                if target in targets:
                    return True
    return False


def read_semver(value: Any) -> bool:
    text = as_text(value).strip()
    parts = text.split(".")
    return (
        len(parts) == 3
        and all(part.isdigit() and part != "" for part in parts)
        and all(part.isascii() for part in parts)
    )


def read_numeric_version(value: Any) -> bool:
    parts = as_text(value).strip().split(".")
    return bool(parts) and all(part.isdigit() and part != "" for part in parts)


def cuda_tag_digits(value: Any) -> str | None:
    text = as_text(value).strip().lower()
    if len(text) == 5 and text.startswith("cu") and text[2:].isdigit():
        return text[2:]
    return None


def parse_word_prefix_key(line: str) -> tuple[str, str] | None:
    if ":" not in line:
        return None
    key, value = line.split(":", 1)
    if not key or any(not (("A" <= c <= "Z") or c == "_") for c in key):
        return None
    return key, value.strip()


def trailing_digits(value: Any) -> int | None:
    text = as_text(value)
    end = len(text)
    start = end
    while start > 0 and text[start - 1].isdigit():
        start -= 1
    return int(text[start:end]) if start < end else None


def find_scene_markers(text: Any) -> list[dict[str, Any]]:
    """Parse structural [[SCENE_NN]] marker lines without regex."""
    value = as_text(text)
    markers: list[dict[str, Any]] = []
    line_start = 0
    length = len(value)
    while line_start <= length:
        line_end = value.find("\n", line_start)
        if line_end < 0:
            line_end = length
        line = value[line_start:line_end]
        pos = 0
        while pos < len(line) and line[pos] in " \t":
            pos += 1
        prefix = "[[SCENE_"
        if line.startswith(prefix, pos):
            digits_start = pos + len(prefix)
            digits_end = digits_start + 2
            if (
                digits_end + 2 <= len(line)
                and line[digits_start:digits_end].isdigit()
                and line[digits_end:digits_end + 2] == "]]"
            ):
                after = digits_end + 2
                cursor = after
                while cursor < len(line) and line[cursor] in " \t":
                    cursor += 1
                if cursor == len(line):
                    marker_end = line_end + 1 if line_end < length else line_end
                    markers.append({
                        "start": line_start,
                        "end": marker_end,
                        "number": int(line[digits_start:digits_end]),
                    })
                elif cursor > after:
                    # Marker followed by spaces/tabs then same-line prose; marker match
                    # consumes only whitespace, not the prose.
                    markers.append({
                        "start": line_start,
                        "end": line_start + cursor,
                        "number": int(line[digits_start:digits_end]),
                    })
        if line_end >= length:
            break
        line_start = line_end + 1
    return markers


HONORIFICS = ("Dr", "Mr", "Mrs", "Ms", "Prof", "Capt", "Cmdr", "Lt", "Sgt", "St", "Rev", "Hon", "Sr", "Jr")
ATTRIBUTION_VERBS = {
    "said", "say", "says", "asked", "asks", "replied", "replies", "whispered", "whispers",
    "shouted", "shouts", "screamed", "screams", "muttered", "mutters", "answered", "answers",
    "warned", "warns", "told", "tells", "cried", "cries", "yelled", "yells", "barked",
    "barks", "called", "calls", "snapped", "snaps", "continued", "continues", "declared",
    "declares",
}


def protect_honorifics(text: Any, marker: str = "\u2024") -> str:
    value = as_text(text)
    out: list[str] = []
    index = 0
    length = len(value)
    while index < length:
        matched = False
        for honorific in HONORIFICS:
            word = honorific + "."
            if value.startswith(word, index):
                prev = value[index - 1] if index > 0 else ""
                after_index = index + len(word)
                after = value[after_index] if after_index < length else ""
                if (not prev or not _is_word_char(prev)) and after.isspace():
                    out.append(honorific + marker)
                    index = after_index
                    matched = True
                    break
        if not matched:
            out.append(value[index])
            index += 1
    return "".join(out)


def _starts_attribution(text: str, pos: int) -> bool:
    length = len(text)
    cursor = pos
    # One or two capitalized name words.
    words = 0
    while words < 2 and cursor < length and "A" <= text[cursor] <= "Z":
        cursor += 1
        while cursor < length and (_is_word_char(text[cursor]) or text[cursor] in ".'’-"):
            cursor += 1
        words += 1
        space_start = cursor
        while cursor < length and text[cursor].isspace():
            cursor += 1
        if cursor == space_start:
            return False
        # If the next word is attribution verb, test it; otherwise allow second name word.
        verb_start = cursor
        if verb_start < length and text[verb_start].isalpha():
            end = verb_start
            while end < length and text[end].isalpha():
                end += 1
            verb = text[verb_start:end].casefold()
            if verb in ATTRIBUTION_VERBS:
                after_verb = end
                window = text[after_verb:after_verb + 32]
                cut = len(window)
                for idx, char in enumerate(window):
                    if char in ".!?\n":
                        cut = idx
                        break
                window = window[:cut]
                return any(char in window for char in '"“‘')
        if words == 1:
            continue
        return False
    return False


def split_protected_sentences(paragraph: Any, marker: str = "\u2024") -> list[str]:
    protected = protect_honorifics(paragraph, marker)
    parts: list[str] = []
    start = 0
    index = 0
    length = len(protected)
    closers = set('"\u201d\u2019\'')
    while index < length:
        if protected[index].isspace():
            ws_start = index
            prev = protected[ws_start - 1] if ws_start > 0 else ""
            valid_prev = prev in ".!?"
            close_scan = ws_start - 1
            if not valid_prev and prev in closers:
                close_scan -= 1
                if close_scan >= 0 and protected[close_scan] in ".!?":
                    valid_prev = True
            if valid_prev:
                cursor = ws_start
                while cursor < length and protected[cursor].isspace():
                    cursor += 1
                if cursor < length and (
                    ("A" <= protected[cursor] <= "Z") or protected[cursor] in '"\u201c\u2018'
                ):
                    if not _starts_attribution(protected, cursor):
                        parts.append(protected[start:ws_start].replace(marker, "."))
                        start = cursor
                        index = cursor
                        continue
            index = ws_start + 1
            continue
        index += 1
    parts.append(protected[start:].replace(marker, "."))
    return [part.strip() for part in parts if part.strip()]


def dialogue_key(value: Any) -> str:
    text = as_text(value)
    tokens: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if _is_word_char(text[index]):
            start = index
            while index < length and _is_word_char(text[index]):
                index += 1
            token = text[start:index]
            while index + 1 < length and text[index] == "'" and _is_word_char(text[index + 1]):
                index += 1
                part_start = index
                while index < length and _is_word_char(text[index]):
                    index += 1
                token += "'" + text[part_start:index]
            tokens.append(token)
        else:
            index += 1
    return " ".join(tokens)


def scene_id_from_shot_id(shot_id: Any) -> str:
    text = as_text(shot_id)
    marker = "_shot_"
    position = text.find(marker)
    if position < 0:
        return ""
    candidate = text[:position]
    prefix = "scene_"
    if not candidate.startswith(prefix):
        return ""
    digits = candidate[len(prefix):]
    if not digits or not all(char.isdigit() for char in digits):
        return ""
    return candidate


def trailing_dialogue_number(value: Any) -> int | None:
    text = as_text(value)
    marker = text.rfind("_d")
    if marker < 0 or marker + 2 >= len(text):
        return None
    digits = text[marker + 2:]
    if not digits.isdigit():
        return None
    return int(digits)


ABBREVIATION_TOKENS = (
    "Dr.", "Mr.", "Mrs.", "Ms.", "Miss.", "Prof.", "Capt.", "Cmdr.", "Lt.", "Col.", "Gen.",
    "Sgt.", "St.", "Jr.", "Sr.", "Vs.", "Etc.", "E.g.", "I.e.",
)


def protect_abbreviations(text: Any, marker: str = "<dot>") -> str:
    value = as_text(text)
    out: list[str] = []
    index = 0
    length = len(value)
    tokens = sorted(ABBREVIATION_TOKENS, key=len, reverse=True)
    while index < length:
        matched = False
        prev = value[index - 1] if index > 0 else ""
        if not prev or not _is_word_char(prev):
            segment = value[index:index + 6].lower()
            for token in tokens:
                if segment.startswith(token.lower()):
                    out.append(value[index:index + len(token) - 1] + marker)
                    index += len(token)
                    matched = True
                    break
        if not matched:
            out.append(value[index])
            index += 1
    return "".join(out)


def parse_release_version(text: Any) -> str | None:
    value = as_text(text)
    marker = "release "
    position = value.find(marker)
    if position < 0:
        return None
    rest = value[position + len(marker):]
    digits = ""
    dots = 0
    for char in rest:
        if char.isdigit():
            digits += char
        elif char == "." and digits and not digits.endswith("."):
            digits += char
            dots += 1
        else:
            break
    digits = digits.rstrip(".")
    if "." not in digits:
        return None
    parts = digits.split(".")
    if len(parts) >= 2 and all(part.isdigit() and part for part in parts[:2]):
        return ".".join(parts[:2])
    return None


def is_hex_string(value: Any, length: int, *, allow_upper: bool = False) -> bool:
    text = as_text(value)
    if len(text) != length:
        return False
    allowed = "0123456789abcdef" + ("ABCDEF" if allow_upper else "")
    return all(char in allowed for char in text)


def pyvenv_include_system_site_false(text: Any) -> bool:
    for line in as_text(text).splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().lower() == "include-system-site-packages" and value.strip().lower() == "false":
            return True
    return False
