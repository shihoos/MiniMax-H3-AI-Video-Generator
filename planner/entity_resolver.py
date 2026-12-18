from __future__ import annotations

import re


class EntityResolver:
    """Exact-only identity resolver over a Qwen-authored character roster.

    Identity binding accepts only:
      1. an exact Qwen-authored ``character_id``;
      2. an exact canonical name;
      3. an exact explicit Qwen-authored alias.

    The resolver never derives first names, surnames, call signs, titleless
    variants, initialisms or prose-based identities. It also never invents or
    extends the roster.
    """

    PRONOUNS = {
        "i", "me", "my", "mine", "you", "your", "he", "him", "his", "she",
        "her", "hers", "it", "its", "we", "us", "our", "ours", "they", "them",
        "their", "theirs", "this", "that", "these", "those",
    }

    @classmethod
    def normalize(cls, value: str) -> str:
        """Whitespace/case normalization used for exact identity keys only."""
        return re.sub(r"\s+", " ", str(value or "").strip()).casefold()

    @classmethod
    def _character_payloads(cls, characters) -> list[dict]:
        payloads = []
        for item in characters or []:
            if isinstance(item, dict):
                payloads.append(item)
            elif hasattr(item, "to_dict"):
                try:
                    value = item.to_dict()
                except Exception:
                    continue
                if isinstance(value, dict):
                    payloads.append(value)
        return payloads

    @classmethod
    def _explicit_aliases(cls, item: dict) -> list[str]:
        profile = item.get("identity_profile") if isinstance(item.get("identity_profile"), dict) else {}
        raw: list[str] = []
        for source in (
            item.get("semantic_aliases"),
            profile.get("semantic_aliases"),
            item.get("aliases"),
        ):
            if source is None:
                continue
            if isinstance(source, str):
                raw.append(source)
            elif isinstance(source, (list, tuple, set)):
                raw.extend(source)
        aliases: list[str] = []
        seen: set[str] = set()
        canonical_key = cls.normalize(item.get("name", ""))
        for value in raw:
            text = re.sub(r"\s+", " ", str(value or "")).strip()
            key = cls.normalize(text)
            if not key or key == canonical_key or key in cls.PRONOUNS or key in seen:
                continue
            seen.add(key)
            aliases.append(text)
        return aliases

    @classmethod
    def build_character_alias_map(cls, characters) -> dict[str, str]:
        """Map exact canonical names and explicit Qwen aliases to canonical names."""
        payloads = cls._character_payloads(characters)
        canonical_by_key: dict[str, str] = {}
        alias_owners: dict[str, set[str]] = {}
        for item in payloads:
            name = str(item.get("name", "") or "").strip()
            key = cls.normalize(name)
            if not key:
                continue
            canonical_by_key.setdefault(key, name)
            character_id = str(item.get("character_id", "") or item.get("id", "") or "").strip()
            if character_id:
                alias_owners.setdefault(cls.normalize(character_id), set()).add(key)
            for alias in cls._explicit_aliases(item):
                alias_owners.setdefault(cls.normalize(alias), set()).add(key)
        aliases = dict(canonical_by_key)
        for alias, owners in alias_owners.items():
            if len(owners) != 1 or alias in canonical_by_key:
                continue
            aliases[alias] = next(iter(owners))
        return aliases

    @classmethod
    def character_display_alias_map(cls, characters) -> dict[str, str]:
        """Return normalized exact key -> canonical display spelling for a roster."""
        payloads = cls._character_payloads(characters)
        display_by_norm: dict[str, str] = {}
        for item in payloads:
            name = str(item.get("name", "") or "").strip()
            key = cls.normalize(name)
            if key and key not in display_by_norm:
                display_by_norm[key] = name
        result: dict[str, str] = {}
        for alias, canonical_key in cls.build_character_alias_map(payloads).items():
            result[alias] = display_by_norm.get(canonical_key, canonical_key)
        for key, display in display_by_norm.items():
            result[key] = display
        return result

    @classmethod
    def character_identity_index(cls, characters) -> dict[str, object]:
        """Build exact lookup tables for character IDs, canonical names and explicit aliases."""
        payloads = cls._character_payloads(characters)
        by_display: dict[str, dict] = {}
        by_key: dict[str, dict] = {}
        for item in payloads:
            name = str(item.get("name", "") or "").strip()
            if not name:
                continue
            key = cls.normalize(name)
            by_display[key] = item
            by_key.setdefault(key, item)
            character_id = str(item.get("character_id", "") or item.get("id", "") or "").strip()
            if character_id:
                by_key.setdefault(character_id, item)
                by_key.setdefault(cls.normalize(character_id), item)
            for alias in cls._explicit_aliases(item):
                alias_key = cls.normalize(alias)
                if alias_key and alias_key not in by_key:
                    by_key[alias_key] = item
        return {"by_key": by_key, "by_display": by_display, "alias_map": cls.character_display_alias_map(payloads)}

    @classmethod
    def resolve_character_item(cls, value, characters):
        """Resolve an exact character_id, canonical name or explicit alias."""
        text = str(value or "").strip()
        if not text:
            return None
        index = cls.character_identity_index(characters)
        by_key = index["by_key"]
        if text in by_key:
            return by_key[text]
        return by_key.get(cls.normalize(text))

    @classmethod
    def resolve_character_name(cls, value, characters, alias_map: dict[str, str] | None = None) -> str | None:
        """Resolve an exact identity key to the canonical display name, else None."""
        item = cls.resolve_character_item(value, characters)
        if item is not None:
            return str(item.get("name", "") or "").strip() or None
        text = str(value or "").strip()
        if not text:
            return None
        aliases = alias_map if alias_map is not None else cls.character_display_alias_map(characters)
        return aliases.get(text) or aliases.get(cls.normalize(text))
