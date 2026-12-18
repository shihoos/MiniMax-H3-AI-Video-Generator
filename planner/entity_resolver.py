from __future__ import annotations

import re
class EntityResolver:
    """
    Deterministic-first character entity resolver.

    Important design rule:
        the resolver NEVER invents the character roster.

    The production roster supplied by Qwen or deterministic extraction
    remains authoritative. This module only resolves references TO that
    approved roster.

    Resolution order:
        1. exact canonical
        2. unique first name
        3. unique full final-name pair
        4. unresolved references remain unresolved for Director-level semantic handling

    The resolver deliberately has no live Qwen dependency. Semantic decisions
    are owned and telemetried by QwenDirector; this class only performs
    deterministic identity binding against an already-approved roster.
    """

    PRONOUNS = {
        "i",
        "me",
        "my",
        "mine",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "it",
        "its",
        "we",
        "us",
        "our",
        "ours",
        "they",
        "them",
        "their",
        "theirs",
        "this",
        "that",
        "these",
        "those",
    }

    GENERIC_REFERENCES = {
        "the man",
        "the woman",
        "the person",
        "the doctor",
        "the scientist",
        "the captain",
        "the detective",
        "the soldier",
        "the officer",
        "the guard",
        "the stranger",
        "someone",
        "somebody",
        "everyone",
        "nobody",
    }

    GENERIC_ROLE_ALIASES = {
        "man", "woman", "boy", "girl", "child", "person",
        "doctor", "scientist", "guard", "officer", "soldier",
        "captain", "commander", "detective", "stranger", "pilot",
        "nurse", "teacher", "engineer", "driver", "officer",
    }

    RELATIONSHIP_LABELS = {
        "father", "mother", "dad", "mom", "parent", "son", "daughter",
        "child", "brother", "sister", "husband", "wife", "partner",
        "fiance", "fiancee", "uncle", "aunt", "cousin", "grandfather",
        "grandmother", "grandson", "granddaughter", "nephew", "niece",
    }

    HONORIFICS = {
        "dr",
        "doctor",
        "mr",
        "mrs",
        "ms",
        "miss",
        "prof",
        "professor",
        "captain",
        "commander",
        "detective",
        "agent",
    }

    @classmethod
    def normalize(
        cls,
        value: str,
    ) -> str:
        value = str(
            value or ""
        ).strip().lower()

        value = re.sub(
            r"\s+",
            " ",
            value,
        )

        return value

    @classmethod
    def strip_honorific(
        cls,
        value: str,
    ) -> str:
        tokens = cls.normalize(
            value
        ).split()

        while (
            tokens
            and
            tokens[0].rstrip(".")
            in cls.HONORIFICS
        ):
            tokens.pop(0)

        return " ".join(
            tokens
        )

    @classmethod
    def build_alias_map(
        cls,
        canonical_names,
    ) -> dict[str, str]:

        names = sorted(
            {
                cls.normalize(name)
                for name
                in canonical_names
                if cls.normalize(name)
            }
        )

        aliases = {
            name: name
            for name in names
        }

        first_map: dict[
            str,
            set[str],
        ] = {}

        pair_map: dict[
            str,
            set[str],
        ] = {}

        for canonical in names:

            stripped = cls.strip_honorific(
                canonical
            )

            tokens = stripped.split()

            if not tokens:
                continue

            if tokens[0] not in {
                "the", "a", "an", "this", "that", "these", "those",
                "his", "her", "their", "my", "our", "your",
            }:
                first_map.setdefault(
                    tokens[0],
                    set(),
                ).add(
                    canonical
                )

            if len(tokens) >= 2:

                pair = " ".join(
                    tokens[-2:]
                )

                pair_map.setdefault(
                    pair,
                    set(),
                ).add(
                    canonical
                )

        for alias, matches in first_map.items():

            if len(matches) == 1:

                aliases[
                    alias
                ] = next(
                    iter(matches)
                )

        for alias, matches in pair_map.items():

            if len(matches) == 1:

                aliases[
                    alias
                ] = next(
                    iter(matches)
                )

        # Surname-only references ("Kael" for "Mira Kael") resolve when exactly one
        # canonical person owns that final name token and it is not already an alias.
        last_map: dict[str, set[str]] = {}
        for canonical in names:
            tokens = cls.strip_honorific(canonical).split()
            if len(tokens) >= 2 and len(tokens[-1]) >= 3:
                last_map.setdefault(tokens[-1], set()).add(canonical)
        for alias, matches in last_map.items():
            if len(matches) == 1 and alias not in aliases:
                aliases[alias] = next(iter(matches))

        return aliases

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
    def build_character_alias_map(cls, characters) -> dict[str, str]:
        """Build an alias map from the approved character payloads.

        Every canonical character name is retained exactly as the authoritative
        roster authored it; Qwen semantic aliases are trusted except for bare
        pronouns, which are structurally ambiguous and can never bind an identity.
        """
        payloads = cls._character_payloads(characters)
        canonical_names: list[str] = []
        semantic_alias_owners: dict[str, set[str]] = {}

        for item in payloads:
            name = str(item.get("name", "") or "").strip()
            if not name:
                continue
            normalized_name = cls.normalize(name)
            if not normalized_name:
                continue
            if normalized_name not in {cls.normalize(value) for value in canonical_names}:
                canonical_names.append(name)

            profile = item.get("identity_profile") if isinstance(item.get("identity_profile"), dict) else {}
            raw_aliases = []
            for source in (
                item.get("semantic_aliases"),
                profile.get("semantic_aliases"),
                item.get("aliases"),
            ):
                if source is None:
                    continue
                if isinstance(source, str):
                    raw_aliases.append(source)
                elif isinstance(source, (list, tuple, set)):
                    raw_aliases.extend(source)
            for raw_alias in raw_aliases:
                alias = cls.normalize(str(raw_alias or ""))
                if not alias or alias == normalized_name:
                    continue
                if alias in cls.PRONOUNS:
                    continue
                semantic_alias_owners.setdefault(alias, set()).add(normalized_name)

        aliases = cls.build_alias_map(canonical_names)
        for alias, owners in semantic_alias_owners.items():
            if len(owners) != 1:
                continue
            owner = next(iter(owners))
            existing = aliases.get(alias)
            if existing is None or existing == owner:
                aliases[alias] = owner
        return aliases

    @classmethod
    def character_display_alias_map(cls, characters) -> dict[str, str]:
        """Return normalized alias -> canonical display spelling for a roster."""
        payloads = cls._character_payloads(characters)
        display_by_norm: dict[str, str] = {}
        for item in payloads:
            name = str(item.get("name", "") or "").strip()
            key = cls.normalize(name)
            if key and key not in display_by_norm:
                display_by_norm[key] = name
        alias_map = cls.build_character_alias_map(payloads)
        result: dict[str, str] = {}
        for alias, canonical in alias_map.items():
            result[alias] = display_by_norm.get(canonical, canonical)
        # Preserve the exact canonical display spelling as the primary key.
        for key, display in display_by_norm.items():
            result[key] = display
        return result

    @classmethod
    def character_identity_index(cls, characters) -> dict[str, object]:
        """Build normalized lookup tables for canonical names, aliases and character IDs."""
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
                by_key.setdefault(cls.normalize(character_id), item)
                by_key.setdefault(character_id, item)
        alias_map = cls.character_display_alias_map(payloads)
        for alias, display in alias_map.items():
            item = by_display.get(cls.normalize(display))
            if item is not None:
                by_key.setdefault(alias, item)
        return {"by_key": by_key, "by_display": by_display, "alias_map": alias_map}

    @classmethod
    def resolve_character_item(cls, value, characters):
        """Resolve an ID, canonical name or alias to its character payload."""
        text = str(value or "").strip()
        if not text:
            return None
        index = cls.character_identity_index(characters)
        by_key = index["by_key"]
        for candidate in (text, cls.normalize(text), cls.normalize(cls.strip_honorific(text))):
            if candidate in by_key:
                return by_key[candidate]
            if candidate in {str(k) for k in by_key if str(k).isupper()}:
                return by_key[candidate]
        # Exact original character_id comparison (case-sensitive IDs).
        for item in cls._character_payloads(characters):
            cid = str(item.get("character_id", "") or item.get("id", "") or "").strip()
            if cid and cid == text:
                return item
        return None

    @classmethod
    def resolve_character_name(cls, value, characters, alias_map: dict[str, str] | None = None) -> str | None:
        """Resolve a surface string to a canonical roster display name, else None."""
        text = str(value or "").strip()
        if not text:
            return None
        item = cls.resolve_character_item(text, characters)
        if item is not None:
            return str(item.get("name", "") or "").strip() or None
        aliases = alias_map if alias_map is not None else cls.character_display_alias_map(characters)
        key = cls.normalize(text)
        resolved = aliases.get(key)
        if resolved:
            return resolved
        titleless = cls.normalize(cls.strip_honorific(text))
        if titleless:
            resolved = aliases.get(titleless)
            if resolved:
                return resolved
        return None

    @classmethod
    def contextual_generic_alias(
        cls,
        value: str,
        characters,
        *,
        bound_names: set[str] | None = None,
        story: str = "",
    ) -> str | None:
        """Resolve a generic surface only when one grounded relational owner is explicit.

        The method never creates an entity. It only maps an already-approved relational
        character when the current shot binding or story evidence makes ownership unique.
        """
        alias = cls.normalize(value)
        generic_surface = cls.generic_role_surface(alias)
        if not generic_surface:
            return None
        alias = generic_surface
        candidates: list[str] = []
        bound = {cls.normalize(x) for x in (bound_names or set()) if cls.normalize(x)}
        story_lower = cls.normalize(story)
        payloads = []
        for item in characters or []:
            if isinstance(item, dict):
                payloads.append(item)
            elif hasattr(item, "to_dict"):
                try:
                    item = item.to_dict()
                except Exception:
                    continue
                if isinstance(item, dict):
                    payloads.append(item)
        for item in payloads:
            name = str(item.get("name", "") or "").strip()
            profile = item.get("identity_profile") if isinstance(item.get("identity_profile"), dict) else {}
            identity_type = str(item.get("identity_type", profile.get("identity_type", "")) or "").strip().lower()
            if identity_type not in {"relational_character", "descriptive_character"}:
                continue
            norm_name = cls.normalize(name)
            if bound and norm_name not in bound:
                continue
            aliases = item.get("semantic_aliases")
            if aliases is None:
                aliases = profile.get("semantic_aliases", [])
            aliases_norm = {cls.normalize(str(x or "")) for x in (aliases or [])}
            if alias in aliases_norm:
                candidates.append(name)
                continue
            owner = cls.normalize(str(item.get("relationship_to", profile.get("relationship_to", "")) or ""))
            relation = cls.normalize(str(item.get("relationship", profile.get("relationship", "")) or ""))
            generic_pattern = r"\b(?:a|an|the|older|younger|young|old|hooded|masked|another)?\s*" + re.escape(alias) + r"\b"
            if owner and relation and story_lower:
                for owner_match in re.finditer(re.escape(owner), story_lower):
                    start = max(0, owner_match.start() - 250)
                    end = min(len(story_lower), owner_match.end() + 800)
                    window = story_lower[start:end]
                    relation_hit = bool(re.search(r"\b" + re.escape(relation) + r"\b", window))
                    generic_hit = bool(re.search(generic_pattern, window))
                    if relation_hit and generic_hit:
                        candidates.append(name)
                        break

        unique = list(dict.fromkeys(candidates))
        return unique[0] if len(unique) == 1 else None

    @classmethod
    def generic_role_surface(cls, value: str) -> str | None:
        """Return a stable bare role/relation surface for contextual identity binding.

        The returned value is never itself a canonical character. It is only an
        alias candidate that can bind to an already-approved named/relational
        character when ownership is unique.
        """
        normalized = cls.normalize(value)
        surfaces = set(cls.GENERIC_ROLE_ALIASES) | set(cls.RELATIONSHIP_LABELS)
        if normalized in surfaces:
            return normalized
        tokens = normalized.split()
        if not tokens or tokens[-1] not in surfaces:
            return None
        if tokens[-1] in cls.RELATIONSHIP_LABELS:
            allowed_prefixes = {
                "the", "a", "an", "older", "younger", "young", "old",
                "hooded", "masked", "another", "his", "her", "their",
                "my", "our", "your",
            }
        else:
            allowed_prefixes = {
                "the", "a", "an", "older", "younger", "young", "old",
                "hooded", "masked", "another",
            }
        if all(token in allowed_prefixes for token in tokens[:-1]):
            return tokens[-1]
        return None

    @classmethod
    def is_safe_semantic_reference(
        cls,
        value: str,
    ) -> bool:

        normalized = cls.normalize(
            value
        )

        if not normalized:
            return False

        if normalized in cls.PRONOUNS:
            return False

        if normalized in cls.GENERIC_REFERENCES:
            return False

        if len(normalized) > 80:
            return False

        if any(
            token in normalized
            for token in (
                "{",
                "}",
                "[",
                "]",
                ":",
                ";",
                "|",
            )
        ):
            return False

        return True
