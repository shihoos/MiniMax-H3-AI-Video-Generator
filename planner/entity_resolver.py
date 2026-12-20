from __future__ import annotations


class EntityResolver:
    """Exact-only identity resolver over a provider-authored canonical character roster.

    Identity binding accepts only:
      1. an exact canonical provider-authored ``character_id``;
      2. an exact canonical name;
      3. an exact explicit provider-authored alias.

    One global identity namespace is built for the whole roster. If any surface
    (ID, canonical name or alias) maps to more than one identity, the surface is
    ambiguous and resolves to nothing instead of letting roster order choose a
    winner. The resolver never derives first names, surnames, call signs,
    titleless variants, initialisms or prose-based identities.
    """

    PRONOUNS = {
        "i", "me", "my", "mine", "you", "your", "he", "him", "his", "she",
        "her", "hers", "it", "its", "we", "us", "our", "ours", "they", "them",
        "their", "theirs", "this", "that", "these", "those",
    }

    @classmethod
    def normalize(cls, value: str) -> str:
        """Whitespace/case normalization used for exact identity keys only."""
        return " ".join(str(value or "").split()).casefold()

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
            text = " ".join(str(value or "").split())
            key = cls.normalize(text)
            if not key or key == canonical_key or key in cls.PRONOUNS or key in seen:
                continue
            seen.add(key)
            aliases.append(text)
        return aliases

    @classmethod
    def _owner_key(cls, item: dict) -> str:
        character_id = str(item.get("character_id", "") or item.get("id", "") or "").strip()
        if character_id:
            return "id:" + cls.normalize(character_id)
        return "name:" + cls.normalize(item.get("name", ""))

    @classmethod
    def _identity_table(cls, characters) -> dict[str, object]:
        """Build one authoritative exact namespace with explicit collisions."""
        payloads = cls._character_payloads(characters)
        owners_by_key: dict[str, set[str]] = {}
        item_by_owner: dict[str, dict] = {}
        display_by_key: dict[str, list[str]] = {}
        for item in payloads:
            name = " ".join(str(item.get("name", "") or "").split())
            if not name:
                continue
            owner = cls._owner_key(item)
            if not owner or owner in item_by_owner:
                continue
            item_by_owner[owner] = item
            canonical_key = cls.normalize(name)
            surfaces = [name]
            character_id = str(item.get("character_id", "") or item.get("id", "") or "").strip()
            if character_id:
                surfaces.extend([character_id, cls.normalize(character_id)])
            surfaces.extend(cls._explicit_aliases(item))
            for surface in surfaces:
                key = cls.normalize(surface)
                if key:
                    owners_by_key.setdefault(key, set()).add(owner)
            display_by_key.setdefault(canonical_key, []).append(name)

        by_key: dict[str, dict] = {}
        by_display: dict[str, dict] = {}
        ambiguous: set[str] = set()
        alias_map: dict[str, str] = {}
        for key, owners in owners_by_key.items():
            if len(owners) != 1:
                ambiguous.add(key)
                continue
            owner = next(iter(owners))
            item = item_by_owner[owner]
            by_key[key] = item
            alias_map[key] = str(item.get("name", "") or "").strip()
        for key, names in display_by_key.items():
            if len(set(names)) == 1 and key in by_key:
                by_display[key] = by_key[key]
        return {
            "by_key": by_key,
            "by_display": by_display,
            "alias_map": alias_map,
            "ambiguous": sorted(ambiguous),
            "collisions": {key: sorted(owners) for key, owners in owners_by_key.items() if len(owners) > 1},
        }

    @classmethod
    def build_character_alias_map(cls, characters) -> dict[str, str]:
        """Map unambiguous exact canonical names, IDs and aliases to canonical names."""
        return dict(cls._identity_table(characters)["alias_map"])

    @classmethod
    def character_display_alias_map(cls, characters) -> dict[str, str]:
        """Return normalized exact key -> canonical display spelling for a roster."""
        return dict(cls._identity_table(characters)["alias_map"])

    @classmethod
    def character_identity_index(cls, characters) -> dict[str, object]:
        """Build exact lookup tables for character IDs, canonical names and explicit aliases."""
        return cls._identity_table(characters)

    @classmethod
    def identity_collisions(cls, characters) -> dict[str, list[str]]:
        """Return every exact key that maps to more than one roster identity."""
        return dict(cls._identity_table(characters)["collisions"])

    @classmethod
    def resolve_character_item(cls, value, characters):
        """Resolve an exact, unambiguous character_id, canonical name or explicit alias."""
        text = str(value or "").strip()
        if not text:
            return None
        index = cls._identity_table(characters)
        if cls.normalize(text) in index["ambiguous"]:
            return None
        by_key = index["by_key"]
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
        key = cls.normalize(text)
        if key in cls._identity_table(characters)["ambiguous"]:
            return None
        return aliases.get(key)
