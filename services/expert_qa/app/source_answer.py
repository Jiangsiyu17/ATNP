"""Render strict plant-source facts with verbatim botanical labels."""
import re
import unicodedata


PARENTHETICAL_BINOMIAL = re.compile(
    r"\(\s*([A-Za-z][A-Za-z.-]+\s+[a-z][A-Za-z.-]+)\s*\)"
)
STANDALONE_BINOMIAL = re.compile(
    r"^([A-Z][A-Za-z.-]+\s+[a-z][A-Za-z.-]+)$"
)
BOTANICAL_WITH_AUTHOR = re.compile(
    r"^([A-Z][A-Za-z.-]+\s+[a-z][A-Za-z.-]+)"
    r"(?:\s+(?:[A-Z][A-Za-z.-]*\.?)(?:\s+[A-Z][A-Za-z.-]*\.?)*)$"
)
PLANT_PART = re.compile(
    r"\b(?:rhizomes?|roots?|fructus|fruits?|leaves|leaf|bark|seeds?|peels?|"
    r"flowers?|stems?|aerial\s+parts?)\b|根茎|根|果实|叶|树皮|种子|果皮|花|茎|地上部分",
    re.IGNORECASE,
)
EXPLICIT_ALIAS_BRIDGE = re.compile(
    r"\b(?:is|are)\s+(?:an?\s+)?(?:fruit|herb|medicinal\s+material)?\s*of\b|"
    r"\b(?:also\s+known\s+as|botanical(?:ly)?\s+(?:identified|named)\s+as)\b|"
    r"即|又名|学名为",
    re.IGNORECASE,
)


def _source_key(value):
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip().casefold()


def _source_aliases(name):
    """Return conservative aliases used only to merge displayed sources.

    A combined label such as ``Turmeric (Curcuma longa)`` bridges the common
    name and scientific name.  We do not use a general taxonomy guess or
    translate names that are absent from evidence.
    """

    aliases = {_source_key(name)}
    match = PARENTHETICAL_BINOMIAL.search(str(name or ""))
    if match:
        outer = str(name)[:match.start()].strip(" ,")
        if outer:
            aliases.add(_source_key(outer))
        aliases.add(_source_key(match.group(1)))
    authored = BOTANICAL_WITH_AUTHOR.match(str(name or "").strip())
    if authored:
        aliases.add(_source_key(authored.group(1)))
    return {alias for alias in aliases if alias}


def _format_source_name(name):
    """Normalize capitalization inside an evidenced common/scientific label."""

    text = re.sub(r"\s+", " ", str(name or "")).strip()
    match = PARENTHETICAL_BINOMIAL.search(text)
    if not match:
        return text
    genus, species = match.group(1).split(None, 1)
    scientific = genus[:1].upper() + genus[1:].lower() + " " + species.lower()
    outer = text[:match.start()].strip(" ,")
    return f"{outer} ({scientific})" if outer else scientific


def _merge_sources(records):
    """Merge names connected by an explicit common/scientific bridge label."""

    groups = []
    for record in records:
        overlapping = [group for group in groups if group["aliases"] & record["aliases"]]
        if not overlapping:
            groups.append({
                "aliases": set(record["aliases"]),
                "names": [record["name"]],
                "ids": set(record["ids"]),
                "parts": {part: set(ids) for part, ids in record.get("parts", {}).items()},
            })
            continue
        target = overlapping[0]
        target["aliases"].update(record["aliases"])
        target["names"].append(record["name"])
        target["ids"].update(record["ids"])
        for part, ids in record.get("parts", {}).items():
            target["parts"].setdefault(part, set()).update(ids)
        for extra in overlapping[1:]:
            target["aliases"].update(extra["aliases"])
            target["names"].extend(extra["names"])
            target["ids"].update(extra["ids"])
            for part, ids in extra.get("parts", {}).items():
                target["parts"].setdefault(part, set()).update(ids)
            groups.remove(extra)

    for group in groups:
        # Prefer an evidenced label that already contains both common and
        # scientific names; otherwise preserve the original first label.
        combined = [name for name in group["names"] if PARENTHETICAL_BINOMIAL.search(name)]
        scientific = [name for name in group["names"] if STANDALONE_BINOMIAL.match(name)]
        authored = [name for name in group["names"] if BOTANICAL_WITH_AUTHOR.match(name)]
        chosen = (combined or scientific or group["names"])[0]
        if not combined and not scientific and authored:
            chosen = BOTANICAL_WITH_AUTHOR.match(authored[0]).group(1)
        group["display_name"] = _format_source_name(chosen)
    return groups


def build_source_answer(references, language):
    """Build a source section from relations that are also explicit in text.

    This deliberately uses both the structured ``isolated_from`` relation and
    the cited sentence/title.  It is therefore safe to reuse in a multi-intent
    answer without asking the generation model to reinterpret the source fact.
    References belonging only to other intents are ignored.
    """
    sources = {}
    for reference in references:
        if 'plant_source' not in reference.get('intent_groups', []):
            continue
        for evidence in reference.get('evidence', []):
            if 'plant_source' not in evidence.get('intent_groups', []):
                continue
            for relation in evidence.get('relations', []):
                if relation.get('relation') not in {
                        'isolated_from', 'extracted_from', 'derived_from', 'contains'}:
                    continue
                plant = relation.get('plant_entity') or {}
                names = [str(value).strip() for value in (
                    plant.get('canonical_name'), plant.get('scientific_name'),
                    relation.get('target'), *(plant.get('raw_names') or []),
                ) if str(value or '').strip()]
                # Require the label in actual text/title; the KG label alone is not proof.
                text = str(reference.get('title') or '') + ' ' + str(evidence.get('sentence') or '')
                matched_names = [name for name in names if name.casefold() in text.casefold()]
                if not matched_names:
                    continue
                name = next((candidate for candidate in names
                             if STANDALONE_BINOMIAL.match(candidate)
                             and candidate in matched_names), matched_names[0])
                if re.search(r'[\n\r\[\]<>]', name):
                    continue
                key = _source_key(plant.get('canonical_name') or name)
                record = sources.setdefault(key, {
                    'name': name,
                    'ids': set(),
                    'aliases': set().union(*(_source_aliases(value) for value in names)),
                    'parts': {},
                })
                if (not STANDALONE_BINOMIAL.match(record['name'])
                        and STANDALONE_BINOMIAL.match(name)):
                    record['name'] = name
                record['ids'].add(reference['id'])
                for part in dict.fromkeys(match.group(0) for match in PLANT_PART.finditer(text)):
                    record['parts'].setdefault(part, set()).add(reference['id'])
    if not sources:
        return None
    if language == 'zh':
        lines = ['### 植物来源']
    else:
        lines = ['### Plant source']
    records = list(sources.values())
    evidence_texts = [
        str(reference.get('title') or '') + ' ' + str(evidence.get('sentence') or '')
        for reference in references for evidence in reference.get('evidence', [])
        if 'plant_source' in evidence.get('intent_groups', [])
    ]
    for left_index, left in enumerate(records):
        for right in records[left_index + 1:]:
            if any(EXPLICIT_ALIAS_BRIDGE.search(text)
                   and any(name.casefold() in text.casefold() for name in [left['name']])
                   and any(name.casefold() in text.casefold() for name in [right['name']])
                   for text in evidence_texts):
                bridge = {_source_key(left['name']), _source_key(right['name'])}
                left['aliases'].update(bridge)
                right['aliases'].update(bridge)
    for source in _merge_sources(records):
        name, ids = source["display_name"], source["ids"]
        citations = ''.join(f'[{identifier}]' for identifier in sorted(ids))
        parts = []
        for part, part_ids in sorted(source.get("parts", {}).items()):
            part_citations = ''.join(f'[{identifier}]' for identifier in sorted(part_ids))
            parts.append(f"{part} {part_citations}")
        part_text = ("；部位：" + "、".join(parts)) if language == 'zh' and parts else (
            "; part: " + ", ".join(parts) if parts else "")
        if language == 'zh':
            lines.append(f'- {name} {citations}{part_text}。')
        else:
            lines.append(f'- {name} {citations}{part_text}.')
    return '\n'.join(lines)
