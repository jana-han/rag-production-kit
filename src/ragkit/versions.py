"""Prefer the latest version of a document, judged by a '-v2' style file name suffix."""

import re

VERSION = re.compile(r"^(.*?)[ _-]v(\d+)(\.[^./]+)$", re.I)
OLD = re.compile(
    r"\b(previous|earlier|superseded|older|old (version|policy|contract)|v\d+)\b|السابق|القديم",
    re.I,
)


def asks_for_old(question: str) -> bool:
    return bool(OLD.search(question))


def superseded(manifest: dict, who) -> set[str]:
    """Ids of documents with a newer version that this caller is also allowed to see."""
    families: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for doc_id, entry in manifest.items():
        match = VERSION.match(entry.get("name", ""))
        visible = entry.get("tenant") == who.tenant and who.groups & set(entry["groups"])
        if match and visible and entry["digest"]:
            key = (match.group(1).lower(), match.group(3).lower())
            families.setdefault(key, []).append((int(match.group(2)), doc_id))
    return {
        doc_id
        for versions in families.values()
        for number, doc_id in versions
        if number < max(versions)[0]
    }
