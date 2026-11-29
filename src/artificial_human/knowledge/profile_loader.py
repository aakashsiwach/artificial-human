"""Load and chunk the source-attributed owner profile for hybrid retrieval."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

SENSITIVE_KEYS = frozenset({
    "phone", "phone_number", "email", "email_address", "date_of_birth",
    "home_address", "residential_address", "caste", "category",
    "marital_status", "disability_status", "work_permit", "credentials",
    "password", "token", "secret",
})


@dataclass(frozen=True, slots=True)
class ProfileChunk:
    """One coherent fact group, ready for lexical and semantic indexing."""

    chunk_id: str
    category: str
    content: str
    source: str
    content_hash: str
    metadata: dict[str, str]


def _safe(value: Any) -> Any:
    """Drop sensitive keys recursively; vectors are not a privacy boundary."""
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items()
                if key.lower() not in SENSITIVE_KEYS}
    if isinstance(value, list):
        return [_safe(item) for item in value]
    return value


def load_profile(path: str | Path) -> dict[str, Any]:
    """Load a versioned profile and validate its minimal contract."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or profile.get("schema_version") != "1.0.0":
        raise ValueError("unsupported or missing profile schema_version")
    if not isinstance(profile.get("profile_id"), str):
        raise ValueError("profile_id is required")
    return _safe(profile)


def profile_chunks(profile: dict[str, Any]) -> list[ProfileChunk]:
    """Produce deterministic chunks with provenance and incremental hashes."""
    chunks: list[ProfileChunk] = []

    def add(category: str, key: str, value: Any, source: str) -> None:
        content = json.dumps(_safe(value), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"))
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        stable_id = hashlib.sha256(f"{category}:{key}".encode()).hexdigest()[:24]
        chunks.append(ProfileChunk(
            chunk_id=stable_id, category=category, content=content, source=source,
            content_hash=digest,
            metadata={"profile_id": str(profile["profile_id"]), "category": category,
                      "source": source, "schema_version": str(profile["schema_version"]),
                      "privacy_class": "professional"},
        ))

    add("identity", "identity", profile.get("identity", {}), "owner_profile")
    for index, item in enumerate(profile.get("education", [])):
        add("education", f"education:{index}", item, str(item.get("source", "unknown")))
    for index, item in enumerate(profile.get("employment", [])):
        add("employment", f"employment:{index}", item, str(item.get("source", "unknown")))
    for category, skills in sorted(profile.get("skills", {}).items()):
        add("skills", f"skills:{category}", {"group": category, "skills": skills},
            "owner_profile")
    for index, item in enumerate(profile.get("projects", [])):
        add("projects", f"project:{index}", item, str(item.get("source", "unknown")))
    for index, item in enumerate(profile.get("certifications", [])):
        add("certifications", f"certification:{index}", item,
            str(item.get("issuer", "unknown")))
    for index, item in enumerate(profile.get("source_conflicts", [])):
        add("source_conflicts", f"conflict:{index}", item, "source_reconciliation")
    return chunks


def changed_chunks(previous_hashes: dict[str, str],
                   chunks: list[ProfileChunk]) -> list[ProfileChunk]:
    """Return only new or changed chunks so unchanged vectors can be reused."""
    return [chunk for chunk in chunks
            if previous_hashes.get(chunk.chunk_id) != chunk.content_hash]
