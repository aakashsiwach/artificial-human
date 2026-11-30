"""Verified procedural skill memory — executable-free validated workflows & policies."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any


@dataclass(frozen=True, slots=True)
class ProceduralSkill:
    skill_id: str
    name: str
    trigger_keywords: tuple[str, ...]
    steps: tuple[str, ...]
    verification_passes: int = 0
    verification_fails: int = 0
    version: int = 1
    source: str = "verified_curriculum"

    @property
    def success_rate(self) -> float:
        total = self.verification_passes + self.verification_fails
        return round(self.verification_passes / total, 4) if total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "success_rate": self.success_rate}


class ProceduralMemoryStore:
    """Stores tested procedural workflows separately from declarative semantic facts."""

    def __init__(self) -> None:
        self._skills: dict[str, ProceduralSkill] = {}

    def register(
        self,
        *,
        name: str,
        trigger_keywords: tuple[str, ...],
        steps: tuple[str, ...],
        source: str = "verified_curriculum",
    ) -> ProceduralSkill:
        sid = hashlib.sha256(name.strip().casefold().encode("utf-8")).hexdigest()[:12]
        prev = self._skills.get(sid)
        skill = ProceduralSkill(
            skill_id=f"skill_{sid}",
            name=name.strip(),
            trigger_keywords=tuple(k.strip().casefold() for k in trigger_keywords if k.strip()),
            steps=steps,
            version=(prev.version + 1) if prev else 1,
            source=source,
        )
        self._skills[sid] = skill
        return skill

    def record_execution(self, skill_id: str, *, passed: bool) -> ProceduralSkill | None:
        for sid, skill in list(self._skills.items()):
            if skill.skill_id == skill_id:
                updated = ProceduralSkill(
                    skill_id=skill.skill_id,
                    name=skill.name,
                    trigger_keywords=skill.trigger_keywords,
                    steps=skill.steps,
                    verification_passes=skill.verification_passes + (1 if passed else 0),
                    verification_fails=skill.verification_fails + (0 if passed else 1),
                    version=skill.version,
                    source=skill.source,
                )
                self._skills[sid] = updated
                return updated
        return None

    def match(self, query: str) -> list[ProceduralSkill]:
        lower = query.casefold()
        hits = [s for s in self._skills.values() if any(kw in lower for kw in s.trigger_keywords)]
        hits.sort(key=lambda s: (-s.success_rate, s.skill_id))
        return hits

    def list_skills(self) -> list[dict[str, Any]]:
        return [s.as_dict() for s in self._skills.values()]
