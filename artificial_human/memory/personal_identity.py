"""Account-scoped personal identity, relationship, and conversational continuity memory.

This module maintains bounded, consent-gated personal memories per authenticated
account (identity, profile, relationship, preferences, conversation history,
shared experiences, and active project discussions). Default construction is
strictly RAM-only; callers may opt into SQLite persistence via ``storage_path``
for cross-restart continuity.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Any, Literal
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken

PersonalMemoryCategory = Literal[
    "identity",
    "profile",
    "relationship",
    "preference",
    "conversation_history",
    "shared_experience",
    "project_memory",
]

VALID_PERSONAL_CATEGORIES: tuple[PersonalMemoryCategory, ...] = (
    "identity",
    "profile",
    "relationship",
    "preference",
    "conversation_history",
    "shared_experience",
    "project_memory",
)

_IDENTITY_INTENT_RE = re.compile(
    r"\b(do you know me|you know me|who am i|who i am|remember me|my name|"
    r"my identity|creator|our relationship|know about me|what do you know about me)\b",
    re.IGNORECASE,
)
_CONTINUITY_INTENT_RE = re.compile(
    r"\b(working on|worked on|last time|previously|previous session|yesterday|"
    r"last chat|last conversation|what did we|where did we|our project|"
    r"we were|resume|continue our|recall what we)\b",
    re.IGNORECASE,
)

_NAME_STATEMENT_RE = re.compile(
    r"\b(?:i am|i'm|my name is)\s+([A-Z][a-zA-Z0-9_-]{1,40}(?:\s+[A-Z][a-zA-Z0-9_-]{1,40}){0,2})",
    re.IGNORECASE,
)
_CREATOR_STATEMENT_RE = re.compile(
    r"\b(i created artificial human|i am (?:your )?creator|i built (?:you|artificial human)|"
    r"i am (?:the )?(?:owner|founder|father) of artificial human)\b",
    re.IGNORECASE,
)
_PREFERENCE_STATEMENT_RE = re.compile(
    r"\b(?:i prefer|please call me|my role is|i work as)\s+([^.!?\n]{3,160})",
    re.IGNORECASE,
)
_PROJECT_STATEMENT_RE = re.compile(
    r"\b(?:we are working on|we were working on|we are designing|we were designing|"
    r"our project is|i am working on|let's work on)\s+([^.!?\n]{4,220})",
    re.IGNORECASE,
)
_LOW_SIGNAL_TURN_RE = re.compile(
    r"^(hi|hello|hey|ok|okay|thanks|thank you|yes|no|do you know me\??|who am i\??|what were we working on\??)$",
    re.IGNORECASE,
)

_SECRET_ASSIGN_RE = re.compile(
    r"\b(password|passcode|passphrase|pin|secret|api[_\s-]?key|access[_\s-]?token|oauth[_\s-]?token)"
    r"(\s*(?:is|was|=|:)\s*)([^\s,;\"'`]{3,})",
    re.IGNORECASE,
)
_KNOWN_TOKEN_RE = re.compile(
    r"\b((?:ghp|ghu|gho|ghs|ghr|github_pat)_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{16,})\b"
)


def redact_sensitive_secrets(text: str) -> tuple[str, bool]:
    """Scrub plaintext passwords, passphrases, and API/OAuth tokens before memory storage."""
    if not text:
        return text, False
    redacted, count_a = _SECRET_ASSIGN_RE.subn(r"\1\2[REDACTED_SECRET]", text)
    redacted, count_b = _KNOWN_TOKEN_RE.subn("[REDACTED_SECRET]", redacted)
    return redacted, (count_a + count_b) > 0


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_account(account_id: str) -> str:
    cleaned = account_id.strip().casefold()
    if not cleaned:
        raise ValueError("account_id must be a non-empty string")
    return cleaned


@dataclass(frozen=True, slots=True)
class PersonalConsentGrant:
    consent_id: str
    account_id: str
    scope: str
    granted_by: str
    note: str
    granted_at: str
    revoked_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PersonalMemoryRecord:
    memory_id: str
    account_id: str
    category: PersonalMemoryCategory
    fact_key: str | None
    content: str
    source: str
    epistemic_status: Literal["asserted", "inferred"]
    confidence: float
    version: int
    supersedes_id: str | None
    superseded_by: str | None
    correction_reason: str
    consent_id: str
    supporting_refs: tuple[str, ...] = field(default_factory=tuple)
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["supporting_refs"] = list(self.supporting_refs)
        return payload


class PersonalMemoryManager:
    """Bounded, strictly account-isolated personal identity & continuity store."""

    def __init__(
        self,
        *,
        storage_path: str | Path | None = None,
        max_records_per_account: int = 500,
        encryption_key: str | None = None,
    ) -> None:
        self._lock = RLock()
        self._max_records_per_account = max(20, max_records_per_account)
        self._storage_path: Path | None = Path(storage_path) if storage_path else None
        self._cipher: Fernet | None = None
        if encryption_key and encryption_key.strip():
            derived = hashlib.sha256(encryption_key.strip().encode("utf-8")).digest()
            self._cipher = Fernet(base64.urlsafe_b64encode(derived))
        self._consents: dict[str, PersonalConsentGrant] = {}
        self._records: dict[str, PersonalMemoryRecord] = {}
        if self._storage_path is not None:
            self._init_sqlite()
            self._load_sqlite()

    @property
    def encrypted_at_rest(self) -> bool:
        return bool(self._cipher is not None and self._storage_path is not None)

    def _encrypt_text(self, value: str) -> str:
        if self._cipher is None or not value:
            return value
        token = self._cipher.encrypt(value.encode("utf-8")).decode("ascii")
        return f"enc:v1:{token}"

    def _decrypt_text(self, value: str) -> str:
        if not value or not value.startswith("enc:v1:"):
            return value
        if self._cipher is None:
            return "[UNREADABLE_ENCRYPTED_MEMORY]"
        token = value[len("enc:v1:") :]
        try:
            return self._cipher.decrypt(token.encode("ascii")).decode("utf-8")
        except InvalidToken:
            return "[UNREADABLE_ENCRYPTED_MEMORY]"

    @property
    def persistent(self) -> bool:
        return self._storage_path is not None

    def _connect(self) -> sqlite3.Connection:
        assert self._storage_path is not None
        conn = sqlite3.connect(str(self._storage_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        assert self._storage_path is not None
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS personal_consents (
                    consent_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    granted_by TEXT NOT NULL,
                    note TEXT NOT NULL,
                    granted_at TEXT NOT NULL,
                    revoked_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_personal_consents_account
                    ON personal_consents (account_id);

                CREATE TABLE IF NOT EXISTS personal_memories (
                    memory_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    fact_key TEXT,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    epistemic_status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    version INTEGER NOT NULL,
                    supersedes_id TEXT,
                    superseded_by TEXT,
                    correction_reason TEXT NOT NULL,
                    consent_id TEXT NOT NULL,
                    supporting_refs TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_personal_memories_account
                    ON personal_memories (account_id, category, updated_at);
                """
            )

    def _load_sqlite(self) -> None:
        assert self._storage_path is not None
        import json

        with self._connect() as conn:
            for row in conn.execute("SELECT * FROM personal_consents").fetchall():
                grant = PersonalConsentGrant(
                    consent_id=row["consent_id"],
                    account_id=row["account_id"],
                    scope=row["scope"],
                    granted_by=row["granted_by"],
                    note=row["note"],
                    granted_at=row["granted_at"],
                    revoked_at=row["revoked_at"],
                )
                self._consents[grant.consent_id] = grant
            for row in conn.execute("SELECT * FROM personal_memories").fetchall():
                raw_refs = json.loads(row["supporting_refs"] or "[]")
                rec = PersonalMemoryRecord(
                    memory_id=row["memory_id"],
                    account_id=row["account_id"],
                    category=row["category"],
                    fact_key=row["fact_key"],
                    content=self._decrypt_text(row["content"]),
                    source=row["source"],
                    epistemic_status=row["epistemic_status"],
                    confidence=float(row["confidence"]),
                    version=int(row["version"]),
                    supersedes_id=row["supersedes_id"],
                    superseded_by=row["superseded_by"],
                    correction_reason=self._decrypt_text(row["correction_reason"]),
                    consent_id=row["consent_id"],
                    supporting_refs=tuple(str(item) for item in raw_refs),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
                self._records[rec.memory_id] = rec

    def _persist_consent(self, grant: PersonalConsentGrant) -> None:
        if self._storage_path is None:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO personal_consents
                    (consent_id, account_id, scope, granted_by, note, granted_at, revoked_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    grant.consent_id,
                    grant.account_id,
                    grant.scope,
                    grant.granted_by,
                    grant.note,
                    grant.granted_at,
                    grant.revoked_at,
                ),
            )

    def _persist_record(self, record: PersonalMemoryRecord) -> None:
        if self._storage_path is None:
            return
        import json

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO personal_memories (
                    memory_id, account_id, category, fact_key, content, source,
                    epistemic_status, confidence, version, supersedes_id, superseded_by,
                    correction_reason, consent_id, supporting_refs, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.memory_id,
                    record.account_id,
                    record.category,
                    record.fact_key,
                    self._encrypt_text(record.content),
                    record.source,
                    record.epistemic_status,
                    record.confidence,
                    record.version,
                    record.supersedes_id,
                    record.superseded_by,
                    self._encrypt_text(record.correction_reason),
                    record.consent_id,
                    json.dumps(list(record.supporting_refs), ensure_ascii=False),
                    record.created_at,
                    record.updated_at,
                ),
            )

    def _delete_record_sqlite(self, memory_id: str) -> None:
        if self._storage_path is None:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM personal_memories WHERE memory_id = ?", (memory_id,))

    # ------------------------------------------------------------------ #
    # Consent lifecycle                                                  #
    # ------------------------------------------------------------------ #

    def grant_consent(
        self,
        account_id: str,
        *,
        scope: str = "personal_memory",
        granted_by: str | None = None,
        note: str = "",
    ) -> PersonalConsentGrant:
        norm = _normalize_account(account_id)
        grant = PersonalConsentGrant(
            consent_id=f"pconsent-{uuid4().hex[:12]}",
            account_id=norm,
            scope=scope.strip() or "personal_memory",
            granted_by=(granted_by or norm).strip(),
            note=note.strip(),
            granted_at=_utc_now(),
        )
        with self._lock:
            self._consents[grant.consent_id] = grant
            self._persist_consent(grant)
        return grant

    def list_consents(self, account_id: str, *, active_only: bool = False) -> list[PersonalConsentGrant]:
        norm = _normalize_account(account_id)
        with self._lock:
            grants = [g for g in self._consents.values() if g.account_id == norm]
        if active_only:
            grants = [g for g in grants if g.revoked_at is None]
        grants.sort(key=lambda item: item.granted_at, reverse=True)
        return grants

    def active_consent_id(self, account_id: str, consent_id: str | None = None) -> str | None:
        norm = _normalize_account(account_id)
        with self._lock:
            if consent_id is not None:
                grant = self._consents.get(consent_id)
                if grant is None or grant.account_id != norm or grant.revoked_at is not None:
                    return None
                return grant.consent_id
            for grant in sorted(self._consents.values(), key=lambda g: g.granted_at, reverse=True):
                if grant.account_id == norm and grant.revoked_at is None:
                    return grant.consent_id
            return None

    def revoke_consent(self, account_id: str, consent_id: str) -> dict[str, Any]:
        norm = _normalize_account(account_id)
        with self._lock:
            grant = self._consents.get(consent_id)
            if grant is None or grant.account_id != norm:
                raise KeyError(f"Consent {consent_id!r} not found for account")
            updated_grant = PersonalConsentGrant(
                consent_id=grant.consent_id,
                account_id=grant.account_id,
                scope=grant.scope,
                granted_by=grant.granted_by,
                note=grant.note,
                granted_at=grant.granted_at,
                revoked_at=_utc_now(),
            )
            self._consents[consent_id] = updated_grant
            self._persist_consent(updated_grant)
            to_delete = [
                rec.memory_id
                for rec in self._records.values()
                if rec.account_id == norm and rec.consent_id == consent_id
            ]
            for mid in to_delete:
                self._records.pop(mid, None)
                self._delete_record_sqlite(mid)
            return {
                "revoked": True,
                "consent_id": consent_id,
                "deleted_memories": len(to_delete),
            }

    # ------------------------------------------------------------------ #
    # Account-scoped personal memory CRUD & versioning                   #
    # ------------------------------------------------------------------ #

    def _evict_if_needed(self, norm_account: str) -> None:
        account_recs = [r for r in self._records.values() if r.account_id == norm_account]
        if len(account_recs) <= self._max_records_per_account:
            return
        # Prefer evicting oldest superseded items or oldest conversation_history entries first.
        account_recs.sort(
            key=lambda r: (
                0 if r.superseded_by is not None else 1,
                0 if r.category == "conversation_history" else 1,
                r.updated_at,
            )
        )
        excess = len(account_recs) - self._max_records_per_account
        for rec in account_recs[:excess]:
            self._records.pop(rec.memory_id, None)
            self._delete_record_sqlite(rec.memory_id)

    def store_memory(
        self,
        account_id: str,
        *,
        category: PersonalMemoryCategory,
        content: str,
        consent_id: str | None = None,
        fact_key: str | None = None,
        source: str = "explicit_user_statement",
        epistemic_status: Literal["asserted", "inferred"] = "asserted",
        confidence: float = 1.0,
        supporting_refs: tuple[str, ...] = (),
        correction_reason: str = "",
    ) -> PersonalMemoryRecord:
        if category not in VALID_PERSONAL_CATEGORIES:
            raise ValueError(f"Unsupported personal memory category: {category!r}")
        norm = _normalize_account(account_id)
        cleaned_content, _ = redact_sensitive_secrets(content.strip())
        if not cleaned_content:
            raise ValueError("content must be non-empty")
        resolved_consent = self.active_consent_id(norm, consent_id)
        if resolved_consent is None:
            raise PermissionError("Active personal_memory consent is required for this account.")
        norm_fact_key = fact_key.strip().casefold() if fact_key and fact_key.strip() else None

        with self._lock:
            now = _utc_now()
            supersedes_id: str | None = None
            version = 1

            # Check active records for identical content deduplication or fact_key superseding.
            for existing in list(self._records.values()):
                if existing.account_id != norm or existing.superseded_by is not None:
                    continue
                if norm_fact_key and existing.fact_key == norm_fact_key:
                    if existing.content.casefold() == cleaned_content.casefold():
                        return existing
                    supersedes_id = existing.memory_id
                    version = existing.version + 1
                    break
                if (
                    norm_fact_key is None
                    and existing.category == category
                    and existing.content.casefold() == cleaned_content.casefold()
                ):
                    return existing

            new_id = f"pmem-{uuid4().hex[:12]}"
            if supersedes_id is not None:
                prev = self._records[supersedes_id]
                updated_prev = PersonalMemoryRecord(
                    memory_id=prev.memory_id,
                    account_id=prev.account_id,
                    category=prev.category,
                    fact_key=prev.fact_key,
                    content=prev.content,
                    source=prev.source,
                    epistemic_status=prev.epistemic_status,
                    confidence=prev.confidence,
                    version=prev.version,
                    supersedes_id=prev.supersedes_id,
                    superseded_by=new_id,
                    correction_reason=prev.correction_reason,
                    consent_id=prev.consent_id,
                    supporting_refs=prev.supporting_refs,
                    created_at=prev.created_at,
                    updated_at=now,
                )
                self._records[prev.memory_id] = updated_prev
                self._persist_record(updated_prev)

            record = PersonalMemoryRecord(
                memory_id=new_id,
                account_id=norm,
                category=category,
                fact_key=norm_fact_key,
                content=cleaned_content,
                source=source.strip() or "explicit_user_statement",
                epistemic_status=epistemic_status,
                confidence=max(0.0, min(1.0, float(confidence))),
                version=version,
                supersedes_id=supersedes_id,
                superseded_by=None,
                correction_reason=correction_reason.strip(),
                consent_id=resolved_consent,
                supporting_refs=tuple(supporting_refs),
                created_at=now,
                updated_at=now,
            )
            self._records[record.memory_id] = record
            self._persist_record(record)
            self._evict_if_needed(norm)
            return record

    def correct_memory(
        self,
        account_id: str,
        memory_id: str,
        new_content: str,
        *,
        reason: str = "",
        source: str = "explicit_user_correction",
        epistemic_status: Literal["asserted", "inferred"] = "asserted",
    ) -> PersonalMemoryRecord:
        norm = _normalize_account(account_id)
        cleaned, _ = redact_sensitive_secrets(new_content.strip())
        if not cleaned:
            raise ValueError("new_content must be non-empty")
        with self._lock:
            existing = self._records.get(memory_id)
            if existing is None or existing.account_id != norm:
                raise KeyError(f"Personal memory {memory_id!r} not found for account")
            # Walk forward if caller pointed to an older version in the chain.
            current = existing
            while current.superseded_by and current.superseded_by in self._records:
                current = self._records[current.superseded_by]

            consent_ok = self.active_consent_id(norm, current.consent_id) or self.active_consent_id(norm)
            if consent_ok is None:
                raise PermissionError("Active personal_memory consent is required to update memory.")

            now = _utc_now()
            new_id = f"pmem-{uuid4().hex[:12]}"
            updated_old = PersonalMemoryRecord(
                memory_id=current.memory_id,
                account_id=current.account_id,
                category=current.category,
                fact_key=current.fact_key,
                content=current.content,
                source=current.source,
                epistemic_status=current.epistemic_status,
                confidence=current.confidence,
                version=current.version,
                supersedes_id=current.supersedes_id,
                superseded_by=new_id,
                correction_reason=current.correction_reason,
                consent_id=current.consent_id,
                supporting_refs=current.supporting_refs,
                created_at=current.created_at,
                updated_at=now,
            )
            self._records[current.memory_id] = updated_old
            self._persist_record(updated_old)

            replacement = PersonalMemoryRecord(
                memory_id=new_id,
                account_id=norm,
                category=current.category,
                fact_key=current.fact_key,
                content=cleaned,
                source=source.strip() or "explicit_user_correction",
                epistemic_status=epistemic_status,
                confidence=1.0,
                version=current.version + 1,
                supersedes_id=current.memory_id,
                superseded_by=None,
                correction_reason=reason.strip() or "user correction",
                consent_id=consent_ok,
                supporting_refs=tuple(dict.fromkeys([*current.supporting_refs, current.memory_id])),
                created_at=now,
                updated_at=now,
            )
            self._records[replacement.memory_id] = replacement
            self._persist_record(replacement)
            return replacement

    def delete_memory(self, account_id: str, memory_id: str) -> bool:
        norm = _normalize_account(account_id)
        with self._lock:
            existing = self._records.get(memory_id)
            if existing is None or existing.account_id != norm:
                return False
            self._records.pop(memory_id, None)
            self._delete_record_sqlite(memory_id)
            return True

    def inspect_memories(
        self,
        account_id: str,
        *,
        category: PersonalMemoryCategory | None = None,
        include_superseded: bool = False,
        limit: int = 100,
    ) -> list[PersonalMemoryRecord]:
        norm = _normalize_account(account_id)
        with self._lock:
            items = [r for r in self._records.values() if r.account_id == norm]
        if category is not None:
            items = [r for r in items if r.category == category]
        if not include_superseded:
            items = [r for r in items if r.superseded_by is None]
        items.sort(key=lambda r: r.updated_at, reverse=True)
        return items[: max(1, limit)]

    # ------------------------------------------------------------------ #
    # Conversational extraction & intent-aware retrieval                 #
    # ------------------------------------------------------------------ #

    def ingest_conversation_turn(
        self,
        account_id: str,
        *,
        user_message: str,
        assistant_reply: str | None = None,
        session_id: str | None = None,
        consent_id: str | None = None,
    ) -> list[PersonalMemoryRecord]:
        """Extract consented identity, relationship, preference, and project continuity facts."""
        norm = _normalize_account(account_id)
        active_consent = self.active_consent_id(norm, consent_id)
        if active_consent is None:
            return []

        cleaned_user, _ = redact_sensitive_secrets(" ".join(user_message.strip().split()))
        if not cleaned_user:
            return []

        stored: list[PersonalMemoryRecord] = []
        refs = (f"session:{session_id}",) if session_id else ()

        name_match = _NAME_STATEMENT_RE.search(cleaned_user)
        if name_match:
            candidate_name = name_match.group(1).strip()
            # Filter false positives like "I am working" or "I am ready".
            if candidate_name.casefold() not in {
                "working", "designing", "building", "testing", "asking",
                "here", "ready", "back", "the", "a", "an",
            }:
                stored.append(
                    self.store_memory(
                        norm,
                        category="identity",
                        fact_key="user.name",
                        content=f"User stated their name is {candidate_name}.",
                        source="explicit_user_statement",
                        consent_id=active_consent,
                        epistemic_status="asserted",
                        confidence=0.98,
                        supporting_refs=refs,
                    )
                )

        if _CREATOR_STATEMENT_RE.search(cleaned_user):
            stored.append(
                self.store_memory(
                    norm,
                    category="relationship",
                    fact_key="user.relationship.creator",
                    content=f"User explicitly stated creator/builder relationship: {cleaned_user}",
                    source="explicit_user_statement",
                    consent_id=active_consent,
                    epistemic_status="asserted",
                    confidence=0.98,
                    supporting_refs=refs,
                )
            )

        pref_match = _PREFERENCE_STATEMENT_RE.search(cleaned_user)
        if pref_match:
            stored.append(
                self.store_memory(
                    norm,
                    category="preference",
                    fact_key=None,
                    content=f"User stated preference/profile detail: {cleaned_user}",
                    source="explicit_user_statement",
                    consent_id=active_consent,
                    epistemic_status="asserted",
                    confidence=0.92,
                    supporting_refs=refs,
                )
            )

        proj_match = _PROJECT_STATEMENT_RE.search(cleaned_user)
        if proj_match:
            topic = proj_match.group(1).strip()
            stored.append(
                self.store_memory(
                    norm,
                    category="project_memory",
                    fact_key=f"project.{re.sub(r'[^a-z0-9]+', '_', topic.casefold())[:48].strip('_')}",
                    content=f"Active project discussion: {topic} (stated: {cleaned_user})",
                    source="conversation_project_statement",
                    consent_id=active_consent,
                    epistemic_status="asserted",
                    confidence=0.95,
                    supporting_refs=refs,
                )
            )

        is_pure_recall_question = bool(
            _IDENTITY_INTENT_RE.search(cleaned_user)
            or _CONTINUITY_INTENT_RE.search(cleaned_user)
            or _LOW_SIGNAL_TURN_RE.match(cleaned_user)
        )
        if len(cleaned_user) >= 12 and not is_pure_recall_question and not stored:
            summary = cleaned_user[:240]
            if assistant_reply and assistant_reply.strip():
                safe_reply, _ = redact_sensitive_secrets(" ".join(assistant_reply.strip().split()))
                summary = f"{summary} | Assistant summary: {safe_reply[:180]}"
            stored.append(
                self.store_memory(
                    norm,
                    category="conversation_history",
                    fact_key=None,
                    content=summary,
                    source="conversation_turn",
                    consent_id=active_consent,
                    epistemic_status="asserted",
                    confidence=0.85,
                    supporting_refs=refs,
                )
            )
        return stored

    def retrieve_for_query(
        self,
        account_id: str,
        query: str,
        *,
        top_k: int = 6,
    ) -> list[PersonalMemoryRecord]:
        """Intent-aware + lexical retrieval scoped strictly to one account."""
        from artificial_human.brain.retrieval import rank_texts

        norm = _normalize_account(account_id)
        active = self.inspect_memories(norm, include_superseded=False, limit=self._max_records_per_account)
        if not active:
            return []

        cleaned_query = query.strip()
        identity_intent = bool(_IDENTITY_INTENT_RE.search(cleaned_query))
        continuity_intent = bool(_CONTINUITY_INTENT_RE.search(cleaned_query))

        ranked_lexical = rank_texts(
            cleaned_query,
            [(rec.memory_id, rec.content) for rec in active],
            limit=len(active),
        )
        lexical_scores: dict[str, float] = {mem_id: score for mem_id, score in ranked_lexical}

        scored: list[tuple[float, PersonalMemoryRecord]] = []
        for rec in active:
            score = lexical_scores.get(rec.memory_id, 0.0)
            if identity_intent and rec.category in {"identity", "relationship", "profile", "preference"}:
                score += {
                    "identity": 5.0,
                    "relationship": 4.8,
                    "profile": 3.5,
                    "preference": 2.5,
                }[rec.category]
            if continuity_intent and rec.category in {
                "project_memory",
                "shared_experience",
                "conversation_history",
            }:
                score += {
                    "project_memory": 5.0,
                    "shared_experience": 4.0,
                    "conversation_history": 3.0,
                }[rec.category]
            # Even general queries slightly prioritize active identity/relationship when lexical hits exist or when query asks generally.
            if score > 0.0:
                score += 0.25 * rec.confidence
                scored.append((score, rec))

        if not scored and (identity_intent or continuity_intent):
            return []
        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
        return [rec for _, rec in scored[: max(1, top_k)]]

    def answer_personal_query_without_llm(
        self,
        account_id: str,
        query: str,
        *,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Deterministically recall identity/relationship/project continuity without calling an LLM."""
        norm = _normalize_account(account_id)
        matches = self.retrieve_for_query(norm, query, top_k=top_k)
        if not matches:
            return {
                "known": False,
                "account_id": norm,
                "query": query,
                "answer": (
                    "I do not have any stored personal profile, relationship, or prior project "
                    "memories for this account yet."
                ),
                "supporting_memories": [],
                "citations": [],
                "llm_used": False,
            }

        lines = []
        citations = []
        for rec in matches:
            lines.append(f"- [{rec.category} | {rec.memory_id} | {rec.source}] {rec.content}")
            citations.append(
                {
                    "memory_id": rec.memory_id,
                    "category": rec.category,
                    "fact_key": rec.fact_key,
                    "source": rec.source,
                    "epistemic_status": rec.epistemic_status,
                    "version": rec.version,
                    "updated_at": rec.updated_at,
                }
            )
        answer = "Based on stored personal memories for your account:\n" + "\n".join(lines)
        return {
            "known": True,
            "account_id": norm,
            "query": query,
            "answer": answer,
            "supporting_memories": [rec.as_dict() for rec in matches],
            "citations": citations,
            "llm_used": False,
        }


__all__ = [
    "PersonalConsentGrant",
    "PersonalMemoryCategory",
    "PersonalMemoryManager",
    "PersonalMemoryRecord",
    "VALID_PERSONAL_CATEGORIES",
]
