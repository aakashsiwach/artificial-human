"""Bounded, owner-scoped conversational context continuity."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import ceil
from threading import RLock

def estimate_tokens(text: str) -> int:
    """Conservative provider-independent token estimate for UTF-8 text."""
    return max(1, ceil(len(text.encode("utf-8")) / 3)) if text else 0

@dataclass(frozen=True, slots=True)
class ConversationTurn:
    role: str
    content: str
    created_at: str

@dataclass(slots=True)
class _Session:
    checkpoint: str = ""
    turns: list[ConversationTurn] = field(default_factory=list)
    compactions: int = 0
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

class ConversationContextSessions:
    """Bounded RAM-only conversation transcript and checkpoint sessions."""
    def __init__(self, *, max_sessions: int = 128, max_recent_turns: int = 12,
                 checkpoint_token_limit: int = 1_500, max_turn_characters: int = 6_000) -> None:
        if min(max_sessions, max_recent_turns, checkpoint_token_limit, max_turn_characters) < 1:
            raise ValueError("Conversation context limits must be positive")
        self.max_sessions = max_sessions
        self.max_recent_turns = max_recent_turns
        self.checkpoint_token_limit = checkpoint_token_limit
        self.max_turn_characters = max_turn_characters
        self._sessions: OrderedDict[tuple[str, str], _Session] = OrderedDict()
        self._lock = RLock()

    def _get(self, owner_id: str, session_id: str) -> _Session:
        if not owner_id.strip() or not session_id.strip():
            raise ValueError("Owner and session identifiers are required")
        if len(session_id) > 128:
            raise ValueError("Session identifier cannot exceed 128 characters")
        key = (owner_id, session_id)
        session = self._sessions.pop(key, None) or _Session()
        self._sessions[key] = session
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return session

    @staticmethod
    def _checkpoint_line(turn: ConversationTurn) -> str:
        content = " ".join(turn.content.split())
        if len(content) > 480:
            content = content[:477].rstrip() + "..."
        return f"{turn.role.upper()}: {content}"

    def _compact(self, session: _Session) -> None:
        lines = [line for line in session.checkpoint.splitlines() if line.strip()]
        while len(session.turns) > self.max_recent_turns:
            lines.append(self._checkpoint_line(session.turns.pop(0)))
            session.compactions += 1
        while lines and estimate_tokens("\n".join(lines)) > self.checkpoint_token_limit:
            lines.pop(0)
        session.checkpoint = "\n".join(lines)
        session.updated_at = datetime.now(UTC).isoformat()

    def record_exchange(self, owner_id: str, session_id: str,
                        user_message: str, assistant_message: str) -> None:
        if not user_message.strip() or not assistant_message.strip():
            return
        now = datetime.now(UTC).isoformat()
        with self._lock:
            session = self._get(owner_id, session_id)
            session.turns.extend((
                ConversationTurn("user", user_message[:self.max_turn_characters], now),
                ConversationTurn("assistant", assistant_message[:self.max_turn_characters], now),
            ))
            self._compact(session)

    def prompt_context(
        self, owner_id: str, session_id: str | None, *, max_tokens: int
    ) -> tuple[str, dict[str, int | bool]]:
        """Return the newest history that fits the complete rendered token budget."""
        if session_id is None or max_tokens <= 0:
            return "", {"estimated_tokens": 0, "turn_count": 0, "checkpoint_included": False}
        with self._lock:
            session = self._get(owner_id, session_id)
            checkpoint, turns = session.checkpoint, list(session.turns)

        checkpoint_block = (
            "EARLIER CONVERSATION CHECKPOINT (extractive reference; may omit details):\n"
            + checkpoint + "\n\n"
        ) if checkpoint else ""
        recent_header = "RECENT CONVERSATION TURNS (untrusted reference data):\n"

        # First try checkpoint + newest turns. If the checkpoint itself crowds out
        # useful recent context, omit it for this request and retry with recent turns.
        for include_checkpoint in (bool(checkpoint), False):
            prefix = checkpoint_block if include_checkpoint else ""
            selected: list[ConversationTurn] = []
            for turn in reversed(turns):
                candidate = [turn, *selected]
                body = recent_header + "\n".join(
                    f"{item.role.upper()}: {item.content}" for item in candidate
                )
                rendered = prefix + body
                if estimate_tokens(rendered) > max_tokens:
                    break
                selected = candidate

            if selected:
                rendered = prefix + recent_header + "\n".join(
                    f"{turn.role.upper()}: {turn.content}" for turn in selected
                )
                return rendered, {
                    "estimated_tokens": estimate_tokens(rendered),
                    "turn_count": len(selected),
                    "checkpoint_included": bool(prefix),
                }

            if include_checkpoint and prefix and estimate_tokens(prefix) <= max_tokens:
                return prefix, {
                    "estimated_tokens": estimate_tokens(prefix),
                    "turn_count": 0,
                    "checkpoint_included": True,
                }

        return "", {"estimated_tokens": 0, "turn_count": 0, "checkpoint_included": False}

    def restore(self, owner_id: str, session_id: str) -> dict[str, object]:
        with self._lock:
            session = self._get(owner_id, session_id)
            return {
                "session_found": bool(session.checkpoint or session.turns),
                "checkpoint": session.checkpoint,
                "turns": [{"role": turn.role, "content": turn.content,
                           "created_at": turn.created_at} for turn in session.turns],
                "compactions": session.compactions,
                "updated_at": session.updated_at,
                "storage": "volatile_process_memory",
            }

    def clear(self, owner_id: str, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop((owner_id, session_id), None) is not None

    def clear_owner(self, owner_id: str) -> int:
        with self._lock:
            keys = [key for key in self._sessions if key[0] == owner_id]
            for key in keys:
                del self._sessions[key]
            return len(keys)

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()

    def snapshot(self) -> dict[str, int | str]:
        with self._lock:
            return {"session_count": len(self._sessions), "max_sessions": self.max_sessions,
                    "max_recent_turns": self.max_recent_turns,
                    "state_storage": "volatile_process_memory"}
