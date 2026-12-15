"""Append-only, SHA-256 hash-chained audit ledger.

Each entry commits to the hash of the previous entry, so any modification,
deletion or reordering of recorded events breaks verification. Prompts and
other sensitive payloads are stored as SHA-256 digests, not as raw text.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

GENESIS_HASH = "0" * 64


class AuditEntry(BaseModel):
    """A single immutable ledger record."""

    model_config = ConfigDict(frozen=True)

    index: int
    timestamp: str
    event_type: str
    actor: str
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


def sha256_hex(text: str) -> str:
    """Return the hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(body: dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)


def _compute_hash(body: dict[str, Any]) -> str:
    return sha256_hex(_canonical(body))


class AuditLedger:
    """Thread-safe append-only ledger with optional JSONL persistence.

    Entries are only ever appended. ``verify()`` recomputes the whole chain and
    reports whether it is intact.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._entries: list[AuditEntry] = []
        self._lock = threading.Lock()
        self._path = Path(path) if path is not None else None
        if self._path is not None and self._path.exists():
            self._load()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def entries(self) -> tuple[AuditEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def record(
        self,
        event_type: str,
        actor: str,
        details: dict[str, Any] | None = None,
        *,
        prompt: str | None = None,
    ) -> AuditEntry:
        """Append an event. If ``prompt`` is given, only its digest is stored."""
        payload: dict[str, Any] = dict(details or {})
        if prompt is not None:
            payload["prompt_sha256"] = sha256_hex(prompt)
        with self._lock:
            prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
            body = {
                "index": len(self._entries),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "actor": actor,
                "details": payload,
                "prev_hash": prev_hash,
            }
            entry = AuditEntry(**body, entry_hash=_compute_hash(body))
            self._entries.append(entry)
            if self._path is not None:
                self._persist(entry)
            return entry

    def verify(self) -> bool:
        """Return True only if every link and hash in the chain is valid."""
        with self._lock:
            return self._verify_entries(self._entries)

    @staticmethod
    def _verify_entries(entries: list[AuditEntry]) -> bool:
        prev_hash = GENESIS_HASH
        for position, entry in enumerate(entries):
            if entry.index != position or entry.prev_hash != prev_hash:
                return False
            body = entry.model_dump(exclude={"entry_hash"})
            if _compute_hash(body) != entry.entry_hash:
                return False
            prev_hash = entry.entry_hash
        return True

    def _persist(self, entry: AuditEntry) -> None:
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(entry.model_dump_json() + "\n")

    def _load(self) -> None:
        assert self._path is not None
        loaded: list[AuditEntry] = []
        with self._path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    loaded.append(AuditEntry.model_validate_json(line))
        if not self._verify_entries(loaded):
            raise ValueError(f"Audit ledger at {self._path} failed chain verification")
        self._entries = loaded


__all__ = ["AuditEntry", "AuditLedger", "GENESIS_HASH", "sha256_hex"]
