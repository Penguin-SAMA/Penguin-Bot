"""Snapshot mutable /删除数据 records on the caller's connection."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

DeletionKind = Literal["chat", "long_term", "both"]

# History preserves the plan, scores and logs. Wishes have no provenance in
# the existing schema: the wish list includes both diary and manual additions.
_HISTORY = ("life_summaries", "life_memories", "life_wishes")
_ALL_EXTRA = ("life_items", "life_days", "personality_scores", "personality_log")
_RELATIONSHIPS = "personality_relationships"
_LABELS = {
    "life_summaries": "生活日记",
    "life_memories": "角色记忆",
    "life_wishes": "愿望（含手动添加）",
    "life_items": "计划事项",
    "life_days": "生活日",
    "personality_scores": "人格属性",
    "personality_log": "人格变化日志",
}


def _scope(table: str, kind: DeletionKind, persona_id: str, uid: str) -> tuple[str, tuple[str, ...]]:
    if table == _RELATIONSHIPS and kind == "chat":
        return "persona_id = ? AND user_id = ?", (persona_id, uid)
    return "persona_id = ?", (persona_id,)


def role_generation_key(persona_id: str) -> str:
    # Distinct from both numeric QQ IDs and the "persona:" isolated QQ keys.
    return f"life-deletion:{persona_id}"


def _encoded(row: tuple) -> bytes:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()


def memory_versions(conn: sqlite3.Connection, uid: str, through_id: int) -> Iterator[tuple[int, bytes]]:
    # Model edits reuse IDs (even within one timestamp). Re-indexing a vector
    # doesn't change the fact the user previewed; skip that potentially large blob.
    rows = conn.execute(
        "SELECT id, category, content, importance FROM memories WHERE user_id = ? AND id <= ?",
        (uid, through_id),
    )
    for row in rows:
        yield row[0], hashlib.sha256(_encoded(row[1:])).digest()


@dataclass(frozen=True)
class TableSnapshot:
    table: str
    count: int
    digest: bytes


@dataclass(frozen=True)
class RoleDeletion:
    persona_id: str
    generation: int
    tables: tuple[TableSnapshot, ...]

    @classmethod
    def capture(cls, conn: sqlite3.Connection, persona_id: str, uid: str, kind: DeletionKind) -> RoleDeletion:
        tables = () if kind == "long_term" else _HISTORY + (_ALL_EXTRA if kind == "both" else ()) + (_RELATIONSHIPS,)
        generation = 0
        if tables:
            row = conn.execute(
                "SELECT generation FROM deletion_generations WHERE user_id = ?", (role_generation_key(persona_id),)
            ).fetchone()
            generation = 0 if row is None else int(row[0])
        snapshots = []
        for table in tables:
            where, params = _scope(table, kind, persona_id, uid)
            # Some tables use natural keys, and timestamps have only second
            # precision. Count/MAX(id)/updated_at alone miss same-key edits.
            rows = conn.execute(f"SELECT rowid, * FROM {table} WHERE {where} ORDER BY rowid", params)
            digest = hashlib.sha256()
            count = 0
            for row in rows:
                digest.update(_encoded(tuple(row)))
                digest.update(b"\n")
                count += 1
            snapshots.append(TableSnapshot(table, count, digest.digest()))
        return cls(persona_id, generation, tuple(snapshots))

    def delete(self, conn: sqlite3.Connection, uid: str, kind: DeletionKind) -> dict[str, int]:
        """Only after revalidation, with the same write transaction still held."""
        counts = {}
        for snapshot in self.tables:
            where, params = _scope(snapshot.table, kind, self.persona_id, uid)
            counts[snapshot.table] = conn.execute(f"DELETE FROM {snapshot.table} WHERE {where}", params).rowcount
        if kind == "chat":
            # Keep days and their plans, but release work that read the erased
            # history in the same commit that invalidates its generation.
            # A late/cancelled model response must never touch a new claim.
            conn.execute(
                "UPDATE life_days SET status = 'pending', plan_attempts = MAX(0, plan_attempts - 1) "
                "WHERE persona_id = ? AND status = 'planning'", (self.persona_id,),
            )
            conn.execute(
                "UPDATE life_days SET status = 'planned', summary_attempts = MAX(0, summary_attempts - 1) "
                "WHERE persona_id = ? AND status = 'summary_pending'", (self.persona_id,),
            )
        return counts

    def describe(self, kind: DeletionKind, counts: dict[str, int]) -> str:
        if not self.tables:
            return ""
        shared = "、".join(f"{_LABELS[t.table]} {counts[t.table]} 条" for t in self.tables if t.table in _LABELS)
        relationship = "本 QQ、当前记录模式的关系（怒气）" if kind == "chat" else "所有 QQ、所有记录模式的关系（怒气）"
        return (
            f"\n当前角色「{self.persona_id}」的共享数据（影响使用该角色的所有 QQ）：{shared}。"
            f"\n当前角色下，{relationship} {counts[_RELATIONSHIPS]} 条。"
        )
