from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from .db_schema import REFLECTION_SCHEMA
from .deletion import DeletionKind, RoleDeletion, memory_versions, role_generation_key
from .retrieval import retrieval_scores
from .schemas import MemoryOps

logger = logging.getLogger(__name__)

MAX_MESSAGE_CONTENT_CHARS = 12000


def scoped_user_id(user_id: int | str, persona_id: str | None) -> str:
    """Keep legacy QQ keys unchanged; length-prefix role IDs to avoid collisions."""
    if persona_id is None:
        return str(user_id)
    return f"persona:{len(persona_id)}:{persona_id}:{user_id}"


@dataclass(frozen=True)
class DeletionSnapshot:
    user_id: str
    kind: DeletionKind
    generation: int
    message_count: int
    memory_count: int
    reflection_count: int
    # AUTOINCREMENT IDs make these stable bounds even if some rows are pruned.
    _message_id: int
    _memory_id: int
    _reflection_id: int
    role: RoleDeletion | None = None
    _memory_versions: frozenset[tuple[int, bytes]] | None = None

    def counts(self) -> dict[str, int]:
        counts = {"messages": self.message_count, "memories": self.memory_count, "reflections": self.reflection_count}
        if self.role is not None:
            counts.update((entry.table, entry.count) for entry in self.role.tables)
        return counts


@dataclass
class ChatMessage:
    id: int
    user_id: str
    role: str
    content: str
    created_at: datetime
    summarized: bool


@dataclass
class MemoryItem:
    id: int
    user_id: str
    category: str
    content: str
    importance: int
    created_at: datetime
    updated_at: datetime
    embedding: bytes | None


@dataclass
class ReminderItem:
    id: int
    user_id: str
    remind_at: datetime
    content: str
    status: str
    created_at: datetime


def _row_to_message(r: sqlite3.Row) -> ChatMessage:
    return ChatMessage(
        id=r["id"],
        user_id=r["user_id"],
        role=r["role"],
        content=r["content"],
        created_at=datetime.fromisoformat(r["created_at"]),
        summarized=bool(r["summarized"]),
    )


def _row_to_memory(r: sqlite3.Row) -> MemoryItem:
    return MemoryItem(
        id=r["id"],
        user_id=r["user_id"],
        category=r["category"],
        content=r["content"],
        importance=r["importance"],
        created_at=datetime.fromisoformat(r["created_at"]),
        updated_at=datetime.fromisoformat(r["updated_at"]),
        embedding=r["embedding"],
    )


def _row_to_reminder(r: sqlite3.Row) -> ReminderItem:
    return ReminderItem(
        id=r["id"],
        user_id=r["user_id"],
        remind_at=datetime.fromisoformat(r["remind_at"]),
        content=r["content"],
        status=r["status"],
        created_at=datetime.fromisoformat(r["created_at"]),
    )


class MemoryStore:
    """单文件 SQLite 持久化：对话记录、长期记忆、日程提醒与全局元数据。"""

    def __init__(self, db_path: Path, *, now_fn: Callable[[], datetime] = datetime.now) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._now = now_fn
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    summarized INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_messages_user_id
                    ON messages(user_id, id DESC);

                CREATE TABLE IF NOT EXISTS context_resets (
                    user_id TEXT PRIMARY KEY,
                    after_message_id INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS deletion_generations (
                    user_id TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    embedding BLOB,
                    UNIQUE (user_id, content)
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user_rank
                    ON memories(user_id, importance DESC, updated_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    remind_at TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'sent', 'expired')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reminders_due
                    ON reminders(status, remind_at);

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """ + REFLECTION_SCHEMA
            )

    def close(self) -> None:
        self._conn.close()

    # -------------------- 元数据 --------------------

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # -------------------- 本地数据删除 --------------------

    def get_generation(self, user_id: str) -> int:
        row = self._conn.execute(
            "SELECT generation FROM deletion_generations WHERE user_id = ?", (user_id,)
        ).fetchone()
        return 0 if row is None else int(row["generation"])

    def is_generation_current(self, user_id: str, generation: int) -> bool:
        """Check after all awaits and before the synchronous result write."""
        return self.get_generation(user_id) == generation

    def get_life_generation(self, persona_id: str) -> int:
        return self.get_generation(role_generation_key(persona_id))

    def snapshot_deletion(
        self, user_id: str, kind: DeletionKind, *, persona_id: str | None = None,
    ) -> DeletionSnapshot:
        """Read all domains from a single SQLite snapshot, without claiming a write lock."""
        if self._conn.in_transaction:
            return self._snapshot_deletion(user_id, kind, persona_id)
        with self._conn:
            self._conn.execute("BEGIN")
            return self._snapshot_deletion(user_id, kind, persona_id)

    def _snapshot_deletion(self, user_id: str, kind: DeletionKind, persona_id: str | None) -> DeletionSnapshot:
        if kind not in ("chat", "long_term", "both"):
            raise ValueError(f"Unknown deletion kind: {kind!r}")
        row = self._conn.execute(
            """
            WITH chat AS (
                SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS last_id
                FROM messages WHERE user_id = :user_id AND :chat
            ), facts AS (
                SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS last_id
                FROM memories WHERE user_id = :user_id AND :facts
            ), summaries AS (
                SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS last_id
                FROM reflections WHERE user_id = :user_id AND :chat
            )
            SELECT COALESCE((SELECT generation FROM deletion_generations WHERE user_id = :user_id), 0)
                   AS generation,
                   chat.n AS message_count, chat.last_id AS message_id,
                   facts.n AS memory_count, facts.last_id AS memory_id,
                   summaries.n AS reflection_count, summaries.last_id AS reflection_id
            FROM chat, facts, summaries
            """,
            {"user_id": user_id, "chat": kind != "long_term", "facts": kind != "chat"},
        ).fetchone()
        return DeletionSnapshot(
            user_id, kind, row["generation"], row["message_count"], row["memory_count"],
            row["reflection_count"], row["message_id"], row["memory_id"], row["reflection_id"],
            None if persona_id is None else RoleDeletion.capture(self._conn, persona_id, user_id, kind),
            frozenset(memory_versions(self._conn, user_id, row["memory_id"])) if row["memory_id"] else None,
        )

    def apply_deletion(self, snapshot: DeletionSnapshot) -> dict[str, int] | None:
        """Commit a preview once; return actual row counts, or None if stale.

        Chat removal also drops previewed reflection summaries while keeping the
        reflection cursor and learned traits. Long-term deletion leaves the raw
        source and its extraction flags unchanged.
        """
        user_id = snapshot.user_id
        with self._conn:
            if not self._conn.in_transaction:
                # Revalidate and delete in the same write transaction.
                self._conn.execute("BEGIN IMMEDIATE")
            if snapshot._memory_versions is not None and not snapshot._memory_versions.issuperset(
                memory_versions(self._conn, user_id, snapshot._memory_id)
            ):
                # Missing/pruned IDs are harmless; an in-place edit isn't.
                return None
            if snapshot.role is not None:
                if RoleDeletion.capture(self._conn, snapshot.role.persona_id, user_id, snapshot.kind) != snapshot.role:
                    return None
            updated = self._conn.execute(
                """
                INSERT INTO deletion_generations (user_id, generation)
                SELECT :user_id, :generation + 1
                WHERE :generation = COALESCE(
                    (SELECT generation FROM deletion_generations WHERE user_id = :user_id), 0
                )
                ON CONFLICT(user_id) DO UPDATE SET generation = excluded.generation
                """,
                {"user_id": user_id, "generation": snapshot.generation},
            )
            if not updated.rowcount:
                return None

            counts = {"messages": 0, "memories": 0}
            if snapshot.kind != "long_term":
                counts["messages"] = self._conn.execute(
                    "DELETE FROM messages WHERE user_id = ? AND id <= ?",
                    (user_id, snapshot._message_id),
                ).rowcount
                self._conn.execute(
                    "DELETE FROM context_resets WHERE user_id = ? AND after_message_id <= ?",
                    (user_id, snapshot._message_id),
                )
                self._conn.execute(
                    """
                    INSERT INTO reflection_cursors (user_id, last_message_id)
                    SELECT user_id, MAX(last_message_id) FROM reflections
                    WHERE user_id = ? AND id <= ?
                    GROUP BY user_id
                    ON CONFLICT(user_id) DO UPDATE
                    SET last_message_id = MAX(reflection_cursors.last_message_id, excluded.last_message_id)
                    """,
                    (user_id, snapshot._reflection_id),
                )
                reflections = self._conn.execute(
                    "DELETE FROM reflections WHERE user_id = ? AND id <= ?",
                    (user_id, snapshot._reflection_id),
                ).rowcount
            if snapshot.kind != "chat":
                counts["memories"] = self._conn.execute(
                    "DELETE FROM memories WHERE user_id = ? AND id <= ?",
                    (user_id, snapshot._memory_id),
                ).rowcount
            if snapshot.role is not None:
                counts["reflections"] = reflections if snapshot.kind != "long_term" else 0
                counts.update(snapshot.role.delete(self._conn, user_id, snapshot.kind))
                if snapshot.kind != "long_term":
                    self._conn.execute(
                        "INSERT INTO deletion_generations (user_id, generation) VALUES (?, 1) "
                        "ON CONFLICT(user_id) DO UPDATE SET generation = generation + 1",
                        (role_generation_key(snapshot.role.persona_id),),
                    )
        return counts

    # -------------------- 对话记录 --------------------

    def add_message(self, user_id: str, role: str, content: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO messages (user_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (user_id, role, content[:MAX_MESSAGE_CONTENT_CHARS], self._now().isoformat(timespec="seconds")),
            )
        return int(cur.lastrowid)

    def _context_start_id(self, user_id: str) -> int:
        row = self._conn.execute(
            "SELECT after_message_id FROM context_resets WHERE user_id = ?", (user_id,)
        ).fetchone()
        return 0 if row is None else int(row["after_message_id"])

    def reset_context(self, user_id: str) -> int:
        """清空短期上下文：之后的对话不再携带此前的消息，未整理的消息仍会进入长期记忆。"""
        start_id = self._context_start_id(user_id)
        row = self._conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS max_id, COUNT(*) AS cnt FROM messages WHERE user_id = ? AND id > ?",
            (user_id, start_id),
        ).fetchone()
        with self._conn:
            self._conn.execute(
                "INSERT INTO context_resets (user_id, after_message_id) VALUES (?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET after_message_id = excluded.after_message_id",
                (user_id, max(start_id, int(row["max_id"]))),
            )
        return int(row["cnt"])

    def get_recent_messages(self, user_id: str, limit: int) -> list[ChatMessage]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, role, content, created_at, summarized
            FROM messages
            WHERE user_id = ? AND id > ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, self._context_start_id(user_id), limit),
        ).fetchall()
        return [_row_to_message(r) for r in reversed(rows)]

    def get_recent_session_messages(
        self,
        user_id: str,
        limit: int,
        session_gap_hours: float,
        bridge_messages: int = 2,
    ) -> list[ChatMessage]:
        """按会话间隔切分短期上下文，只保留当前会话和少量桥接消息。"""
        recent = self.get_recent_messages(user_id, limit=limit)
        if session_gap_hours <= 0:
            return recent
        gap_seconds = session_gap_hours * 3600.0
        for idx in range(len(recent) - 1, 0, -1):
            if (recent[idx].created_at - recent[idx - 1].created_at).total_seconds() >= gap_seconds:
                return recent[max(0, idx - bridge_messages) :]
        return recent

    def get_messages_after_id(self, user_id: str, after_id: int, limit: int) -> list[ChatMessage]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, role, content, created_at, summarized
            FROM messages
            WHERE user_id = ? AND id > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (user_id, after_id, limit),
        ).fetchall()
        return [_row_to_message(r) for r in rows]

    def count_messages_after_id(self, user_id: str, after_id: int) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE user_id = ? AND id > ?",
            (user_id, after_id),
        ).fetchone()
        return int(row["cnt"])

    def get_last_message_time(self, user_id: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT created_at FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        return None if row is None else datetime.fromisoformat(row["created_at"])

    def get_last_user_message_time(self, user_id: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT created_at FROM messages WHERE user_id = ? AND role = 'user' ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        return None if row is None else datetime.fromisoformat(row["created_at"])

    def get_messages_between(
        self, user_id: str, start: datetime, end: datetime, limit: int = 100,
    ) -> list[ChatMessage]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, role, content, created_at, summarized
            FROM messages
            WHERE user_id = ? AND created_at >= ? AND created_at <= ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (user_id, start.isoformat(timespec="seconds"), end.isoformat(timespec="seconds"), limit),
        ).fetchall()
        return [_row_to_message(r) for r in rows]

    def get_unsummarized_messages(self, user_id: str, limit: int) -> list[ChatMessage]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, role, content, created_at, summarized
            FROM messages
            WHERE user_id = ? AND summarized = 0
            ORDER BY id ASC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        return [_row_to_message(r) for r in rows]

    def count_unsummarized_messages(self, user_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE user_id = ? AND summarized = 0",
            (user_id,),
        ).fetchone()
        return int(row["cnt"])

    def mark_messages_summarized(self, message_ids: list[int]) -> None:
        """调用方负责在 `with store.conn:` 事务中调用。"""
        placeholders = ",".join("?" for _ in message_ids)
        self._conn.execute(
            f"UPDATE messages SET summarized = 1 WHERE id IN ({placeholders})",
            message_ids,
        )

    def prune_messages(self, user_id: str, retention_limit: int) -> int:
        """删除超出保留数量的已整理旧消息，未整理的消息全部保留。"""
        with self._conn:
            cur = self._conn.execute(
                """
                DELETE FROM messages
                WHERE user_id = ? AND summarized = 1
                  AND id NOT IN (
                      SELECT id FROM messages
                      WHERE user_id = ? AND summarized = 1
                      ORDER BY id DESC LIMIT ?
                  )
                """,
                (user_id, user_id, retention_limit),
            )
        return cur.rowcount

    # -------------------- 长期记忆 --------------------

    def list_memories(self, user_id: str, limit: int | None = None) -> list[MemoryItem]:
        return self._list_memories(user_id, limit=limit)

    def count_memories(self, user_id: str) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM memories WHERE user_id = ?", (user_id,)).fetchone()[0]

    def list_memories_page(self, user_id: str, *, offset: int, limit: int) -> list[MemoryItem]:
        return self._list_memories(user_id, limit=limit, offset=offset)

    def _list_memories(
        self, user_id: str, *, limit: int | None, core_only: bool = False, offset: int = 0,
    ) -> list[MemoryItem]:
        core_filter = "AND (importance >= 4 OR category IN ('profile', 'relationship'))" if core_only else ""
        rows = self._conn.execute(
            f"""
            SELECT id, user_id, category, content, importance, created_at, updated_at, embedding
            FROM memories
            WHERE user_id = ? {core_filter}
            ORDER BY importance DESC, updated_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (user_id, -1 if limit is None else limit, offset),
        ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def list_memories_without_embedding(self) -> list[MemoryItem]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, category, content, importance, created_at, updated_at, embedding
            FROM memories
            WHERE embedding IS NULL
            ORDER BY id ASC
            """
        ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def get_relevant_memories(
        self,
        user_id: str,
        query: str,
        limit: int,
        query_embedding: np.ndarray | None,
    ) -> list[MemoryItem]:
        """按重要度、话题相关度与新鲜度综合排序；有查询向量时用余弦相似度，否则用关键词重合度。"""
        if limit <= 0:
            return []
        started = perf_counter()
        items = self.list_memories(user_id)
        ranked = self._rank_memories(items, query, limit, query_embedding)
        logger.debug("长期记忆召回：候选 %d 条，耗时 %.1f ms", len(items), (perf_counter() - started) * 1000)
        return ranked

    def _rank_memories(
        self,
        items: list[MemoryItem],
        query: str,
        limit: int,
        query_embedding: np.ndarray | None,
    ) -> list[MemoryItem]:
        if not items:
            return []

        relevance = retrieval_scores(query, query_embedding, [(m.content, m.embedding) for m in items])

        now = self._now()
        scored: list[tuple[float, MemoryItem]] = []
        for item, rel in zip(items, relevance):
            score = item.importance * 1.5 + max(0.0, min(1.0, rel)) * 10.0
            if item.category in ("profile", "preference"):
                score += 1.2
            days_ago = max(0.0, (now - item.updated_at).total_seconds() / 86400.0)
            score += 1.5 / (1.0 + math.log1p(days_ago))
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def get_tiered_memories(
        self,
        user_id: str,
        query: str,
        core_limit: int,
        recalled_limit: int,
        query_embedding: np.ndarray | None,
    ) -> list[MemoryItem]:
        """常驻核心画像 + 本轮话题召回，去重合并。"""
        started = perf_counter()
        if recalled_limit <= 0 and core_limit >= 0:
            core = self._list_memories(user_id, limit=core_limit, core_only=True) if core_limit else []
            logger.debug("长期记忆核心读取：读取 %d 条，耗时 %.1f ms", len(core), (perf_counter() - started) * 1000)
            return core
        items = self.list_memories(user_id)
        core = [m for m in items if m.importance >= 4 or m.category in ("profile", "relationship")][:core_limit]
        if recalled_limit <= 0:
            return core

        chosen_ids = {m.id for m in core}
        pool = self._rank_memories(
            items,
            query=query,
            limit=len(core) + recalled_limit,
            query_embedding=query_embedding,
        )
        extras = [m for m in pool if m.id not in chosen_ids][:recalled_limit]
        logger.debug("长期记忆分层召回：候选 %d 条，耗时 %.1f ms", len(items), (perf_counter() - started) * 1000)
        return core + extras

    def _upsert_memory(
        self,
        user_id: str,
        category: str,
        content: str,
        importance: int,
        embedding: bytes | None,
        now: str,
    ) -> bool:
        """写入一条记忆；内容已存在时提升重要度并刷新时间。返回是否为新增。"""
        existing = self._conn.execute(
            "SELECT id, importance FROM memories WHERE user_id = ? AND content = ?",
            (user_id, content),
        ).fetchone()
        if existing is not None:
            self._conn.execute(
                "UPDATE memories SET category = ?, importance = ?, updated_at = ?, "
                "embedding = COALESCE(?, embedding) WHERE id = ?",
                (category, max(int(existing["importance"]), importance), now, embedding, existing["id"]),
            )
            return False
        self._conn.execute(
            """
            INSERT INTO memories (user_id, category, content, importance, created_at, updated_at, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, category, content, importance, now, now, embedding),
        )
        return True

    def add_memory(
        self,
        user_id: str,
        content: str,
        category: str,
        importance: int,
        embedding: bytes | None = None,
    ) -> int:
        with self._conn:
            self._upsert_memory(user_id, category, content, importance, embedding, self._now().isoformat(timespec="seconds"))
        row = self._conn.execute(
            "SELECT id FROM memories WHERE user_id = ? AND content = ?", (user_id, content)
        ).fetchone()
        return int(row["id"])

    def delete_memory(self, user_id: str, memory_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            )
            if not cur.rowcount:
                return False
            self._conn.execute(
                """
                INSERT INTO deletion_generations (user_id, generation) VALUES (?, 1)
                ON CONFLICT(user_id) DO UPDATE SET generation = generation + 1
                """,
                (user_id,),
            )
        return True

    def apply_memory_ops(
        self,
        user_id: str,
        ops: MemoryOps,
        embeddings: dict[str, bytes] | None,
        *,
        reminder_user_id: str | None = None,
    ) -> dict[str, int]:
        """应用记忆增删改与日程提醒；调用方负责在 `with store.conn:` 事务中调用。

        embeddings 为 None 表示未启用语义向量；否则必须包含每条新增/更新内容的向量。
        reminder_user_id 可指定提醒对应的真实 QQ，未指定时沿用 user_id。
        """
        stats = {"added": 0, "updated": 0, "deleted": 0, "reminders": 0}
        now_dt = self._now()
        now = now_dt.isoformat(timespec="seconds")

        def vector_for(content: str) -> bytes | None:
            return None if embeddings is None else embeddings[content]

        for mid in ops.delete:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (mid, user_id))
            if cur.rowcount:
                stats["deleted"] += 1
            else:
                logger.warning("模型要求删除不存在的记忆 #%d，已忽略", mid)

        for upd in ops.update:
            row = self._conn.execute(
                "SELECT id FROM memories WHERE id = ? AND user_id = ?", (upd.id, user_id)
            ).fetchone()
            if row is None:
                logger.warning("模型要求更新不存在的记忆 #%d，已忽略", upd.id)
                continue
            duplicate = self._conn.execute(
                "SELECT id FROM memories WHERE user_id = ? AND content = ? AND id != ?",
                (user_id, upd.content, upd.id),
            ).fetchone()
            if duplicate is not None:
                # 更新后的内容与另一条记忆相同：合并为一条
                self._conn.execute("DELETE FROM memories WHERE id = ?", (upd.id,))
                self._upsert_memory(user_id, upd.category, upd.content, upd.importance, vector_for(upd.content), now)
            else:
                self._conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, category = ?, importance = ?, updated_at = ?, embedding = ?
                    WHERE id = ?
                    """,
                    (upd.content, upd.category, upd.importance, now, vector_for(upd.content), upd.id),
                )
            stats["updated"] += 1

        for add in ops.add:
            is_new = self._upsert_memory(
                user_id, add.category, add.content, add.importance, vector_for(add.content), now
            )
            stats["added" if is_new else "updated"] += 1

        reminder_owner = user_id if reminder_user_id is None else reminder_user_id
        for rem in ops.reminders:
            if rem.remind_time <= now_dt:
                logger.warning("模型提取的提醒时间 %s 已经过去，已忽略：%s", rem.remind_at, rem.content)
                continue
            if self._insert_reminder(reminder_owner, rem.remind_time, rem.content, now):
                stats["reminders"] += 1

        return stats

    # -------------------- 日程提醒 --------------------

    def _insert_reminder(self, user_id: str, remind_at: datetime, content: str, now: str) -> bool:
        iso_time = remind_at.replace(second=0, microsecond=0).isoformat(timespec="minutes")
        existing = self._conn.execute(
            "SELECT id FROM reminders WHERE user_id = ? AND remind_at = ? AND content = ? AND status = 'pending'",
            (user_id, iso_time, content),
        ).fetchone()
        if existing is not None:
            return False
        self._conn.execute(
            "INSERT INTO reminders (user_id, remind_at, content, created_at) VALUES (?, ?, ?, ?)",
            (user_id, iso_time, content, now),
        )
        return True

    def add_reminder(self, user_id: str, remind_at: datetime, content: str) -> int:
        now = self._now()
        if remind_at <= now:
            raise ValueError(f"提醒时间 {remind_at} 已经过去")
        with self._conn:
            self._insert_reminder(user_id, remind_at, content, now.isoformat(timespec="seconds"))
        row = self._conn.execute(
            "SELECT id FROM reminders WHERE user_id = ? AND remind_at = ? AND content = ? AND status = 'pending'",
            (user_id, remind_at.replace(second=0, microsecond=0).isoformat(timespec="minutes"), content),
        ).fetchone()
        return int(row["id"])

    def list_pending_reminders(self, user_id: str) -> list[ReminderItem]:
        rows = self._conn.execute(
            "SELECT id, user_id, remind_at, content, status, created_at FROM reminders "
            "WHERE user_id = ? AND status = 'pending' ORDER BY remind_at ASC",
            (user_id,),
        ).fetchall()
        return [_row_to_reminder(r) for r in rows]

    def get_due_reminders(self, now: datetime) -> list[ReminderItem]:
        rows = self._conn.execute(
            "SELECT id, user_id, remind_at, content, status, created_at FROM reminders "
            "WHERE status = 'pending' AND remind_at <= ? ORDER BY remind_at ASC",
            (now.isoformat(timespec="minutes"),),
        ).fetchall()
        return [_row_to_reminder(r) for r in rows]

    def set_reminder_status(self, reminder_id: int, status: str) -> None:
        with self._conn:
            self._conn.execute("UPDATE reminders SET status = ? WHERE id = ?", (status, reminder_id))

    def delete_reminder(self, user_id: str, reminder_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM reminders WHERE id = ? AND user_id = ? AND status = 'pending'",
                (reminder_id, user_id),
            )
        return cur.rowcount > 0
