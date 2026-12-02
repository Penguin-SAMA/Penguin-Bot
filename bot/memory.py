from __future__ import annotations

import logging
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .embedding import cosine_scores, unpack_embedding
from .schemas import MemoryOps

logger = logging.getLogger(__name__)

MAX_MESSAGE_CONTENT_CHARS = 12000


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


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def extract_tokens(text: str) -> set[str]:
    """轻量中英文分词（英文按词，中文按相邻两个字），用于关键词检索。"""
    text = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_]{2,}", text))
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.update(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def keyword_relevance(query_tokens: set[str], text: str) -> float:
    """关键词重合度，取值 0~1，与余弦相似度处在同一量纲。"""
    if not query_tokens:
        return 0.0
    overlap = len(query_tokens & extract_tokens(text))
    return min(overlap, 4) / min(len(query_tokens), 4)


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

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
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
                """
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

    # -------------------- 对话记录 --------------------

    def add_message(self, user_id: str, role: str, content: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO messages (user_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (user_id, role, content[:MAX_MESSAGE_CONTENT_CHARS], _now_iso()),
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

    def list_memories(self, user_id: str) -> list[MemoryItem]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, category, content, importance, created_at, updated_at, embedding
            FROM memories
            WHERE user_id = ?
            ORDER BY importance DESC, updated_at DESC, id DESC
            """,
            (user_id,),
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

    def set_memory_embeddings(self, pairs: list[tuple[int, bytes]]) -> None:
        with self._conn:
            self._conn.executemany(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                [(blob, mid) for mid, blob in pairs],
            )

    def get_relevant_memories(
        self,
        user_id: str,
        query: str,
        limit: int,
        query_embedding: np.ndarray | None,
    ) -> list[MemoryItem]:
        """按重要度、话题相关度与新鲜度综合排序；有查询向量时用余弦相似度，否则用关键词重合度。"""
        items = self.list_memories(user_id)
        if not items or limit <= 0:
            return []

        if query_embedding is not None:
            missing = [m.id for m in items if m.embedding is None]
            if missing:
                raise RuntimeError(f"长期记忆 {missing} 缺少向量，语义检索前必须先补算")
            matrix = np.stack([unpack_embedding(m.embedding) for m in items])  # type: ignore[arg-type]
            relevance = np.clip(cosine_scores(query_embedding, matrix), 0.0, 1.0).tolist()
        else:
            query_tokens = extract_tokens(query)
            relevance = [keyword_relevance(query_tokens, m.content) for m in items]

        now = datetime.now()
        scored: list[tuple[float, MemoryItem]] = []
        for item, rel in zip(items, relevance):
            score = item.importance * 1.5 + rel * 10.0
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
        items = self.list_memories(user_id)
        core = [m for m in items if m.importance >= 4 or m.category in ("profile", "relationship")][:core_limit]
        if recalled_limit <= 0:
            return core

        chosen_ids = {m.id for m in core}
        pool = self.get_relevant_memories(
            user_id,
            query=query,
            limit=len(core) + recalled_limit,
            query_embedding=query_embedding,
        )
        extras = [m for m in pool if m.id not in chosen_ids][:recalled_limit]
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
        embedding: bytes | None,
    ) -> int:
        with self._conn:
            self._upsert_memory(user_id, category, content, importance, embedding, _now_iso())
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
        return cur.rowcount > 0

    def apply_memory_ops(
        self,
        user_id: str,
        ops: MemoryOps,
        embeddings: dict[str, bytes] | None,
    ) -> dict[str, int]:
        """应用记忆增删改与日程提醒；调用方负责在 `with store.conn:` 事务中调用。

        embeddings 为 None 表示未启用语义向量；否则必须包含每条新增/更新内容的向量。
        """
        stats = {"added": 0, "updated": 0, "deleted": 0, "reminders": 0}
        now = _now_iso()
        now_dt = datetime.now()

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

        for rem in ops.reminders:
            if rem.remind_time <= now_dt:
                logger.warning("模型提取的提醒时间 %s 已经过去，已忽略：%s", rem.remind_at, rem.content)
                continue
            if self._insert_reminder(user_id, rem.remind_time, rem.content, now):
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
        if remind_at <= datetime.now():
            raise ValueError(f"提醒时间 {remind_at} 已经过去")
        with self._conn:
            self._insert_reminder(user_id, remind_at, content, _now_iso())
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
