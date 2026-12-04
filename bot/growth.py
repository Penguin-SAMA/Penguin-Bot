from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from .config import GrowthConfig
from .schemas import ReflectionResult

logger = logging.getLogger(__name__)
PERSONA_RULE_TAG_RE = re.compile(r"\[(?:persona|rule|人设)\s*[:：]\s*([^\]]+)\]", re.IGNORECASE)

_REFLECTION_SCHEMA = """
    CREATE TABLE IF NOT EXISTS reflections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        summary TEXT NOT NULL,
        last_message_id INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_reflections_user ON reflections(user_id, id DESC);

    CREATE TABLE IF NOT EXISTS reflection_cursors (
        user_id TEXT PRIMARY KEY,
        last_message_id INTEGER NOT NULL
    );
"""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def extract_and_strip_persona_tags(reply: str) -> tuple[str, list[str]]:
    """提取回复中所有的 [persona:规则] / [人设:规则] 标记并从正文中剥离。"""
    rules: list[str] = []
    for match in PERSONA_RULE_TAG_RE.finditer(reply):
        rule = match.group(1).strip()[:120]
        if rule and rule not in rules:
            rules.append(rule)
    cleaned = PERSONA_RULE_TAG_RE.sub("", reply).strip()
    return cleaned, rules


@dataclass
class PersonaRule:
    id: int
    user_id: str
    rule: str
    updated_at: datetime


@dataclass
class GrowthTrait:
    id: int
    user_id: str
    trait: str
    updated_at: datetime


@dataclass
class LearnedExpression:
    id: int
    user_id: str
    trigger_context: str
    expression: str
    confidence: int
    updated_at: datetime


@dataclass
class ReflectionRecord:
    id: int
    user_id: str
    summary: str
    last_message_id: int
    created_at: datetime


class GrowthManager:
    """自主学习与成长：动态人格特质、表达习惯与阶段性反思记录。"""

    def __init__(self, conn: sqlite3.Connection, config: GrowthConfig) -> None:
        self._conn = conn
        self.config = config
        with self._conn:
            self._conn.executescript(
                _REFLECTION_SCHEMA + """
                CREATE TABLE IF NOT EXISTS growth_traits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    trait TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (user_id, trait)
                );

                CREATE TABLE IF NOT EXISTS expressions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    trigger_context TEXT NOT NULL,
                    expression TEXT NOT NULL,
                    confidence INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (user_id, expression)
                );

                CREATE TABLE IF NOT EXISTS persona_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    rule TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (user_id, rule)
                );
                """
            )

    def update_config(self, config: GrowthConfig) -> None:
        self.config = config

    # -------------------- 查询 --------------------

    def list_traits(self, user_id: str) -> list[GrowthTrait]:
        rows = self._conn.execute(
            "SELECT id, user_id, trait, updated_at FROM growth_traits WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
        return [
            GrowthTrait(
                id=int(r["id"]),
                user_id=str(r["user_id"]),
                trait=str(r["trait"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    def list_expressions(self, user_id: str) -> list[LearnedExpression]:
        rows = self._conn.execute(
            """
            SELECT id, user_id, trigger_context, expression, confidence, updated_at
            FROM expressions
            WHERE user_id = ?
            ORDER BY confidence DESC, id ASC
            """,
            (user_id,),
        ).fetchall()
        return [
            LearnedExpression(
                id=int(r["id"]),
                user_id=str(r["user_id"]),
                trigger_context=str(r["trigger_context"]),
                expression=str(r["expression"]),
                confidence=int(r["confidence"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    def get_latest_reflection(self, user_id: str) -> ReflectionRecord | None:
        r = self._conn.execute(
            "SELECT id, user_id, summary, last_message_id, created_at FROM reflections "
            "WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        if r is None:
            return None
        return ReflectionRecord(
            id=int(r["id"]),
            user_id=str(r["user_id"]),
            summary=str(r["summary"]),
            last_message_id=int(r["last_message_id"]),
            created_at=datetime.fromisoformat(r["created_at"]),
        )

    def get_last_reflected_message_id(self, user_id: str) -> int:
        row = self._conn.execute(
            """
            SELECT MAX(
                COALESCE((SELECT last_message_id FROM reflections
                          WHERE user_id = :user_id ORDER BY id DESC LIMIT 1), 0),
                COALESCE((SELECT last_message_id FROM reflection_cursors WHERE user_id = :user_id), 0)
            ) AS last_message_id
            """,
            {"user_id": user_id},
        ).fetchone()
        return int(row["last_message_id"])

    def list_persona_rules(self, user_id: str) -> list[PersonaRule]:
        rows = self._conn.execute(
            "SELECT id, user_id, rule, updated_at FROM persona_rules WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
        return [
            PersonaRule(
                id=int(r["id"]),
                user_id=str(r["user_id"]),
                rule=str(r["rule"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    # -------------------- 修改 --------------------

    def add_persona_rule(self, user_id: str, rule: str) -> PersonaRule:
        """即时记录一条用户明确提出的高优先级人设/互动要求。"""
        clean = rule.strip()[:120]
        if not clean:
            raise ValueError("人设要求不能为空")
        now = _now_iso()
        with self._conn:
            self._conn.execute(
                "INSERT INTO persona_rules (user_id, rule, created_at, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(user_id, rule) DO UPDATE SET updated_at = excluded.updated_at",
                (user_id, clean, now, now),
            )
            if self.config.max_persona_rules > 0:
                self._conn.execute(
                    """
                    DELETE FROM persona_rules WHERE user_id = ? AND id NOT IN (
                        SELECT id FROM persona_rules WHERE user_id = ?
                        ORDER BY updated_at DESC, id DESC LIMIT ?
                    )
                    """,
                    (user_id, user_id, self.config.max_persona_rules),
                )
        row = self._conn.execute(
            "SELECT id, user_id, rule, updated_at FROM persona_rules WHERE user_id = ? AND rule = ?",
            (user_id, clean),
        ).fetchone()
        return PersonaRule(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            rule=str(row["rule"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def delete_persona_rule(self, user_id: str, rule_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM persona_rules WHERE id = ? AND user_id = ?", (rule_id, user_id)
            )
        return cur.rowcount > 0

    def delete_trait(self, user_id: str, trait_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM growth_traits WHERE id = ? AND user_id = ?", (trait_id, user_id)
            )
        return cur.rowcount > 0

    def delete_expression(self, user_id: str, expr_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM expressions WHERE id = ? AND user_id = ?", (expr_id, user_id)
            )
        return cur.rowcount > 0

    def apply_reflection(
        self,
        user_id: str,
        result: ReflectionResult,
        last_message_id: int,
    ) -> dict[str, int]:
        """在调用方的事务中应用反思结果的成长部分，并写入反思记录。"""
        stats = {"traits_added": 0, "traits_updated": 0, "traits_deleted": 0, "expr_added": 0, "expr_deleted": 0}
        now = _now_iso()
        conn = self._conn

        for tid in result.traits_delete:
            if conn.execute("DELETE FROM growth_traits WHERE id = ? AND user_id = ?", (tid, user_id)).rowcount:
                stats["traits_deleted"] += 1
            else:
                logger.warning("反思要求删除不存在的成长特质 #%d，已忽略", tid)

        for upd in result.traits_update:
            cur = conn.execute(
                "UPDATE OR REPLACE growth_traits SET trait = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (upd.trait[:80], now, upd.id, user_id),
            )
            if cur.rowcount:
                stats["traits_updated"] += 1
            else:
                logger.warning("反思要求更新不存在的成长特质 #%d，已忽略", upd.id)

        for trait in result.traits_add:
            trait = trait.strip()[:80]
            if not trait:
                continue
            conn.execute(
                "INSERT INTO growth_traits (user_id, trait, created_at, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(user_id, trait) DO UPDATE SET updated_at = excluded.updated_at",
                (user_id, trait, now, now),
            )
            stats["traits_added"] += 1

        for eid in result.expr_delete:
            if conn.execute("DELETE FROM expressions WHERE id = ? AND user_id = ?", (eid, user_id)).rowcount:
                stats["expr_deleted"] += 1
            else:
                logger.warning("反思要求删除不存在的表达习惯 #%d，已忽略", eid)

        for expr in result.expr_add:
            conn.execute(
                """
                INSERT INTO expressions (user_id, trigger_context, expression, confidence, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, expression) DO UPDATE SET
                    trigger_context = excluded.trigger_context,
                    confidence = MAX(confidence, excluded.confidence),
                    updated_at = excluded.updated_at
                """,
                (user_id, expr.trigger.strip()[:40], expr.expression.strip()[:60], expr.confidence, now),
            )
            stats["expr_added"] += 1

        self._trim_to_limits(user_id)
        conn.execute(
            "INSERT INTO reflections (user_id, summary, last_message_id, created_at) VALUES (?, ?, ?, ?)",
            (user_id, result.summary.strip()[:300], last_message_id, now),
        )
        return stats

    def _trim_to_limits(self, user_id: str) -> None:
        """超出上限时删除最旧的成长特质、置信度最低的表达习惯，防止 System Prompt 膨胀。"""
        self._conn.execute(
            """
            DELETE FROM growth_traits WHERE user_id = ? AND id NOT IN (
                SELECT id FROM growth_traits WHERE user_id = ? ORDER BY updated_at DESC, id DESC LIMIT ?
            )
            """,
            (user_id, user_id, self.config.max_traits),
        )
        self._conn.execute(
            """
            DELETE FROM expressions WHERE user_id = ? AND id NOT IN (
                SELECT id FROM expressions WHERE user_id = ?
                ORDER BY confidence DESC, updated_at DESC, id DESC LIMIT ?
            )
            """,
            (user_id, user_id, self.config.max_expressions),
        )

    def format_growth_report(self, user_id: str, bot_name: str) -> str:
        rules = self.list_persona_rules(user_id)
        traits = self.list_traits(user_id)
        exprs = self.list_expressions(user_id)
        latest = self.get_latest_reflection(user_id)

        lines = [f"【{bot_name}的成长档案】"]
        if rules:
            lines.append("🎭 你明确要求的人设调整（最高优先级）：")
            lines.extend(f"  #{r.id} {r.rule}" for r in rules)
        else:
            lines.append("🎭 你明确要求的人设调整：（暂无，聊天中直接提要求即可自动记住）")

        if traits:
            lines.append("🌱 动态成长特质：")
            lines.extend(f"  #{t.id} {t.trait}" for t in traits)
        else:
            lines.append("🌱 动态成长特质：（还在慢慢了解你）")

        if exprs:
            lines.append("💬 学到的表达与默契：")
            for e in exprs:
                ctx = f"[{e.trigger_context}] " if e.trigger_context else ""
                lines.append(f"  #{e.id} {ctx}{e.expression} (★{e.confidence})")
        else:
            lines.append("💬 学到的表达与默契：（暂无）")

        if latest is not None:
            lines.append(f"📝 最近反思（{latest.created_at:%Y-%m-%d %H:%M}）：{latest.summary}")
        else:
            lines.append("📝 最近反思：（尚未触发过深度反思，可发 /反思 手动触发）")

        lines.append("提示：可用 /删要求 <编号>、/删成长 <编号> 或 /删表达 <编号> 删除任意条目。")
        return "\n".join(lines)
