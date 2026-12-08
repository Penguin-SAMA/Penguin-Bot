"""人格属性：慢变量、按角色保存，驱动语气与生活习惯。

P0/P1 先提供：分数读写、每日限额、均值回归、MBTI 展示、动态上下文与
`/人格` 报告。生气/哄与日常行为耦合留到后续阶段。
"""

from __future__ import annotations

import logging
import random
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from .config import DispositionConfig, PersonaConfig, PersonalityConfig

logger = logging.getLogger(__name__)

AXES = ("laziness", "sociability", "imagination", "agreeableness", "temper", "clinginess")
AXIS_LABELS = {
    "laziness": "懒惰",
    "sociability": "外向",
    "imagination": "想象力",
    "agreeableness": "温和",
    "temper": "脾气",
    "clinginess": "黏人",
}
_AXIS_ALIASES = {
    "懒惰": "laziness", "lazy": "laziness", "laziness": "laziness",
    "外向": "sociability", "sociability": "sociability", "extroversion": "sociability",
    "想象力": "imagination", "imagination": "imagination",
    "温和": "agreeableness", "agreeableness": "agreeableness",
    "脾气": "temper", "temper": "temper",
    "黏人": "clinginess", "clinginess": "clinginess",
}
_REVERSION_AXIS = "*"
SULK_TAG_RE = re.compile(r"\[(?:sulk|生气|需要哄)\s*(?:[:：]\s*([^\]]{0,80}))?\]", re.IGNORECASE)
_STRONG_COMFORT = ("对不起", "抱歉", "我错了", "别生气", "原谅我", "是我不好", "不该")
_MEDIUM_COMFORT = ("抱抱", "哄你", "心疼", "不气", "摸摸", "亲亲", "乖", "别不开心", "理理我")
_WEAK_COMFORT = ("怎么啦", "还在生气", "气消", "别不理我")
_HURT_PATTERNS = (
    "不想理你", "你根本", "不在乎我", "对你失望", "讨厌你",
    "别跟我说话", "别理我", "又忘了", "气死我",
)


def extract_and_strip_sulk_tag(reply: str) -> tuple[str, str | None]:
    """提取 [sulk:原因] 并从正文中剥离；没有标签时原样返回。"""
    match = SULK_TAG_RE.search(reply)
    reason = None
    if match is not None and match.group(1) is not None:
        reason = match.group(1).strip()[:80] or None
    cleaned = SULK_TAG_RE.sub("", reply).strip()
    return cleaned, reason


def comfort_score(text: str) -> float:
    if any(word in text for word in _STRONG_COMFORT):
        return 35.0
    if any(word in text for word in _MEDIUM_COMFORT):
        return 22.0
    if any(word in text for word in _WEAK_COMFORT):
        return 10.0
    return 0.0


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class PersonalityLogEntry:
    day: str
    axis: str
    delta: float
    reason: str
    created_at: datetime


class PersonalityStore:
    """人格分数与变化流水；不做业务判断。"""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS personality_scores (
                    persona_id TEXT NOT NULL,
                    axis TEXT NOT NULL,
                    value REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (persona_id, axis)
                );

                CREATE TABLE IF NOT EXISTS personality_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    axis TEXT NOT NULL,
                    delta REAL NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_personality_log_day
                    ON personality_log(persona_id, day, axis);

                CREATE TABLE IF NOT EXISTS personality_relationships (
                    persona_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    sulk REAL NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (persona_id, user_id)
                );
                """
            )

    def get_scores(self, persona_id: str) -> dict[str, float]:
        rows = self._conn.execute(
            "SELECT axis, value FROM personality_scores WHERE persona_id = ?", (persona_id,)
        ).fetchall()
        return {str(row["axis"]): float(row["value"]) for row in rows}

    def set_score(self, persona_id: str, axis: str, value: float, now: datetime) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO personality_scores (persona_id, axis, value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(persona_id, axis) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (persona_id, axis, value, _iso(now)),
            )

    def log(self, persona_id: str, day: str, axis: str, delta: float, reason: str, now: datetime) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO personality_log (persona_id, day, axis, delta, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (persona_id, day, axis, delta, reason, _iso(now)),
            )

    def used_today(self, persona_id: str, day: str, axis: str) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(ABS(delta)), 0) AS used FROM personality_log "
            "WHERE persona_id = ? AND day = ? AND axis = ? AND reason NOT IN ('reversion', 'reset')",
            (persona_id, day, axis),
        ).fetchone()
        return 0.0 if row is None else float(row["used"])

    def has_reverted(self, persona_id: str, day: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM personality_log WHERE persona_id = ? AND day = ? AND reason = 'reversion' LIMIT 1",
            (persona_id, day),
        ).fetchone()
        return row is not None

    def recent_log(self, persona_id: str, limit: int = 6) -> list[PersonalityLogEntry]:
        rows = self._conn.execute(
            "SELECT day, axis, delta, reason, created_at FROM personality_log "
            "WHERE persona_id = ? AND axis != ? ORDER BY id DESC LIMIT ?",
            (persona_id, _REVERSION_AXIS, limit),
        ).fetchall()
        return [
            PersonalityLogEntry(
                day=str(row["day"]),
                axis=str(row["axis"]),
                delta=float(row["delta"]),
                reason=str(row["reason"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def prune(self, persona_id: str, before: date) -> int:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM personality_log WHERE persona_id = ? AND day < ?",
                (persona_id, before.isoformat()),
            )
        return cur.rowcount

    # -------------------- 关系状态（生气/哄） --------------------

    def get_relationship(self, persona_id: str, user_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM personality_relationships WHERE persona_id = ? AND user_id = ?",
            (persona_id, user_id),
        ).fetchone()
        return None if row is None else dict(row)

    def set_relationship(self, persona_id: str, user_id: str, sulk: float, reason: str, now: datetime) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO personality_relationships (persona_id, user_id, sulk, reason, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(persona_id, user_id) DO UPDATE SET
                    sulk = excluded.sulk,
                    reason = excluded.reason,
                    updated_at = excluded.updated_at
                """,
                (persona_id, user_id, sulk, reason[:80], _iso(now)),
            )

    def clear_relationship(self, persona_id: str, user_id: str) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM personality_relationships WHERE persona_id = ? AND user_id = ?",
                (persona_id, user_id),
            )

    def purge_relationships(self, persona_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM personality_relationships WHERE persona_id = ?", (persona_id,))

    def purge_all(self, persona_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM personality_scores WHERE persona_id = ?", (persona_id,))
            self._conn.execute("DELETE FROM personality_log WHERE persona_id = ?", (persona_id,))
            self._conn.execute("DELETE FROM personality_relationships WHERE persona_id = ?", (persona_id,))


class PersonalityManager:
    def __init__(
        self,
        conn: sqlite3.Connection,
        config: PersonalityConfig,
        *,
        persona_provider: Callable[[], PersonaConfig],
        persona_id_provider: Callable[[], str],
        now_fn: Callable[[], datetime] = datetime.now,
        rng: random.Random | None = None,
    ) -> None:
        self.store = PersonalityStore(conn)
        self.config = config
        self._persona_provider = persona_provider
        self._persona_id_provider = persona_id_provider
        self.now_fn = now_fn
        self.rng = rng or random.Random()

    def update_config(self, config: PersonalityConfig) -> None:
        self.config = config

    @property
    def persona(self) -> PersonaConfig:
        return self._persona_provider()

    @property
    def persona_id(self) -> str:
        return str(self._persona_id_provider())

    @property
    def base(self) -> dict[str, float]:
        return self.persona.disposition.values()

    # -------------------- 分数 --------------------

    def scores(self, now: datetime | None = None) -> dict[str, float]:
        now = now or self.now_fn()
        self._ensure_daily_reversion(now)
        stored = self.store.get_scores(self.persona_id)
        base = self.base
        return {axis: _clamp(stored.get(axis, base[axis])) for axis in AXES}

    def _ensure_daily_reversion(self, now: datetime) -> None:
        if self.config.daily_reversion <= 0:
            return
        persona_id = self.persona_id
        day = now.date().isoformat()
        if self.store.has_reverted(persona_id, day):
            return
        base = self.base
        stored = self.store.get_scores(persona_id)
        for axis in AXES:
            current = _clamp(stored.get(axis, base[axis]))
            target = current + (base[axis] - current) * self.config.daily_reversion
            delta = target - current
            if abs(delta) >= 0.01:
                self.store.set_score(persona_id, axis, _clamp(target), now)
                self.store.log(persona_id, day, axis, delta, "reversion", now)
        # 用一条 0 变化流水标记今天已回归
        self.store.log(persona_id, day, _REVERSION_AXIS, 0.0, "reversion", now)
        self.store.prune(persona_id, now.date() - timedelta(days=90))

    def apply(
        self,
        axis: str,
        delta: float,
        reason: str,
        now: datetime | None = None,
        *,
        count_against_cap: bool = True,
    ) -> float:
        now = now or self.now_fn()
        canonical = _AXIS_ALIASES.get(axis)
        if canonical is None:
            logger.warning("忽略未知人格属性：%s", axis)
            return 0.0
        if not self.config.enabled or abs(delta) < 0.001:
            return 0.0
        persona_id = self.persona_id
        day = now.date().isoformat()
        if count_against_cap:
            used = self.store.used_today(persona_id, day, canonical)
            remaining = max(0.0, self.config.max_daily_change - used)
            if remaining <= 0:
                return 0.0
            delta = max(-remaining, min(remaining, delta))
        current = self.scores(now).get(canonical, self.base[canonical])
        target = _clamp(current + delta)
        actual = target - current
        if abs(actual) < 0.001:
            return 0.0
        self.store.set_score(persona_id, canonical, target, now)
        self.store.log(persona_id, day, canonical, actual, reason[:80], now)
        logger.info("人格属性变化 [%s] %s %+.2f（%s）", persona_id, canonical, actual, reason[:40])
        return actual

    def reset(self, now: datetime | None = None, user_id: str | None = None) -> str:
        now = now or self.now_fn()
        persona_id = self.persona_id
        base = self.base
        for axis in AXES:
            current = self.scores(now).get(axis, base[axis])
            self.store.set_score(persona_id, axis, base[axis], now)
            if abs(base[axis] - current) >= 0.01:
                self.store.log(persona_id, now.date().isoformat(), axis, base[axis] - current, "reset", now)
        if user_id:
            self.clear_sulk(user_id)
        return "已把人格属性重置为角色基础值。" + ("并清除了当前怒气。" if user_id else "")

    # -------------------- 行为与总结 --------------------

    def apply_life_event(
        self, event_kind: str, item_kind: str = "", now: datetime | None = None, detail: str = "",
    ) -> None:
        if not self.config.enabled or not self.config.update_from_life:
            return
        now = now or self.now_fn()
        if event_kind == "sleep_delay":
            try:
                delay = int(detail.replace("min", "").strip())
            except ValueError:
                delay = 0
            if delay > 60:
                self.apply("laziness", 0.5, f"熬夜 {delay} 分钟", now)
            return
        mapping = {
            ("skipped", "study"): (1.5, "翘课/没写作业"),
            ("skipped", "chore"): (1.0, "家务拖延"),
            ("skipped", "hobby"): (0.3, "没做想做的事"),
            ("skipped", "impulse"): (0.3, "临时起意没做成"),
            ("done", "study"): (-0.8, "完成学习任务"),
            ("done", "chore"): (-0.5, "完成家务"),
        }
        delta = mapping.get((event_kind, item_kind))
        if delta is not None:
            self.apply("laziness", delta[0], delta[1], now)

    def apply_summary_deltas(self, deltas: list[Any], now: datetime | None = None) -> None:
        if not self.config.enabled or not self.config.update_from_summary:
            return
        now = now or self.now_fn()
        for delta in deltas or []:
            axis = delta.get("axis") if isinstance(delta, dict) else getattr(delta, "axis", None)
            value = delta.get("delta") if isinstance(delta, dict) else getattr(delta, "delta", None)
            reason = delta.get("reason") if isinstance(delta, dict) else getattr(delta, "reason", "")
            if axis is None or value is None:
                continue
            if axis == "laziness":
                value = max(-0.5, min(0.5, float(value)))
            else:
                limit = self.config.max_summary_delta
                value = max(-limit, min(limit, float(value)))
            self.apply(axis, value, f"日记：{reason or '今日总结'}", now)

    def proactive_multiplier(self, now: datetime | None = None) -> float:
        if not self.config.enabled:
            return 1.0
        values = self.scores(now)
        multiplier = 1.0 + (values["sociability"] - 50) / 100 * 0.6 + (values["clinginess"] - 50) / 100 * 0.4
        return max(0.3, min(2.0, multiplier))

    # -------------------- 生气 / 哄 --------------------

    def sulk_state(self, user_id: str, now: datetime | None = None) -> tuple[float, str]:
        if not self.config.enabled or not self.config.sulk_enabled:
            return 0.0, ""
        now = now or self.now_fn()
        row = self.store.get_relationship(self.persona_id, user_id)
        if row is None:
            return 0.0, ""
        sulk = max(0.0, min(100.0, float(row["sulk"])))
        reason = str(row["reason"] or "")
        updated_at = datetime.fromisoformat(row["updated_at"])
        hours = max(0.0, (now - updated_at).total_seconds() / 3600.0)
        if hours > self.config.sulk_grace_hours and sulk > 0:
            decay = (hours - self.config.sulk_grace_hours) * self.config.sulk_decay_per_hour
            sulk = max(0.0, sulk - decay)
            if sulk <= 0:
                self.store.clear_relationship(self.persona_id, user_id)
                return 0.0, ""
            self.store.set_relationship(self.persona_id, user_id, sulk, reason, now)
        return sulk, reason

    def trigger_sulk(self, user_id: str, reason: str, now: datetime | None = None) -> float:
        if not self.config.enabled or not self.config.sulk_enabled:
            return 0.0
        now = now or self.now_fn()
        temper = self.scores(now)["temper"]
        severity = max(20.0, min(80.0, 35.0 + temper * 0.3))
        current, current_reason = self.sulk_state(user_id, now)
        sulk = max(current, severity)
        final_reason = (reason or current_reason or "有点不开心")[:80]
        self.store.set_relationship(self.persona_id, user_id, sulk, final_reason, now)
        logger.info("人格进入生气状态 [%s] 怒气=%.0f（%s）", self.persona_id, sulk, final_reason)
        return sulk

    def maybe_trigger_from_emotion(
        self, user_id: str, emotion_label: str, mood: float, now: datetime | None = None,
    ) -> float:
        if not self.config.sulk_emotion_fallback:
            return 0.0
        if mood > 25 or not any(word in emotion_label for word in ("生气", "恼火", "愤怒", "不爽")):
            return 0.0
        return self.trigger_sulk(user_id, f"因为{emotion_label}", now)

    def maybe_trigger_from_user_text(
        self, user_id: str, text: str, now: datetime | None = None,
    ) -> float:
        if not self.config.sulk_text_fallback or not text:
            return 0.0
        if any(word in text for word in _HURT_PATTERNS):
            current, _ = self.sulk_state(user_id, now)
            if current > 0:
                return 0.0
            return self.trigger_sulk(user_id, "被你的话伤到了", now)
        return 0.0

    def comfort(self, user_id: str, text: str, now: datetime | None = None) -> tuple[bool, bool]:
        """用户安慰/道歉时降低怒气；返回 (是否有变化, 是否已经和好)。"""
        if not self.config.enabled or not self.config.sulk_enabled:
            return False, False
        score = comfort_score(text)
        if score <= 0:
            return False, False
        now = now or self.now_fn()
        sulk, reason = self.sulk_state(user_id, now)
        if sulk <= 0:
            return False, False
        temper = self.scores(now)["temper"]
        recovery = min(45.0, score * (1.3 - temper / 200))
        remaining = max(0.0, sulk - recovery)
        if remaining <= 10:
            self.store.clear_relationship(self.persona_id, user_id)
            logger.info("人格和好 [%s]", self.persona_id)
            return True, True
        self.store.set_relationship(self.persona_id, user_id, remaining, reason, now)
        logger.info("人格怒气下降 [%s] %.0f -> %.0f", self.persona_id, sulk, remaining)
        return True, False

    def clear_sulk(self, user_id: str) -> None:
        self.store.clear_relationship(self.persona_id, user_id)

    def suppresses_proactive(self, user_id: str, now: datetime | None = None) -> bool:
        if not self.config.enabled or not self.config.sulk_enabled:
            return False
        sulk, _ = self.sulk_state(user_id, now)
        return sulk >= self.config.proactive_suppression_threshold

    def purge_all(self) -> None:
        self.store.purge_all(self.persona_id)

    def format_sulk(self, user_id: str, now: datetime | None = None) -> str:
        sulk, reason = self.sulk_state(user_id, now)
        if sulk <= 0:
            return "当前没有在生 TA 的气。"
        return f"当前怒气：{sulk:.0f}/100（原因：{reason or '有点不开心'}）"


    # -------------------- 展示 --------------------

    def mbti(self, scores: dict[str, float] | None = None) -> str:
        values = scores or self.scores()
        return "".join(
            (
                "E" if values.get("sociability", 50) >= 50 else "I",
                "N" if values.get("imagination", 50) >= 50 else "S",
                "F" if values.get("agreeableness", 50) >= 50 else "T",
                "J" if values.get("laziness", 50) < 50 else "P",
            )
        )

    def prompt_context(
        self, user_id: str | None = None, now: datetime | None = None, comforted: bool = False,
    ) -> str | None:
        """返回 2~3 行可感知的人格倾向，不出现数字。"""
        if not self.config.enabled:
            return None
        now = now or self.now_fn()
        values = self.scores(now)
        lines: list[str] = []

        def add(text: str) -> None:
            if len(lines) < 3 and text not in lines:
                lines.append(text)

        sulk, reason = self.sulk_state(user_id, now) if user_id else (0.0, "")
        if sulk >= self.config.sulk_threshold:
            add(
                f"你还在生 TA 的气（{reason or '有点不开心'}）。回复要冷淡、短，不要主动示好；"
                "只有 TA 认真哄你/道歉才会慢慢消气。"
            )
            if comforted:
                add("TA 刚哄了你，虽然还在气，但可以稍微软一点点。")
            return "\n".join(lines)
        if sulk > 0:
            add(f"你还有点不高兴（{reason or '有点不开心'}），语气可以偏冷，但还会回消息。")
        if comforted:
            add("TA 刚哄了你，可以慢慢软化，但别立刻完全翻篇。")
        if sulk <= 0:
            if values["laziness"] >= 70:
                add("最近的你有点懒，能拖就拖；作业、家务容易找借口，回复也更短。")
            elif values["laziness"] <= 30:
                add("最近你挺自律，答应的事会尽量做到。")
            if values["sociability"] >= 70:
                add("你话多、爱分享，遇到有趣的事会主动找对方。")
            elif values["sociability"] <= 30:
                add("你话少、慢热，不太主动找话题。")
            if values["imagination"] >= 70:
                add("你脑洞大，偶尔会用比喻或中二的说法。")
            if values["agreeableness"] <= 30:
                add("你说话有点嘴硬，容易带刺。")
            elif values["agreeableness"] >= 70:
                add("你说话偏软，舍不得说重话。")
            if values["temper"] >= 70:
                add("你脾气有点急，容易上头，但消气也快。")
            elif values["temper"] <= 30:
                add("你脾气很好，很少真的生气。")
            if values["clinginess"] >= 70:
                add("你比较黏人，对方久不回会失落。")
            elif values["clinginess"] <= 30:
                add("你比较独立，不太打扰对方。")
        return "\n".join(lines) if lines else None

    def format_report(self, now: datetime | None = None, user_id: str | None = None) -> str:
        now = now or self.now_fn()
        values = self.scores(now)
        base = self.base
        lines = [f"【{self.persona.name} 的人格属性】"]
        for axis in AXES:
            lines.append(
                f"{AXIS_LABELS[axis]}：{values[axis]:.0f}/100（基础 {base[axis]:.0f}）"
            )
        if self.config.mbti_display:
            lines.append(f"MBTI：{self.mbti(values)}（仅展示）")
        if user_id:
            lines.append(self.format_sulk(user_id, now))
        entries = self.store.recent_log(self.persona_id, limit=6)
        if entries:
            lines.append("最近变化：")
            for entry in entries:
                sign = "+" if entry.delta >= 0 else ""
                lines.append(
                    f"- {entry.created_at:%m-%d %H:%M} {AXIS_LABELS.get(entry.axis, entry.axis)} "
                    f"{sign}{entry.delta:.1f}（{entry.reason}）"
                )
        return "\n".join(lines)

    def adjust_style(
        self, style: str, *, user_id: str | None = None, rng: random.Random | None = None,
    ) -> str:
        """根据人格微调回复风格；调用方仍可用情绪/生活覆盖。"""
        if not self.config.enabled:
            return style
        values = self.scores()
        rng = rng or self.rng
        if user_id:
            sulk, _ = self.sulk_state(user_id)
            if sulk >= self.config.sulk_threshold:
                return "tiny" if sulk >= 60 else "one"
        if values["laziness"] >= 70 and style in {"two", "burst"} and rng.random() < 0.5:
            return "one"
        if values["sociability"] >= 70 and style in {"one", "tiny"} and rng.random() < 0.3:
            return "two"
        if values["sociability"] <= 30 and style in {"two", "burst"} and rng.random() < 0.3:
            return "one"
        return style
