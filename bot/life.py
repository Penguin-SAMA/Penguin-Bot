"""拟人化「日常作息与生活模拟」：每日计划、执行、熬夜/起晚与后台总结。

模型只在两个时点介入：生成当天计划、写睡前日记。其余状态推进全部是本地概率逻辑，
并持久化在 SQLite，保证重启、热重载、人设切换后行为一致。
"""

from __future__ import annotations

import json
import logging
import random
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

from .config import CalendarConfig, LifeConfig, PersonaConfig, RoutineSlot, parse_clock
from .memory import MemoryStore
from .personality import greeting_multiplier
from .schemas import LifePlan, LifePlanItem, LifeSummary

logger = logging.getLogger(__name__)

ANCHOR_KINDS = frozenset({"routine", "work", "promise"})
BASE_DONE = {
    "routine": 0.95,
    "work": 0.98,
    "promise": 1.0,
    "hobby": 0.65,
    "chore": 0.50,
    "impulse": 0.70,
}
PROCRASTINATION_WEIGHT = {
    "routine": 0.0,
    "work": 0.0,
    "promise": 0.0,
    "hobby": 0.8,
    "chore": 1.0,
    "impulse": 0.6,
}
FORGET_WEIGHT = {"hobby": 0.8, "chore": 1.0, "impulse": 0.8}
_CHRONOTYPE_NIGHT_PROBABILITY = {"early_bird": 0.10, "neutral": 0.25, "night_owl": 0.40}
_MAX_ATTEMPTS = 3
_MISSED_MARKER = "上次离线时错过"
_STUDY_KEYWORDS = ("上课", "学校", "作业", "复习", "考试", "论文", "课")


def _slot_kind(activity: str) -> str:
    return "study" if any(keyword in activity for keyword in _STUDY_KEYWORDS) else "routine"


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _day_from_key(day: str) -> date:
    return date.fromisoformat(day)


def _dt_at(day: str, minute: int) -> datetime:
    """以「生活日」当天的 00:00 为基准，按分钟换算；跨午夜用 >1440 表示。"""
    return datetime.combine(_day_from_key(day), time()) + timedelta(minutes=minute)


def _display(dt: datetime) -> str:
    return dt.strftime("%H:%M")


@dataclass(frozen=True)
class LifeDay:
    persona_id: str
    day: str
    day_kind: str
    wake_at: datetime
    sleep_at: datetime
    sleep_delay_min: int
    restedness: float
    status: str
    plan_attempts: int
    summary_attempts: int
    sleep_decided: bool
    mood_start: float | None
    energy_start: float | None
    updated_at: datetime


@dataclass(frozen=True)
class LifeItem:
    id: int
    persona_id: str
    day: str
    seq: int
    kind: str
    title: str
    planned_start: datetime
    planned_end: datetime
    availability: str
    status: str
    attempts: int
    actual_start: datetime | None
    actual_end: datetime | None
    note: str


@dataclass
class LifeSnapshot:
    day: LifeDay
    now: datetime
    current: LifeItem | None
    next_item: LifeItem | None
    items: list[LifeItem]
    asleep: bool
    availability: str
    activity: str
    completed_today: int
    unfinished_titles: list[str]
    last_completed: LifeItem | None
    slept_hours: float | None


@dataclass
class LifeEvent:
    kind: str
    item: LifeItem | None = None
    detail: str = ""


@dataclass(frozen=True)
class EffectiveTraits:
    """从最近行为里缓慢学到的倾向；始终受基础人设约束。"""

    procrastination: float
    forgetfulness: float
    night_owl_probability: float
    chronotype: str
    sample_items: int
    avg_sleep_delay: float


@dataclass
class LifeTick:
    plan_needed: bool = False
    summary_needed: bool = False
    summary_day: str | None = None
    events: list[LifeEvent] = field(default_factory=list)


class LifeStore:
    """生活状态持久化；只负责 SQL，不做概率决策。"""

    def __init__(self, conn: sqlite3.Connection, *, now_fn: Callable[[], datetime] = datetime.now) -> None:
        self._conn = conn
        self._now = now_fn
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS life_days (
                    persona_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    day_kind TEXT NOT NULL,
                    wake_at TEXT NOT NULL,
                    sleep_at TEXT NOT NULL,
                    sleep_delay_min INTEGER NOT NULL DEFAULT 0,
                    restedness REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    plan_attempts INTEGER NOT NULL DEFAULT 0,
                    summary_attempts INTEGER NOT NULL DEFAULT 0,
                    sleep_decided INTEGER NOT NULL DEFAULT 0,
                    mood_start REAL,
                    energy_start REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (persona_id, day)
                );

                CREATE TABLE IF NOT EXISTS life_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    planned_start TEXT NOT NULL,
                    planned_end TEXT NOT NULL,
                    availability TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'planned',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    actual_start TEXT,
                    actual_end TEXT,
                    note TEXT NOT NULL DEFAULT '',
                    UNIQUE (persona_id, day, seq)
                );
                CREATE INDEX IF NOT EXISTS idx_life_items_due
                    ON life_items(persona_id, status, planned_start);

                CREATE TABLE IF NOT EXISTS life_summaries (
                    persona_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    diary TEXT NOT NULL,
                    facts_json TEXT NOT NULL,
                    highlights_json TEXT NOT NULL,
                    tomorrow_intent_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (persona_id, day)
                );

                CREATE TABLE IF NOT EXISTS life_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT,
                    UNIQUE (persona_id, content)
                );

                CREATE TABLE IF NOT EXISTS life_wishes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    UNIQUE (persona_id, content)
                );
                """
            )

    # -------------------- life_days --------------------

    def get_day(self, persona_id: str, day: str) -> LifeDay | None:
        row = self._conn.execute(
            "SELECT * FROM life_days WHERE persona_id = ? AND day = ?", (persona_id, day)
        ).fetchone()
        return None if row is None else self._row_to_day(row)

    def insert_day(self, day: LifeDay) -> None:
        row = self._conn.execute(
            "SELECT * FROM life_days WHERE persona_id = ? AND day = ?", (day.persona_id, day.day)
        ).fetchone()
        if row is not None:
            return
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO life_days (
                    persona_id, day, day_kind, wake_at, sleep_at, sleep_delay_min, restedness,
                    status, plan_attempts, summary_attempts, sleep_decided, mood_start, energy_start,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    day.persona_id, day.day, day.day_kind, _iso(day.wake_at), _iso(day.sleep_at),
                    day.sleep_delay_min, day.restedness, day.status, day.plan_attempts,
                    day.summary_attempts, int(day.sleep_decided), day.mood_start, day.energy_start,
                    _iso(day.updated_at), _iso(day.updated_at),
                ),
            )

    def update_day(self, persona_id: str, day: str, **fields: Any) -> None:
        allowed = {
            "sleep_at", "sleep_delay_min", "restedness", "status", "plan_attempts",
            "summary_attempts", "sleep_decided", "updated_at",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        if "updated_at" not in updates:
            updates["updated_at"] = self._now()
        for key in ("sleep_at", "updated_at"):
            value = updates.get(key)
            if isinstance(value, datetime):
                updates[key] = _iso(value)
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self._conn:
            self._conn.execute(
                f"UPDATE life_days SET {assignments} WHERE persona_id = ? AND day = ?",
                (*updates.values(), persona_id, day),
            )

    def claim_plan(self, persona_id: str, day: str, now: datetime) -> bool:
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE life_days
                SET status = 'planning', plan_attempts = plan_attempts + 1, updated_at = ?
                WHERE persona_id = ? AND day = ? AND status = 'pending'
                """,
                (_iso(now), persona_id, day),
            )
        return cur.rowcount > 0

    def finish_plan(self, persona_id: str, day: str, items: list[LifeItem], now: datetime) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "UPDATE life_days SET status = 'planned', updated_at = ? "
                "WHERE persona_id = ? AND day = ? AND status = 'planning'",
                (_iso(now), persona_id, day),
            )
            if cur.rowcount == 0:
                return False
            self._conn.execute("DELETE FROM life_items WHERE persona_id = ? AND day = ?", (persona_id, day))
            self._conn.executemany(
                """
                INSERT INTO life_items (
                    persona_id, day, seq, kind, title, planned_start, planned_end,
                    availability, status, attempts, actual_start, actual_end, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item.persona_id, item.day, item.seq, item.kind, item.title,
                        _iso(item.planned_start), _iso(item.planned_end), item.availability,
                        item.status, item.attempts,
                        None if item.actual_start is None else _iso(item.actual_start),
                        None if item.actual_end is None else _iso(item.actual_end),
                        item.note,
                    )
                    for item in items
                ],
            )
        return True

    def update_day_status(self, persona_id: str, day: str, status: str, now: datetime) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE life_days SET status = ?, updated_at = ? WHERE persona_id = ? AND day = ?",
                (status, _iso(now), persona_id, day),
            )

    def claim_summary(self, persona_id: str, day: str, now: datetime) -> bool:
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE life_days
                SET status = 'summary_pending', summary_attempts = summary_attempts + 1, updated_at = ?
                WHERE persona_id = ? AND day = ? AND status = 'planned'
                """,
                (_iso(now), persona_id, day),
            )
        return cur.rowcount > 0

    # -------------------- life_items --------------------

    def get_items(self, persona_id: str, day: str) -> list[LifeItem]:
        rows = self._conn.execute(
            "SELECT * FROM life_items WHERE persona_id = ? AND day = ? ORDER BY seq ASC", (persona_id, day)
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def insert_item(self, item: LifeItem) -> int:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO life_items (
                    persona_id, day, seq, kind, title, planned_start, planned_end,
                    availability, status, attempts, actual_start, actual_end, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.persona_id, item.day, item.seq, item.kind, item.title,
                    _iso(item.planned_start), _iso(item.planned_end), item.availability,
                    item.status, item.attempts,
                    None if item.actual_start is None else _iso(item.actual_start),
                    None if item.actual_end is None else _iso(item.actual_end),
                    item.note,
                ),
            )
        return int(cur.lastrowid)

    def update_item(self, item_id: int, **fields: Any) -> None:
        allowed = {
            "status", "attempts", "planned_start", "planned_end", "actual_start",
            "actual_end", "note", "availability", "title",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        for key in ("planned_start", "planned_end", "actual_start", "actual_end"):
            if key in updates and isinstance(updates[key], datetime):
                updates[key] = _iso(updates[key])
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self._conn:
            self._conn.execute(f"UPDATE life_items SET {assignments} WHERE id = ?", (*updates.values(), item_id))

    def count_impulses(self, persona_id: str, day: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM life_items WHERE persona_id = ? AND day = ? AND kind = 'impulse'",
            (persona_id, day),
        ).fetchone()
        return 0 if row is None else int(row["n"])

    def trait_stats(self, persona_id: str, since: date, until: date | None = None) -> tuple[int, int, int]:
        extra = " AND day < ?" if until is not None else ""
        params: list[Any] = [persona_id, since.isoformat()]
        if until is not None:
            params.append(until.isoformat())
        row = self._conn.execute(
            f"""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN status = 'skipped' THEN 1 ELSE 0 END), 0) AS skipped,
                COALESCE(SUM(CASE WHEN attempts > 0 AND status != 'skipped' THEN 1 ELSE 0 END), 0) AS postponed
            FROM life_items
            WHERE persona_id = ? AND day >= ?{extra} AND kind IN ('hobby', 'chore', 'impulse')
            """,
            params,
        ).fetchone()
        if row is None:
            return 0, 0, 0
        return int(row["total"]), int(row["skipped"]), int(row["postponed"])

    def sleep_delay_stats(self, persona_id: str, since: date) -> tuple[int, float]:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS n, COALESCE(AVG(sleep_delay_min), 0) AS avg_delay
            FROM life_days
            WHERE persona_id = ? AND day >= ? AND sleep_decided = 1
            """,
            (persona_id, since.isoformat()),
        ).fetchone()
        return (0, 0.0) if row is None else (int(row["n"]), float(row["avg_delay"]))

    def recent_titles(self, persona_id: str, since: date) -> set[str]:
        rows = self._conn.execute(
            "SELECT title FROM life_items WHERE persona_id = ? AND day >= ?",
            (persona_id, since.isoformat()),
        ).fetchall()
        return {str(row["title"]) for row in rows}

    def prune_items(self, persona_id: str, before: date) -> int:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM life_items WHERE persona_id = ? AND day < ?",
                (persona_id, before.isoformat()),
            )
        return cur.rowcount

    # -------------------- summaries / memories --------------------

    def get_summary(self, persona_id: str, day: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM life_summaries WHERE persona_id = ? AND day = ?", (persona_id, day)
        ).fetchone()
        return None if row is None else dict(row)

    def list_summaries(self, persona_id: str, since: date) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM life_summaries WHERE persona_id = ? AND day >= ? ORDER BY day DESC",
            (persona_id, since.isoformat()),
        ).fetchall()
        return [dict(row) for row in rows]

    def insert_summary(
        self,
        persona_id: str,
        day: str,
        diary: str,
        facts: list[dict[str, Any]],
        highlights: list[str],
        tomorrow_intent: list[str],
        now: datetime,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO life_summaries
                    (persona_id, day, diary, facts_json, highlights_json, tomorrow_intent_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(persona_id, day) DO UPDATE SET
                    diary = excluded.diary,
                    facts_json = excluded.facts_json,
                    highlights_json = excluded.highlights_json,
                    tomorrow_intent_json = excluded.tomorrow_intent_json,
                    created_at = excluded.created_at
                """,
                (
                    persona_id, day, diary, json.dumps(facts, ensure_ascii=False),
                    json.dumps(highlights, ensure_ascii=False),
                    json.dumps(tomorrow_intent, ensure_ascii=False), _iso(now),
                ),
            )

    def add_life_memory(self, persona_id: str, content: str, importance: int, now: datetime) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO life_memories (persona_id, content, importance, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(persona_id, content) DO UPDATE SET
                    importance = MAX(importance, excluded.importance)
                """,
                (persona_id, content, importance, _iso(now)),
            )

    def list_life_memories(self, persona_id: str, limit: int) -> list[str]:
        rows = self._conn.execute(
            "SELECT content FROM life_memories WHERE persona_id = ? "
            "ORDER BY importance DESC, id DESC LIMIT ?",
            (persona_id, limit),
        ).fetchall()
        return [str(row["content"]) for row in rows]

    # -------------------- 愿望清单 --------------------

    def add_wish(self, persona_id: str, content: str, now: datetime) -> int | None:
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO life_wishes (persona_id, content, status, created_at) VALUES (?, ?, 'open', ?) "
                "ON CONFLICT(persona_id, content) DO NOTHING",
                (persona_id, content[:120], _iso(now)),
            )
        return int(cur.lastrowid) if cur.rowcount else None

    def list_wishes(self, persona_id: str, *, status: str = "open", limit: int = 10) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT id, content, status, created_at, completed_at FROM life_wishes "
            "WHERE persona_id = ? AND status = ? ORDER BY id ASC LIMIT ?",
            (persona_id, status, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def complete_wish(self, persona_id: str, wish_id: int, now: datetime) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "UPDATE life_wishes SET status = 'done', completed_at = ? "
                "WHERE id = ? AND persona_id = ? AND status = 'open'",
                (_iso(now), wish_id, persona_id),
            )
        return cur.rowcount > 0

    def delete_wish(self, persona_id: str, wish_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM life_wishes WHERE id = ? AND persona_id = ?", (wish_id, persona_id)
            )
        return cur.rowcount > 0

    def trim_life_memories(self, persona_id: str, limit: int) -> None:
        with self._conn:
            self._conn.execute(
                """
                DELETE FROM life_memories WHERE persona_id = ? AND id NOT IN (
                    SELECT id FROM life_memories WHERE persona_id = ?
                    ORDER BY importance DESC, id DESC LIMIT ?
                )
                """,
                (persona_id, persona_id, limit),
            )

    # -------------------- row mapping --------------------

    @staticmethod
    def _row_to_day(row: sqlite3.Row) -> LifeDay:
        return LifeDay(
            persona_id=str(row["persona_id"]),
            day=str(row["day"]),
            day_kind=str(row["day_kind"]),
            wake_at=_parse_dt(row["wake_at"]),
            sleep_at=_parse_dt(row["sleep_at"]),
            sleep_delay_min=int(row["sleep_delay_min"]),
            restedness=float(row["restedness"]),
            status=str(row["status"]),
            plan_attempts=int(row["plan_attempts"]),
            summary_attempts=int(row["summary_attempts"]),
            sleep_decided=bool(row["sleep_decided"]),
            mood_start=None if row["mood_start"] is None else float(row["mood_start"]),
            energy_start=None if row["energy_start"] is None else float(row["energy_start"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> LifeItem:
        return LifeItem(
            id=int(row["id"]),
            persona_id=str(row["persona_id"]),
            day=str(row["day"]),
            seq=int(row["seq"]),
            kind=str(row["kind"]),
            title=str(row["title"]),
            planned_start=_parse_dt(row["planned_start"]),
            planned_end=_parse_dt(row["planned_end"]),
            availability=str(row["availability"]),
            status=str(row["status"]),
            attempts=int(row["attempts"]),
            actual_start=None if row["actual_start"] is None else _parse_dt(row["actual_start"]),
            actual_end=None if row["actual_end"] is None else _parse_dt(row["actual_end"]),
            note=str(row["note"] or ""),
        )


class LifeEngine:
    def __init__(
        self,
        memory: MemoryStore,
        config: LifeConfig,
        calendar: CalendarConfig,
        *,
        persona_provider: Callable[[], PersonaConfig],
        persona_id_provider: Callable[[], str],
        owner_ids: Callable[[], list[int]],
        owner_uid: Callable[[int], str],
        mood_provider: Callable[[datetime, bool, float], tuple[float, float] | None] | None = None,
        personality_provider: Callable[[], dict[str, float]] | None = None,
        now_fn: Callable[[], datetime] = datetime.now,
        rng: random.Random | None = None,
    ) -> None:
        self.memory = memory
        self.config = config
        self.calendar = calendar
        self.store = LifeStore(memory.conn, now_fn=now_fn)
        self._persona_provider = persona_provider
        self._persona_id_provider = persona_id_provider
        self._owner_ids = owner_ids
        self._owner_uid = owner_uid
        self._mood_provider = mood_provider
        self._personality_provider = personality_provider
        self.now_fn = now_fn
        self.rng = rng or random.Random()
        self._holidays: set[str] = set()
        self._makeup: set[str] = set()
        self._named_holidays: dict[str, str] = {}
        self.update_config(config, calendar)

    # -------------------- 基础 --------------------

    def update_config(self, config: LifeConfig, calendar: CalendarConfig) -> None:
        self.config = config
        self.calendar = calendar
        self._holidays, self._makeup, self._named_holidays = calendar.expand()

    @property
    def persona(self) -> PersonaConfig:
        return self._persona_provider()

    @property
    def persona_id(self) -> str:
        return str(self._persona_id_provider())

    @property
    def primary_owner(self) -> int:
        owners = self._owner_ids()
        if not owners:
            return 0
        configured = self.config.primary_owner
        return configured if configured in owners else owners[0]

    def resolve_day(self, now: datetime) -> str:
        return (now - timedelta(hours=self.config.day_rollover_hour)).date().isoformat()

    def day_kind(self, day: str) -> str:
        if day in self._makeup:
            return "workday"
        if day in self._holidays:
            return "holiday"
        return "weekend" if _day_from_key(day).weekday() >= 5 else "workday"

    def day_profile(self, day: str) -> str:
        """返回具体日历类型：workday / weekend / holiday / 命名节假日。"""
        if day in self._makeup:
            return "workday"
        if day in self._named_holidays:
            return self._named_holidays[day]
        if day in self._holidays:
            return "holiday"
        return "weekend" if _day_from_key(day).weekday() >= 5 else "workday"

    def day_label(self, day: str) -> str:
        profile = self.day_profile(day)
        return {"workday": "工作日", "weekend": "周末", "holiday": "节假日"}.get(profile, profile)

    def routine_slots(self, day: str) -> list[RoutineSlot]:
        profile = self.day_profile(day)
        named = profile if profile not in {"workday", "weekend", "holiday"} else None
        return self.persona.routine.slots_for(self.day_kind(day), named)

    def _schedule_minutes(self) -> tuple[int, int]:
        temperament = self.persona.temperament
        return temperament.wake_minute, temperament.sleep_minute

    def _personality_scores(self) -> dict[str, float]:
        if self._personality_provider is None:
            return {}
        try:
            return self._personality_provider() or {}
        except Exception as exc:
            logger.warning("读取人格属性失败：%s", type(exc).__name__)
            return {}

    # -------------------- 日创建与恢复 --------------------

    def ensure_day(self, now: datetime) -> LifeDay:
        persona_id, day_key = self.persona_id, self.resolve_day(now)
        existing = self.store.get_day(persona_id, day_key)
        if existing is not None:
            self._recover_stale(existing, now)
            refreshed = self.store.get_day(persona_id, day_key)
            assert refreshed is not None
            return refreshed

        base_wake, base_sleep = self._schedule_minutes()
        previous = self.store.get_day(persona_id, (_day_from_key(day_key) - timedelta(days=1)).isoformat())
        delay = previous.sleep_delay_min if previous is not None else 0
        laziness = self._personality_scores().get("laziness", 50)
        wake_min = base_wake + int(round(0.6 * delay + self.rng.uniform(0, 20) + (laziness - 50) * 0.5))
        wake_min = max(base_wake - 30, min(base_wake + 180, wake_min))
        wake_late = max(0, wake_min - base_wake)
        restedness = _clamp(1 - (delay / 180.0) * 0.6 - (wake_late / 120.0) * 0.4 + self.rng.uniform(-0.05, 0.05), 0.1, 1.0)
        wake_at, sleep_at = _dt_at(day_key, wake_min), _dt_at(day_key, base_sleep)
        asleep = self._asleep_at(now, wake_at, sleep_at, previous)
        mood = self._mood_provider(now, asleep, restedness) if self._mood_provider else None
        life_day = LifeDay(
            persona_id=persona_id,
            day=day_key,
            day_kind=self.day_kind(day_key),
            wake_at=wake_at,
            sleep_at=sleep_at,
            sleep_delay_min=0,
            restedness=round(restedness, 3),
            status="pending",
            plan_attempts=0,
            summary_attempts=0,
            sleep_decided=False,
            mood_start=None if mood is None else mood[0],
            energy_start=None if mood is None else mood[1],
            updated_at=now,
        )
        self.store.insert_day(life_day)
        logger.info(
            "生活日已就绪 [%s %s] 类型=%s 起床=%s 入睡=%s 睡眠质量=%.2f",
            persona_id, day_key, life_day.day_kind, _display(life_day.wake_at),
            _display(life_day.sleep_at), restedness,
        )
        stored = self.store.get_day(persona_id, day_key)
        if stored is not None:
            return stored
        return life_day

    def _recover_stale(self, day: LifeDay, now: datetime) -> None:
        if day.status not in {"planning", "summary_pending"}:
            return
        if (now - day.updated_at).total_seconds() < 600:
            return
        target = "pending" if day.status == "planning" else "planned"
        self.store.update_day_status(day.persona_id, day.day, target, now)
        logger.warning("生活任务超时，已重置 [%s %s] -> %s", day.persona_id, day.day, target)

    # -------------------- tick --------------------

    def tick(self, now: datetime) -> LifeTick:
        day = self.ensure_day(now)
        events: list[LifeEvent] = []
        traits = self.effective_traits(now)

        if not day.sleep_decided and now >= day.sleep_at - timedelta(minutes=30):
            day = self._decide_sleep(day, now, traits)
            if day.sleep_delay_min:
                events.append(LifeEvent("sleep_delay", detail=f"{day.sleep_delay_min}min"))

        persona_id, day_key = day.persona_id, day.day
        for item in self.store.get_items(persona_id, day_key):
            if item.status != "planned" or item.planned_start > now:
                continue
            if item.kind == "study":
                if now < item.planned_end:
                    continue
                if now - item.planned_end > timedelta(hours=2):
                    self.store.update_item(item.id, status="missed", note=_MISSED_MARKER)
                    events.append(LifeEvent("missed", item))
                    continue
                laziness = self._personality_scores().get("laziness", 50)
                skip_probability = _clamp((laziness - 40) / 100 * 0.8, 0.0, 0.6)
                if self.rng.random() < skip_probability:
                    self.store.update_item(item.id, status="skipped", note="翘了")
                    logger.info("生活事件跳过（翘课/作业）[%s %s] %s", day.persona_id, day.day, item.title)
                    events.append(LifeEvent("skipped", item))
                else:
                    self.store.update_item(
                        item.id, status="done", actual_start=item.planned_start, actual_end=item.planned_end,
                    )
                    events.append(LifeEvent("done", item))
                continue
            if item.kind in ANCHOR_KINDS:
                if now >= item.planned_end:
                    self.store.update_item(
                        item.id, status="done", actual_start=item.planned_start, actual_end=item.planned_end,
                    )
                    events.append(LifeEvent("done", item))
                continue
            if item.planned_end <= now and now - item.planned_end > timedelta(hours=2):
                self.store.update_item(item.id, status="missed", note=_MISSED_MARKER)
                events.append(LifeEvent("missed", item))
                continue
            event = self._roll_discretionary(day, item, now, traits)
            if event is not None:
                events.append(event)

        impulse = self._maybe_impulse(day, now)
        if impulse is not None:
            events.append(LifeEvent("impulse", impulse))

        plan_needed = day.status == "pending" and now >= day.wake_at - timedelta(minutes=self.config.plan_lead_minutes)
        summary_day = self._due_summary_day(day, now)
        return LifeTick(
            plan_needed=plan_needed,
            summary_needed=summary_day is not None,
            summary_day=summary_day,
            events=events,
        )

    def _due_summary_day(self, day: LifeDay, now: datetime) -> str | None:
        due_at = day.sleep_at + timedelta(minutes=self.config.summary_delay_minutes)
        if day.status == "planned" and now >= due_at:
            return day.day
        previous_day = (_day_from_key(day.day) - timedelta(days=1)).isoformat()
        previous = self.store.get_day(day.persona_id, previous_day)
        if previous is not None and previous.status == "summary_pending" and (now - previous.updated_at).total_seconds() >= 600:
            self.store.update_day_status(previous.persona_id, previous.day, "planned", now)
            previous = self.store.get_day(previous.persona_id, previous.day)
        if previous is not None and previous.status == "planned" and now >= previous.sleep_at + timedelta(
            minutes=self.config.summary_delay_minutes
        ):
            return previous.day
        return None

    def _decide_sleep(self, day: LifeDay, now: datetime, traits: EffectiveTraits | None = None) -> LifeDay:
        if traits is None:
            traits = self.effective_traits(now)
        probability = traits.night_owl_probability
        delay = 0
        if self.rng.random() < probability:
            delay += self.rng.randint(30, 90)
        last_user = self.memory.get_last_user_message_time(self._owner_uid(self.primary_owner))
        if last_user is not None and (now - last_user).total_seconds() <= 30 * 60 and self.rng.random() < 0.5:
            delay += self.rng.randint(15, 60)
        delay = max(0, min(180, delay + self.rng.randint(-15, 15)))
        sleep_at = day.sleep_at + timedelta(minutes=delay) if delay else day.sleep_at
        restedness = _clamp(day.restedness - (delay / 180.0) * 0.25, 0.1, 1.0)
        self.store.update_day(
            day.persona_id, day.day, sleep_at=_iso(sleep_at), sleep_delay_min=delay,
            sleep_decided=1, restedness=round(restedness, 3), updated_at=_iso(now),
        )
        logger.info(
            "入睡决策 [%s %s] 延迟=%d 分钟 入睡=%s",
            day.persona_id, day.day, delay, _display(sleep_at),
        )
        refreshed = self.store.get_day(day.persona_id, day.day)
        assert refreshed is not None
        return refreshed

    def _roll_discretionary(
        self, day: LifeDay, item: LifeItem, now: datetime, traits: EffectiveTraits | None = None,
    ) -> LifeEvent | None:
        if traits is None:
            traits = self.effective_traits(now)
        mood, energy = 60.0, 70.0
        if self._mood_provider is not None:
            snapshot = self._mood_provider(now, self.is_asleep(now, day), day.restedness)
            if snapshot is not None:
                mood, energy = snapshot
        p_done = (
            BASE_DONE.get(item.kind, 0.6)
            * (1 - traits.procrastination * PROCRASTINATION_WEIGHT.get(item.kind, 0.5))
            * (0.7 + 0.3 * energy / 100.0)
            * (0.85 + 0.15 * mood / 100.0)
        )
        p_done = _clamp(p_done)
        roll = self.rng.random()
        if roll < p_done:
            self.store.update_item(item.id, status="done", actual_start=now, actual_end=now)
            logger.info("生活事件完成 [%s %s] %s", day.persona_id, day.day, item.title)
            return LifeEvent("done", item)
        if self.rng.random() < traits.forgetfulness * FORGET_WEIGHT.get(item.kind, 0.5):
            self.store.update_item(item.id, status="skipped", note="忘了/没做成")
            logger.info("生活事件跳过 [%s %s] %s", day.persona_id, day.day, item.title)
            return LifeEvent("skipped", item)
        if item.attempts >= _MAX_ATTEMPTS - 1:
            if self.rng.random() < 0.5:
                self.store.update_item(item.id, status="done", actual_start=now, actual_end=now)
                return LifeEvent("done", item)
            self.store.update_item(item.id, status="skipped", note="拖到最后也没做")
            logger.info("生活事件放弃 [%s %s] %s", day.persona_id, day.day, item.title)
            return LifeEvent("skipped", item)
        duration = max(15, int((item.planned_end - item.planned_start).total_seconds() // 60))
        delay = self.rng.randint(20, 90)
        start = now + timedelta(minutes=delay)
        end = start + timedelta(minutes=duration)
        if end >= day.sleep_at - timedelta(minutes=10):
            self.store.update_item(item.id, status="skipped", note="拖到该睡了")
            logger.info("生活事件跳过（太晚）[%s %s] %s", day.persona_id, day.day, item.title)
            return LifeEvent("skipped", item)
        self.store.update_item(
            item.id, status="planned", attempts=item.attempts + 1, planned_start=start, planned_end=end,
        )
        logger.info(
            "生活事件推迟 [%s %s] %s +%d 分钟（第 %d 次）",
            day.persona_id, day.day, item.title, delay, item.attempts + 1,
        )
        return LifeEvent("postponed", item, detail=f"+{delay}min")

    def _maybe_impulse(self, day: LifeDay, now: datetime) -> LifeItem | None:
        if day.status != "planned":
            return None
        if now < day.wake_at or now >= day.sleep_at - timedelta(minutes=30):
            return None
        if self.store.count_impulses(day.persona_id, day.day) >= 2:
            return None
        if self.rng.random() >= self.config.impulse_chance_per_tick:
            return None
        active = [
            item for item in self.store.get_items(day.persona_id, day.day)
            if item.status == "planned" and item.planned_start <= now < item.planned_end
        ]
        if active:
            return None
        hobbies = [hobby for hobby in self.persona.temperament.hobbies if hobby.strip()]
        if not hobbies:
            hobbies = ["发会儿呆", "听歌", "下楼走走"]
        recent = self.store.recent_titles(day.persona_id, _day_from_key(day.day) - timedelta(days=7))
        candidates = [hobby for hobby in hobbies if hobby not in recent] or hobbies
        title = self.rng.choice(candidates)
        start = now
        end = min(now + timedelta(minutes=self.rng.randint(30, 90)), day.sleep_at - timedelta(minutes=10))
        if end <= start:
            return None
        items = self.store.get_items(day.persona_id, day.day)
        seq = max((item.seq for item in items), default=0) + 1
        item = LifeItem(
            id=0, persona_id=day.persona_id, day=day.day, seq=seq, kind="impulse",
            title=title, planned_start=start, planned_end=end, availability="free",
            status="planned", attempts=0, actual_start=None, actual_end=None, note="临时起意",
        )
        item = LifeItem(**{**item.__dict__, "id": self.store.insert_item(item)})
        logger.info("生活临时起意 [%s %s] %s", day.persona_id, day.day, title)
        return item

    # -------------------- 快照与上下文 --------------------

    def effective_traits(self, now: datetime) -> EffectiveTraits:
        """从最近 14 天的行为里缓慢学习，始终 clamp 在基础人设附近。"""
        temperament = self.persona.temperament
        since = _day_from_key(self.resolve_day(now)) - timedelta(days=14)
        today = _day_from_key(self.resolve_day(now))
        total, skipped, postponed = self.store.trait_stats(self.persona_id, since, today)
        procrastination = temperament.procrastination
        forgetfulness = temperament.forgetfulness
        if total >= 5:
            bad_ratio = (skipped + postponed) / total
            procrastination = _clamp(
                temperament.procrastination + (bad_ratio - temperament.procrastination) * 0.35, 0.0, 0.9
            )
            forgetfulness = _clamp(
                temperament.forgetfulness + (skipped / total - temperament.forgetfulness) * 0.3, 0.0, 0.6
            )
        sleep_since = _day_from_key(self.resolve_day(now)) - timedelta(days=7)
        sleep_days, avg_delay = self.store.sleep_delay_stats(self.persona_id, sleep_since)
        base_night = _CHRONOTYPE_NIGHT_PROBABILITY.get(temperament.chronotype, 0.25)
        night_probability = _clamp(base_night + (avg_delay / 180.0) * 0.15, 0.05, 0.8)
        return EffectiveTraits(
            procrastination=round(procrastination, 3),
            forgetfulness=round(forgetfulness, 3),
            night_owl_probability=round(night_probability, 3),
            chronotype=temperament.chronotype,
            sample_items=total,
            avg_sleep_delay=round(avg_delay, 1) if sleep_days else 0.0,
        )

    def snapshot(self, now: datetime) -> LifeSnapshot:
        day = self.ensure_day(now)
        items = self.store.get_items(day.persona_id, day.day)
        asleep = self.is_asleep(now, day)
        current = next(
            (item for item in items if item.status == "planned" and item.planned_start <= now < item.planned_end),
            None,
        )
        upcoming = sorted(
            (item for item in items if item.status == "planned" and item.planned_start > now),
            key=lambda item: item.planned_start,
        )
        next_item = upcoming[0] if upcoming else None
        if asleep:
            availability, activity = "sleep", "睡觉"
        elif current is not None:
            availability, activity = current.availability, current.title
        else:
            slot = self._routine_slot_at(day.day, now)
            if slot is not None:
                availability, activity = slot.availability, slot.activity
            else:
                availability, activity = "free", "闲着"
        completed = [item for item in items if item.status == "done"]
        unfinished = [
            item.title for item in items
            if item.status in {"planned", "skipped", "postponed"} and item.planned_end <= now
        ]
        last_completed = completed[-1] if completed else None
        return LifeSnapshot(
            day=day, now=now, current=current, next_item=next_item, items=items,
            asleep=asleep, availability=availability, activity=activity,
            completed_today=len(completed), unfinished_titles=unfinished[:2],
            last_completed=last_completed, slept_hours=self._slept_hours(day),
        )

    def _routine_slot_at(self, day: str, now: datetime) -> RoutineSlot | None:
        minute = now.hour * 60 + now.minute
        for slot in self.routine_slots(day):
            if slot.start_minute <= minute < slot.end_minute:
                return slot
        return None

    def _slept_hours(self, day: LifeDay) -> float | None:
        previous = self.store.get_day(
            day.persona_id, (_day_from_key(day.day) - timedelta(days=1)).isoformat()
        )
        if previous is None:
            return None
        hours = (day.wake_at - previous.sleep_at).total_seconds() / 3600.0
        return round(hours, 1) if 0 < hours < 24 else None

    def format_context(self, now: datetime) -> str | None:
        if not self.config.enabled:
            return None
        snapshot = self.snapshot(now)
        if snapshot.asleep:
            if self.config.respond_while_asleep == "normal":
                return (
                    f"你现在应该在睡觉（{_display(snapshot.day.wake_at)} 起床、"
                    f"{_display(snapshot.day.sleep_at)} 入睡），但被消息吵醒也会正常回应。"
                )
            return (
                f"你现在应该在睡觉（{_display(snapshot.day.wake_at)} 起床、"
                f"{_display(snapshot.day.sleep_at)} 入睡）。如果被消息吵醒，会有点迷糊、句子偏短，"
                "但对方继续聊就自然回应，不要主动结束话题。"
            )
        state = "忙，不方便长聊" if snapshot.availability == "busy" else "有空聊天"
        lines = [f"你此刻：{snapshot.activity}（{state}）。"]
        if snapshot.slept_hours is not None:
            quality = "没睡够" if snapshot.day.restedness < 0.65 else "睡得还行"
            lines[0] += f"昨晚睡了约 {snapshot.slept_hours:g} 小时，{quality}。"
        summary = f"今天已完成 {snapshot.completed_today} 件事"
        if snapshot.unfinished_titles:
            summary += "，还有「" + "」「".join(snapshot.unfinished_titles) + "」没做"
        lines.append(summary + "。")
        return "\n".join(lines)

    def restedness(self, now: datetime) -> float:
        if not self.config.enabled:
            return 1.0
        return self.ensure_day(now).restedness

    @staticmethod
    def _asleep_at(now: datetime, wake_at: datetime, sleep_at: datetime, previous: LifeDay | None) -> bool:
        # 换日只换日记归属；昨天推迟到换日之后的入睡时间仍然有效。
        if now < wake_at:
            return previous is None or now >= previous.sleep_at
        return now >= sleep_at

    def is_asleep(self, now: datetime, day: LifeDay | None = None) -> bool:
        day = day or self.ensure_day(now)
        previous = None
        if now < day.wake_at:
            previous = self.store.get_day(day.persona_id, (_day_from_key(day.day) - timedelta(days=1)).isoformat())
        return self._asleep_at(now, day.wake_at, day.sleep_at, previous)

    def in_deep_sleep(self, now: datetime) -> bool:
        """角色睡着且时间落在深度睡眠区间内；此时不回复私聊。"""
        config = self.config
        if not (config.enabled and config.deep_sleep_enabled):
            return False
        if not self.is_asleep(now):
            return False
        minute = now.hour * 60 + now.minute
        start, end = parse_clock(config.deep_sleep_start), parse_clock(config.deep_sleep_end)
        if start < end:
            return start <= minute < end
        return minute >= start or minute < end

    def format_status(self, now: datetime) -> str:
        if not self.config.enabled:
            return "生活模拟当前未启用（config.yaml 里 life.enabled）。"
        snapshot = self.snapshot(now)
        day = snapshot.day
        summary = self.store.get_summary(day.persona_id, day.day)
        traits = self.effective_traits(now)
        status_labels = {
            "pending": "待生成计划", "planning": "生成计划中", "planned": "已计划",
            "summary_pending": "总结中", "summarized": "已总结",
        }
        lines = [
            f"【{self.persona.name} 的生活】",
            f"日期：{day.day}（{self.day_label(day.day)}）",
            f"作息：{_display(day.wake_at)} 起床，{_display(day.sleep_at)} 入睡"
            + (f"（昨晚熬夜 {day.sleep_delay_min} 分钟）" if day.sleep_delay_min else ""),
            f"睡眠质量：{day.restedness * 100:.0f}/100"
            + (f"（约 {snapshot.slept_hours:g} 小时）" if snapshot.slept_hours is not None else ""),
            f"此刻：{snapshot.activity}（{snapshot.availability}）",
            f"今天已完成 {snapshot.completed_today} 件，计划状态：{status_labels.get(day.status, day.status)}",
            f"行为倾向：拖延 {traits.procrastination:.0%}（基础 {self.persona.temperament.procrastination:.0%}）"
            f" | 忘事 {traits.forgetfulness:.0%} | 熬夜概率 {traits.night_owl_probability:.0%}"
            + (f"（近 7 天平均晚睡 {traits.avg_sleep_delay:g} 分钟）" if traits.avg_sleep_delay else ""),
            f"日记：{'已写' if summary else '未写'}",
        ]
        if self.config.deep_sleep_enabled:
            state = "当前生效中" if self.in_deep_sleep(now) else "当前未生效"
            lines.append(
                f"深度睡眠：{self.config.deep_sleep_start}-{self.config.deep_sleep_end} 睡着时不回复私聊（{state}）"
            )
        if snapshot.items:
            status_label = {
                "planned": "待办", "done": "完成", "skipped": "跳过", "postponed": "推迟", "missed": "错过",
            }
            lines.append("今日事项：")
            for item in sorted(snapshot.items, key=lambda entry: entry.planned_start):
                lines.append(
                    f"- {_display(item.planned_start)}-{_display(item.planned_end)} "
                    f"{item.title} [{status_label.get(item.status, item.status)}]"
                )
        wishes = self.open_wishes(limit=5)
        if wishes:
            lines.append("愿望清单：" + "；".join(f"#{item['id']} {item['content']}" for item in wishes))
        return "\n".join(lines)

    def format_diary(self, day: str | None, now: datetime) -> str:
        if not self.config.enabled:
            return "生活模拟当前未启用。"
        target = day or self.resolve_day(now)
        summary = self.store.get_summary(self.persona_id, target)
        if summary is None:
            return f"{target} 还没有写日记。"
        highlights = json.loads(summary["highlights_json"] or "[]")
        tomorrow = json.loads(summary["tomorrow_intent_json"] or "[]")
        lines = [f"【{target} 的日记】", summary["diary"]]
        if highlights:
            lines.append("记得的事：" + "；".join(highlights))
        if tomorrow:
            lines.append("明天想做：" + "；".join(tomorrow))
        return "\n".join(lines)

    # -------------------- 计划生成辅助 --------------------

    def claim_plan(self, now: datetime) -> LifeDay | None:
        day = self.ensure_day(now)
        if day.status != "pending":
            return None
        if now < day.wake_at - timedelta(minutes=self.config.plan_lead_minutes):
            return None
        return day if self.store.claim_plan(day.persona_id, day.day, now) else None

    def finish_plan(self, persona_id: str, day_key: str, plan: LifePlan, now: datetime) -> bool:
        if persona_id != self.persona_id:
            self.store.update_day_status(persona_id, day_key, "pending", now)
            return False
        day = self.store.get_day(persona_id, day_key)
        if day is None:
            return False
        items = self._items_from_plan(day, plan.items, now)
        if not items:
            items = self._fallback_items(day, now)
        return self.store.finish_plan(persona_id, day_key, items, now)

    def fail_plan(self, persona_id: str, day_key: str, now: datetime) -> None:
        day = self.store.get_day(persona_id, day_key)
        if day is None or day.status != "planning":
            return
        if persona_id != self.persona_id:
            self.store.update_day_status(persona_id, day_key, "pending", now)
            return
        if day.plan_attempts >= _MAX_ATTEMPTS:
            items = self._fallback_items(day, now)
            self.store.finish_plan(persona_id, day_key, items, now)
            logger.warning("生活计划连续失败，已使用模板兜底 [%s %s]", persona_id, day_key)
            return
        self.store.update_day_status(persona_id, day_key, "pending", now)

    def _items_from_plan(self, day: LifeDay, planned: list[LifePlanItem], now: datetime) -> list[LifeItem]:
        rows: list[LifeItem] = []
        previous_end: datetime | None = None
        for planned_item in sorted(planned, key=lambda item: self._plan_minute(item.start)):
            if planned_item.kind == "promise":
                continue
            start_minute = self._plan_minute(planned_item.start)
            end_minute = self._plan_minute(planned_item.end)
            if end_minute <= start_minute:
                continue
            start, end = _dt_at(day.day, start_minute), _dt_at(day.day, end_minute)
            if start < day.wake_at - timedelta(minutes=30) or end > day.sleep_at + timedelta(minutes=30):
                continue
            if previous_end is not None and start < previous_end:
                continue
            status = "missed" if end <= now else "planned"
            kind = planned_item.kind
            if kind in {"routine", "hobby", "chore"} and _slot_kind(planned_item.title) == "study":
                kind = "study"
            availability = planned_item.availability
            if kind in {"hobby", "chore", "impulse"} and availability == "busy":
                # 模型偶尔把爱好/家务标成 busy；这类事不应该完全阻止聊天
                availability = "free"
            rows.append(
                LifeItem(
                    id=0, persona_id=day.persona_id, day=day.day, seq=len(rows) + 1,
                    kind=kind, title=planned_item.title[:60],
                    planned_start=start, planned_end=end,
                    availability=availability, status=status, attempts=0,
                    actual_start=None, actual_end=None, note="",
                )
            )
            previous_end = end
            if len(rows) >= self.config.max_plan_items:
                break
        return rows

    @staticmethod
    def _plan_minute(value: str) -> int:
        hour, minute = value.split(":", 1)
        return int(hour) * 60 + int(minute)

    def _fallback_items(self, day: LifeDay, now: datetime) -> list[LifeItem]:
        slots = self.routine_slots(day.day)
        rows: list[LifeItem] = []
        cursor = max(now, day.wake_at)
        for slot in slots:
            start, end = _dt_at(day.day, slot.start_minute), _dt_at(day.day, slot.end_minute)
            if end <= day.wake_at:
                continue
            if start < day.wake_at:
                start = day.wake_at
            if end <= now:
                status = "missed"
            else:
                status = "planned"
                if start < now:
                    start = now
            if end <= start:
                continue
            rows.append(
                LifeItem(
                    id=0, persona_id=day.persona_id, day=day.day, seq=len(rows) + 1,
                    kind=_slot_kind(slot.activity), title=slot.activity[:60], planned_start=start, planned_end=end,
                    availability=slot.availability, status=status, attempts=0,
                    actual_start=None, actual_end=None, note=_MISSED_MARKER if status == "missed" else "",
                )
            )
            cursor = max(cursor, end)
            if len(rows) >= self.config.max_plan_items:
                break
        if not rows:
            end = min(day.sleep_at - timedelta(minutes=10), cursor + timedelta(hours=4))
            if end > cursor:
                rows.append(
                    LifeItem(
                        id=0, persona_id=day.persona_id, day=day.day, seq=1, kind="routine",
                        title="按自己的节奏过一天", planned_start=cursor, planned_end=end,
                        availability="free", status="planned", attempts=0,
                        actual_start=None, actual_end=None, note="",
                    )
                )
        hobbies = [hobby for hobby in self.persona.temperament.hobbies if hobby.strip()]
        if hobbies and rows and len(rows) < self.config.max_plan_items:
            start = max(cursor + timedelta(minutes=10), now)
            end = min(start + timedelta(minutes=60), day.sleep_at - timedelta(minutes=15))
            if end > start:
                rows.append(
                    LifeItem(
                        id=0, persona_id=day.persona_id, day=day.day, seq=len(rows) + 1,
                        kind="hobby", title=self.rng.choice(hobbies)[:60],
                        planned_start=start, planned_end=end, availability="free",
                        status="planned", attempts=0, actual_start=None, actual_end=None, note="",
                    )
                )
        if not rows:
            rows.append(
                LifeItem(
                    id=0, persona_id=day.persona_id, day=day.day, seq=1, kind="routine",
                    title="发会儿呆", planned_start=max(now, day.wake_at),
                    planned_end=max(now, day.wake_at) + timedelta(minutes=30),
                    availability="free", status="planned", attempts=0,
                    actual_start=None, actual_end=None, note="",
                )
            )
        return rows

    # -------------------- 总结 --------------------

    def claim_summary(self, now: datetime, day_key: str | None = None) -> LifeDay | None:
        day = self.ensure_day(now) if day_key is None else self.store.get_day(self.persona_id, day_key)
        if day is None or day.status != "planned":
            return None
        if now < day.sleep_at + timedelta(minutes=self.config.summary_delay_minutes):
            return None
        return day if self.store.claim_summary(day.persona_id, day.day, now) else None

    def summary_items(self, day_key: str) -> list[LifeItem]:
        return self.store.get_items(self.persona_id, day_key)

    def chat_digest(self, day_key: str, now: datetime) -> str:
        start = datetime.combine(_day_from_key(day_key), time(hour=self.config.day_rollover_hour))
        messages = self.memory.get_messages_between(self._owner_uid(self.primary_owner), start, now, limit=40)
        lines: list[str] = []
        for message in messages:
            text = message.content.strip()
            if not text or text.startswith("/") or text.startswith("[图片]"):
                continue
            role = "TA" if message.role == "user" else self.persona.name
            lines.append(f"{role}：{text[:160]}")
        return "\n".join(lines)[-2000:]

    def recent_life(self, now: datetime) -> str:
        if self.config.recent_summary_days <= 0:
            return ""
        since = _day_from_key(self.resolve_day(now)) - timedelta(days=self.config.recent_summary_days)
        summaries = self.store.list_summaries(self.persona_id, since)
        lines: list[str] = []
        for summary in summaries:
            try:
                highlights = json.loads(summary["highlights_json"] or "[]")
            except json.JSONDecodeError:
                highlights = []
            line = f"{summary['day']}：{summary['diary'][:120]}"
            if highlights:
                line += f"（记得：{'、'.join(highlights[:2])}）"
            lines.append(line)
        return "\n".join(lines)

    def plan_history(self, now: datetime, day_key: str | None = None) -> tuple[str, list[str], list[str]]:
        """返回前一天日记、前一天留下的打算、前一天没做完的事。"""
        base_day = day_key or self.resolve_day(now)
        previous = (_day_from_key(base_day) - timedelta(days=1)).isoformat()
        summary = self.store.get_summary(self.persona_id, previous)
        diary = "" if summary is None else str(summary["diary"])
        intents: list[str] = []
        if summary is not None:
            try:
                intents = [str(item) for item in json.loads(summary["tomorrow_intent_json"] or "[]")][:3]
            except json.JSONDecodeError:
                intents = []
        items = self.store.get_items(self.persona_id, previous)
        unfinished = [item.title for item in items if item.status != "done"][:3]
        return diary, intents, unfinished

    def life_memories(self, limit: int = 5) -> list[str]:
        return self.store.list_life_memories(self.persona_id, limit)

    # -------------------- 愿望清单 --------------------

    def open_wishes(self, limit: int = 5) -> list[dict[str, Any]]:
        return self.store.list_wishes(self.persona_id, status="open", limit=limit)

    def add_wish(self, content: str, now: datetime) -> int | None:
        content = content.strip()
        return None if not content else self.store.add_wish(self.persona_id, content, now)

    def complete_wish(self, wish_id: int, now: datetime) -> bool:
        return self.store.complete_wish(self.persona_id, wish_id, now)

    def delete_wish(self, wish_id: int) -> bool:
        return self.store.delete_wish(self.persona_id, wish_id)

    def format_wishes(self, now: datetime) -> str:
        open_wishes = self.store.list_wishes(self.persona_id, status="open", limit=20)
        done_wishes = self.store.list_wishes(self.persona_id, status="done", limit=5)
        if not open_wishes and not done_wishes:
            return "愿望清单还是空的。可以让角色在日记里自己记，或用 /愿望 加 <内容> 手动添加。"
        lines = ["【愿望清单】"]
        if open_wishes:
            lines.append("还没完成：")
            lines.extend(f"#{item['id']} {item['content']}" for item in open_wishes)
        if done_wishes:
            lines.append("最近完成：")
            lines.extend(f"#{item['id']} {item['content']}" for item in done_wishes)
        lines.append("发送 /愿望 完成 <编号> 标记完成，/愿望 删 <编号> 删除。")
        return "\n".join(lines)

    def save_summary(self, persona_id: str, day_key: str, summary: LifeSummary, now: datetime) -> bool:
        if persona_id != self.persona_id:
            return False
        day = self.store.get_day(persona_id, day_key)
        if day is None:
            return False
        items = self.summary_items(day_key)
        facts = [
            {
                "title": item.title, "kind": item.kind, "status": item.status,
                "start": _display(item.planned_start), "end": _display(item.planned_end),
            }
            for item in items
        ]
        self.store.insert_summary(
            persona_id, day_key, summary.diary.strip()[:800], facts,
            [item.strip()[:80] for item in summary.highlights[:4] if item.strip()],
            [item.strip()[:80] for item in summary.tomorrow_intent[:3] if item.strip()],
            now,
        )
        for memory in summary.self_memories[:2]:
            self.store.add_life_memory(persona_id, memory.content.strip()[:200], memory.importance, now)
        for wish in summary.wishes[:2]:
            content = wish.strip()[:120]
            if content:
                self.store.add_wish(persona_id, content, now)
        self.store.trim_life_memories(persona_id, 200)
        self.store.update_day_status(persona_id, day_key, "summarized", now)
        logger.info("生活总结已生成 [%s %s]", persona_id, day_key)
        return True

    def fail_summary(self, persona_id: str, day_key: str, now: datetime) -> None:
        day = self.store.get_day(persona_id, day_key)
        if day is None or day.status != "summary_pending":
            return
        if persona_id != self.persona_id:
            self.store.update_day_status(persona_id, day_key, "planned", now)
            return
        if day.summary_attempts >= _MAX_ATTEMPTS:
            items = self.summary_items(day_key)
            done = [item.title for item in items if item.status == "done"]
            skipped = [item.title for item in items if item.status == "skipped"]
            if done:
                diary = f"今天做了{('、'.join(done))}"
            else:
                diary = "今天基本没做成什么"
            if skipped:
                diary += f"，{('、'.join(skipped))}没做成"
            diary += f"；{_display(day.sleep_at)} 左右睡的。"
            summary = LifeSummary(
                diary=diary[:800], highlights=done[:2], tomorrow_intent=skipped[:2], self_memories=[],
            )
            self.save_summary(persona_id, day_key, summary, now)
            logger.warning("生活总结连续失败，已使用本地兜底 [%s %s]", persona_id, day_key)
            return
        self.store.update_day_status(persona_id, day_key, "planned", now)

    # -------------------- 主动消息 --------------------

    def _proactive_multiplier(self) -> float:
        return greeting_multiplier(self._personality_scores())

    def proactive_opportunity(
        self,
        now: datetime,
        last_user_message: datetime | None,
        *,
        sent_today: int,
        max_daily: int,
        min_idle_hours: float,
        quiet: bool,
        last_contact: datetime | None = None,
        fallback_hours: float = 8,
        mood: float = 50,
        closeness: float = 50,
        retry: bool = False,
        snapshot: LifeSnapshot | None = None,
    ) -> str | None:
        if not self.config.enabled or quiet or sent_today >= max_daily:
            return None
        if last_user_message is None:
            return None
        if (now - last_user_message).total_seconds() < min_idle_hours * 3600:
            return None
        snapshot = snapshot or self.snapshot(now)
        if snapshot.asleep or snapshot.availability == "busy":
            return None
        contact = max(last_user_message, last_contact or last_user_message)
        silent_hours = (now - contact).total_seconds() / 3600
        if silent_hours >= fallback_hours:
            return "你和 TA 已经很久没聊天了，现在想主动问问 TA 的近况。"
        chance = self.config.proactive_chance_per_check * self._proactive_multiplier()
        item = snapshot.last_completed
        if item:
            end = item.actual_end or item.planned_end
            if contact < end <= now and now - end <= timedelta(minutes=30) and self.rng.random() < chance * 2:
                return f"你刚做完「{item.title}」，想主动跟 TA 分享一点感受。"
        affection = max(0.0, (mood + closeness - 100) / 100)
        if affection and self.rng.random() < chance * affection:
            return "你现在有点想 TA，想主动聊两句，关心一下 TA。"
        # 等待越久，日常问候越容易触发。主动发过消息后重新累计。
        boost = 1 + min(2.0, max(0.0, silent_hours - min_idle_hours) / 2)
        if not retry and self.rng.random() >= min(1.0, chance * boost):
            return None
        if snapshot.current is not None:
            reason = f"正在「{snapshot.current.title}」"
        else:
            reason = "闲着"
        return f"你现在{reason}，想主动给 TA 发条消息，随口聊聊。"

    # -------------------- 维护 --------------------

    def prune(self, now: datetime) -> None:
        persona_id = self.persona_id
        before = _day_from_key(self.resolve_day(now)) - timedelta(days=self.config.retention_days)
        removed = self.store.prune_items(persona_id, before)
        if removed:
            logger.info("生活明细清理 [%s] %d 条（早于 %s）", persona_id, removed, before)

    def retry(self, now: datetime) -> str:
        """手动重试卡住/失败的计划或总结（调试用）。"""
        day = self.ensure_day(now)
        if day.status == "planning":
            self.store.update_day_status(day.persona_id, day.day, "pending", now)
            return "已重置计划任务，下一轮会重新生成。"
        if day.status == "summary_pending":
            self.store.update_day_status(day.persona_id, day.day, "planned", now)
            return "已重置总结任务，下一轮会重新生成。"
        if day.status == "pending":
            return "计划任务在等待触发；如果已经过了起床时间，下一轮会自动生成。"
        return f"当前状态为 {day.status}，无需重试。"
