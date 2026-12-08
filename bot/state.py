from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from .config import EmotionConfig

# 紧凑状态标记：<s 5,-1,2|开心|聊得挺投机>，内心独白段可省略，兼容全角分隔符
COMPACT_STATE_RE = re.compile(
    r"<s\s*([+-]?\d+(?:\.\d+)?)\s*[,，]\s*([+-]?\d+(?:\.\d+)?)\s*[,，]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*[|｜]\s*([^|｜>\n]*?)\s*(?:[|｜]\s*([^>\n]*?)\s*)?>"
)
# 任何以 <s 开头、位于行内的尖括号标记，都不能发给用户
STATE_MARKUP_RE = re.compile(r"<s[\s\d+\-][^>\n]*>")


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


@dataclass(frozen=True)
class EmotionUpdate:
    mood: float
    energy: float
    closeness: float
    label: str
    thought: str


def extract_state_tag(reply: str) -> tuple[str, EmotionUpdate | None]:
    match = COMPACT_STATE_RE.search(reply)
    clean = STATE_MARKUP_RE.sub("", COMPACT_STATE_RE.sub("", reply)).strip()
    if not match:
        return clean, None
    return clean, EmotionUpdate(
        _clamp(float(match[1]), -20, 20), _clamp(float(match[2]), -15, 15),
        _clamp(float(match[3]), -15, 15), match[4].strip()[:20], (match[5] or "").strip()[:120],
    )


@dataclass
class EmotionState:
    user_id: str
    mood: float
    energy: float
    closeness: float
    emotion_label: str
    thought: str
    updated_at: datetime

    def mood_desc(self) -> str:
        if self.mood >= 80:
            return "很开心"
        if self.mood >= 60:
            return "轻松愉快"
        if self.mood >= 40:
            return "平静"
        if self.mood >= 20:
            return "有点低落"
        return "闷闷不乐"

    def energy_desc(self) -> str:
        if self.energy >= 75:
            return "精力充沛"
        if self.energy >= 45:
            return "状态正常"
        if self.energy >= 20:
            return "有点累"
        return "很疲惫"


class EmotionStateManager:
    """轻量情绪状态机：心情、精力、亲近度随时间与聊天内容变化，持久化在 SQLite。"""

    def __init__(self, conn: sqlite3.Connection, config: EmotionConfig) -> None:
        self._conn = conn
        self.config = config
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_state (
                    user_id TEXT PRIMARY KEY,
                    mood REAL NOT NULL,
                    energy REAL NOT NULL,
                    closeness REAL NOT NULL,
                    emotion_label TEXT NOT NULL,
                    thought TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def update_config(self, config: EmotionConfig) -> None:
        self.config = config

    def _is_sleep_hour(self, hour: int) -> bool:
        start = self.config.sleep_start_hour
        end = self.config.sleep_end_hour
        if start <= end:
            return start <= hour < end
        return hour >= start or hour < end

    def _save_state(self, state: EmotionState) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO bot_state
                (user_id, mood, energy, closeness, emotion_label, thought, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.user_id,
                    round(state.mood, 1),
                    round(state.energy, 1),
                    round(state.closeness, 1),
                    state.emotion_label,
                    state.thought,
                    state.updated_at.isoformat(timespec="seconds"),
                ),
            )

    def get_state(
        self, user_id: str, now: datetime, restedness: float | None = None, *, asleep: bool | None = None,
    ) -> EmotionState:
        """Return the state at `now`; viewing a status or preparing a prompt does not create one."""
        row = self._conn.execute(
            "SELECT user_id, mood, energy, closeness, emotion_label, thought, updated_at FROM bot_state WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        rest = 1.0 if restedness is None else max(0.0, min(1.0, restedness))
        rest_factor = 0.55 + 0.45 * rest
        sleepy = self._is_sleep_hour(now.hour) if asleep is None else asleep

        if row is None:
            return EmotionState(
                user_id=user_id,
                mood=65.0,
                energy=(32.0 if sleepy else 75.0) * rest_factor,
                closeness=60.0,
                emotion_label="有点累了" if sleepy else "平静放松",
                thought="刚上线，心情还不错。",
                updated_at=now,
            )

        state = EmotionState(
            user_id=str(row["user_id"]),
            mood=float(row["mood"]),
            energy=float(row["energy"]),
            closeness=float(row["closeness"]),
            emotion_label=str(row["emotion_label"]),
            thought=str(row["thought"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

        # 按时间流逝自然衰减或恢复
        hours = max(0.0, (now - state.updated_at).total_seconds() / 3600.0)
        if hours >= 0.5:
            state.mood += (62.0 - state.mood) * min(0.5, hours * 0.04)
            target_energy = (28.0 if sleepy else 80.0) * rest_factor
            state.energy += (target_energy - state.energy) * min(0.6, hours * 0.12)
            if hours > 6:
                state.closeness += (55.0 - state.closeness) * min(0.4, (hours - 6) * 0.02)
            state.mood = _clamp(state.mood)
            state.energy = _clamp(state.energy)
            state.closeness = _clamp(state.closeness)
        return state

    def preview_reply_state(
        self, user_id: str, update: EmotionUpdate | None, now: datetime, *,
        restedness: float | None = None, asleep: bool | None = None,
    ) -> EmotionState:
        """只计算本轮状态（供选音色或确认后保存），不初始化或更新数据库。"""
        state = self.get_state(user_id, now, restedness, asleep=asleep)
        if update:
            state.mood = _clamp(state.mood + update.mood)
            state.energy = _clamp(state.energy + update.energy)
            state.closeness = _clamp(state.closeness + update.closeness)
            state.emotion_label = update.label or state.emotion_label
            state.thought = update.thought or state.thought
        else:
            # 模型没有附带标记时做一次温和的互动更新
            state.energy = _clamp(state.energy - 0.5)
            state.closeness = _clamp(state.closeness + 1.0)
            if (self._is_sleep_hour(now.hour) if asleep is None else asleep) and state.energy < 20:
                state.emotion_label = "有点累了"

        state.updated_at = now
        return state

    def apply_reply_update(
        self, user_id: str, update: EmotionUpdate | None, now: datetime, *,
        restedness: float | None = None, asleep: bool | None = None,
    ) -> EmotionState:
        state = self.preview_reply_state(user_id, update, now, restedness=restedness, asleep=asleep)
        self._save_state(state)
        return state

    def parse_and_apply_reply(
        self, user_id: str, reply: str, now: datetime, *, restedness: float | None = None, asleep: bool | None = None,
    ) -> str:
        clean_reply, update = extract_state_tag(reply)
        self.apply_reply_update(user_id, update, now, restedness=restedness, asleep=asleep)
        return clean_reply

    def format_status(
        self, user_id: str, bot_name: str, now: datetime, restedness: float | None = None, *, asleep: bool | None = None,
    ) -> str:
        s = self.get_state(user_id, now=now, restedness=restedness, asleep=asleep)
        return (
            f"【{bot_name}的当前状态】\n"
            f"情绪：{s.emotion_label}\n"
            f"心情：{s.mood:.0f}/100（{s.mood_desc()}）\n"
            f"精力：{s.energy:.0f}/100（{s.energy_desc()}）\n"
            f"亲近热度：{s.closeness:.0f}/100\n"
            f"内心独白：{s.thought or '（放空中）'}"
        )
