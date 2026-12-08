from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Protocol

from .config import ProactiveConfig
from .memory import MemoryStore, ReminderItem
from .onebot_transport import OneBotDeliveryUnknown

logger = logging.getLogger(__name__)

class ProactiveTarget(Protocol):
    def is_connected(self) -> bool: ...

    def owner_ids(self) -> list[int]: ...

    async def send_reminder(self, user_id: int, content: str) -> None: ...

    async def send_missed_reminders(self, user_id: int, items: list[ReminderItem]) -> None: ...

    async def send_greeting(self, user_id: int, reason: str | None = None) -> bool: ...


class ProactiveScheduler:
    """主动消息调度：到点日程提醒 + 沉默超时问候。

    OneBot 未连接时不做任何事，也就不会调用模型；模型回复 SKIP 后按配置冷却，避免反复调用模型。
    """

    def __init__(self, memory: MemoryStore, config: ProactiveConfig) -> None:
        self.memory = memory
        self.config = config
        self._conn: sqlite3.Connection = memory.conn
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS proactive_log (
                    user_id TEXT NOT NULL,
                    sent_date TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    last_sent_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, sent_date)
                );
                """
            )

    def update_config(self, config: ProactiveConfig) -> None:
        self.config = config

    def is_quiet_hour(self, hour: int) -> bool:
        start = self.config.quiet_hours_start
        end = self.config.quiet_hours_end
        if start <= end:
            return start <= hour < end
        return hour >= start or hour < end

    # -------------------- 问候状态 --------------------

    def daily_count(self, user_id: str, now: datetime) -> int:
        row = self._conn.execute(
            "SELECT count FROM proactive_log WHERE user_id = ? AND sent_date = ?",
            (user_id, now.strftime("%Y-%m-%d")),
        ).fetchone()
        return 0 if row is None else int(row["count"])

    def _skip_key(self, user_id: str) -> str:
        return f"proactive_skip_until:{user_id}"

    def skip_until(self, user_id: str) -> datetime | None:
        value = self.memory.get_meta(self._skip_key(user_id))
        return None if value is None else datetime.fromisoformat(value)

    def greetings_enabled(self, user_id: str) -> bool:
        preference = self.memory.get_meta(f"greetings_disabled:{user_id}")
        return self.config.enabled and (self.config.greetings_enabled if preference is None else preference != "1")

    def set_greetings_enabled(self, user_id: str, enabled: bool) -> None:
        self.memory.set_meta(f"greetings_disabled:{user_id}", "0" if enabled else "1")

    def greeting_due(self, user_id: str, now: datetime, *, state_user_id: str | None = None) -> bool:
        if not self.greetings_enabled(user_id) or self.is_quiet_hour(now.hour):
            return False
        if self.daily_count(user_id, now) >= self.config.max_daily_proactive:
            return False
        lookup_user = state_user_id or user_id
        if self.config.idle_reference == "user":
            last_time = self.memory.get_last_user_message_time(lookup_user)
        else:
            last_time = self.memory.get_last_message_time(lookup_user)
        if last_time is None:
            return False
        if (now - last_time).total_seconds() / 3600.0 < self.config.min_idle_hours:
            return False
        skip_until = self.skip_until(user_id)
        return skip_until is None or skip_until <= now

    def record_greeting_sent(self, user_id: str, now: datetime) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO proactive_log (user_id, sent_date, count, last_sent_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(user_id, sent_date)
                DO UPDATE SET count = count + 1, last_sent_at = excluded.last_sent_at
                """,
                (user_id, now.strftime("%Y-%m-%d"), now.isoformat(timespec="seconds")),
            )

    def record_greeting_skipped(self, user_id: str, now: datetime) -> None:
        until = now + timedelta(minutes=self.config.skip_cooldown_minutes)
        self.memory.set_meta(self._skip_key(user_id), until.isoformat(timespec="seconds"))

    # -------------------- 日程提醒 --------------------

    def split_due_reminders(self, now: datetime) -> tuple[list[ReminderItem], dict[str, list[ReminderItem]]]:
        """把到期提醒分成「仍在时效内」和「已错过（按用户分组）」两类。"""
        grace = timedelta(minutes=self.config.reminder_grace_minutes)
        fresh: list[ReminderItem] = []
        missed: dict[str, list[ReminderItem]] = {}
        for rem in self.memory.get_due_reminders(now):
            if now - rem.remind_at > grace:
                missed.setdefault(rem.user_id, []).append(rem)
            else:
                fresh.append(rem)
        return fresh, missed

    # -------------------- 调度 --------------------

    async def tick_once(
        self,
        now: datetime,
        target: ProactiveTarget,
        *,
        life_reason_provider: Callable[[int, datetime, int], str | None] | None = None,
        life_enabled: bool = False,
        greeting_allowed: Callable[[int], bool] | None = None,
    ) -> dict[str, int]:
        stats = {"reminders_sent": 0, "missed_notified": 0, "greetings_sent": 0}
        if not self.config.enabled or not target.is_connected():
            return stats

        fresh, missed = self.split_due_reminders(now)
        owners = set(target.owner_ids())

        for user_id, items in missed.items():
            if int(user_id) not in owners:
                continue
            try:
                await target.send_missed_reminders(int(user_id), items)
            except OneBotDeliveryUnknown:
                logger.warning("错过提醒汇总发送结果未知，停止重发")
                for rem in items:
                    self.memory.set_reminder_status(rem.id, "expired")
                continue
            except sqlite3.Error:
                raise
            except Exception as exc:
                logger.warning("错过提醒汇总未确认：%s", type(exc).__name__)
                continue
            for rem in items:
                self.memory.set_reminder_status(rem.id, "expired")
            stats["missed_notified"] += len(items)

        for rem in fresh:
            if int(rem.user_id) not in owners:
                continue
            try:
                await target.send_reminder(int(rem.user_id), rem.content)
            except OneBotDeliveryUnknown:
                logger.warning("提醒 #%d 发送结果未知，停止重发", rem.id)
                self.memory.set_reminder_status(rem.id, "expired")
                continue
            except sqlite3.Error:
                raise
            except Exception as exc:
                logger.warning("提醒未确认：%s", type(exc).__name__)
                continue
            self.memory.set_reminder_status(rem.id, "sent")
            stats["reminders_sent"] += 1

        scope_user = getattr(target, "state_user_id", str)
        for owner in sorted(owners):
            uid = str(owner)
            if greeting_allowed is not None and not greeting_allowed(owner):
                continue
            reason = None
            if life_reason_provider is not None:
                reason = life_reason_provider(owner, now, self.daily_count(uid, now))
            if reason is None:
                if life_enabled:
                    continue
                if not self.greeting_due(uid, now, state_user_id=scope_user(owner)):
                    continue
            try:
                sent = await target.send_greeting(owner, reason)
            except sqlite3.Error:
                raise
            except Exception as exc:
                logger.warning("主动问候失败：%s", type(exc).__name__)
                self.record_greeting_skipped(uid, now)
                continue
            if sent:
                self.record_greeting_sent(uid, now)
                stats["greetings_sent"] += 1
            else:
                self.record_greeting_skipped(uid, now)

        return stats
