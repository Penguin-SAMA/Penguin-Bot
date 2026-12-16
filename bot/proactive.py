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
    """主动消息调度：到点日程提醒和闲聊问候。

    OneBot 未连接时不做任何事，也就不会调用模型；模型回复 SKIP 后按配置冷却，避免反复调用模型。
    """

    def __init__(self, memory: MemoryStore, config: ProactiveConfig) -> None:
        self.memory = memory
        self.config = config
        self.last_result: dict[str, tuple[datetime, str]] = {}
        self.retry_after_failure: dict[str, datetime] = {}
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
        return self.blocker(user_id, now, state_user_id or user_id) is None

    def last_sent(self, user_id: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT last_sent_at FROM proactive_log WHERE user_id = ? ORDER BY sent_date DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        return datetime.fromisoformat(row[0]) if row else None

    def idle_since(self, lookup_user: str) -> datetime | None:
        if self.config.idle_reference == "user":
            return self.memory.get_last_user_message_time(lookup_user)
        return self.memory.get_last_message_time(lookup_user)

    def blocker(self, uid: str, now: datetime, lookup_user: str, *, life: bool = False) -> str | None:
        if not self.config.enabled:
            return "主动消息总开关已关闭"
        if not self.greetings_enabled(uid):
            return "个人问候已关闭"
        explicit = self.config.model_fields_set.intersection({"quiet_hours_start", "quiet_hours_end"})
        if (not life or explicit) and self.is_quiet_hour(now.hour):
            return f"免打扰至 {self.config.quiet_hours_end:02d}:00"
        if self.daily_count(uid, now) >= self.config.max_daily_proactive:
            return "今日已达上限"
        last_time = self.idle_since(lookup_user)
        if last_time is None:
            return "尚无聊天记录，请先发一条普通消息"
        due = last_time + timedelta(hours=self.config.min_idle_hours)
        if now < due:
            return f"沉默时间不足，{due:%m-%d %H:%M:%S} 后可检查"
        last = self.last_sent(uid)
        if last:
            due = last + timedelta(minutes=self.config.min_greeting_interval_minutes)
            if now < due:
                return f"发送间隔保护至 {due:%m-%d %H:%M:%S}"
        until = self.skip_until(uid)
        if until and now < until:
            cause = self.memory.get_meta(f"proactive_cooldown_reason:{uid}") or "问候"
            return f"{cause}，冷却至 {until:%m-%d %H:%M:%S}"
        return None

    def note(self, uid: str, now: datetime, result: str) -> None:
        if uid not in self.last_result or self.last_result[uid][1] != result:
            logger.info("主动问候 [%s] %s", uid, result)
        self.last_result[uid] = (now, result)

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

    def record_greeting_skipped(
        self, user_id: str, now: datetime, *, minutes: float | None = None, cause: str = "模型决定跳过（SKIP）",
    ) -> None:
        until = now + timedelta(minutes=self.config.skip_cooldown_minutes if minutes is None else minutes)
        self.memory.set_meta(self._skip_key(user_id), until.isoformat(timespec="seconds"))
        self.memory.set_meta(f"proactive_cooldown_reason:{user_id}", cause)
        self.note(user_id, now, cause)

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
                self.note(uid, now, "生气中，暂停问候")
                continue
            blocked = self.blocker(uid, now, scope_user(owner), life=life_enabled)
            if blocked:
                self.note(uid, now, blocked)
                continue
            reason = None
            try:
                if life_enabled and life_reason_provider is not None:
                    reason = life_reason_provider(owner, now, self.daily_count(uid, now))
                    if reason is None:
                        continue
                self.retry_after_failure.pop(uid, None)
                sent = await target.send_greeting(owner, reason)
            except sqlite3.Error:
                raise
            except OneBotDeliveryUnknown:
                self.record_greeting_skipped(uid, now, cause="投递结果未知，暂停重发", minutes=max(
                    self.config.min_greeting_interval_minutes, self.config.skip_cooldown_minutes,
                    self.config.failure_retry_minutes,
                ))
                continue
            except Exception as exc:
                logger.warning("主动问候失败：%s", type(exc).__name__)
                self.retry_after_failure[uid] = now
                self.record_greeting_skipped(
                    uid, now, minutes=self.config.failure_retry_minutes, cause=f"失败（{type(exc).__name__}），稍后重试",
                )
                continue
            if sent:
                self.record_greeting_sent(uid, now)
                self.note(uid, now, "已发送")
                stats["greetings_sent"] += 1
            else:
                self.record_greeting_skipped(uid, now)

        return stats
