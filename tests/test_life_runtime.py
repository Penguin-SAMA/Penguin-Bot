from __future__ import annotations

import asyncio
import random
import unittest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, Mock

from bot.onebot import QQBotServer
from bot.onebot_transport import OneBotDeliveryUnknown
from bot.schemas import LifePlan, LifePlanItem, LifeSummary, PersonalityDelta
from tests.support import FakeNapCat, connect_napcat, fresh_dir, write_config, write_persona


class LifeRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        work = fresh_dir(f"life_runtime_{self._testMethodName}")
        self.now = datetime(2024, 12, 2, 10)
        self.day = self.now.date().isoformat()
        self.llm = Mock(
            chat=AsyncMock(return_value="收到"),
            plan_day=AsyncMock(return_value=LifePlan(items=[
                LifePlanItem(title="上班", start="09:00", end="12:00", kind="work", availability="busy"),
                LifePlanItem(title="收拾房间", start="14:00", end="15:00", kind="chore", availability="free"),
            ])),
            summarize_day=AsyncMock(return_value=LifeSummary(
                diary="今天上班，回来收拾了一下房间。",
                highlights=["收拾房间"],
                tomorrow_intent=["早点睡"],
                self_memories=[],
                personality_deltas=[PersonalityDelta(axis="sociability", delta=2.0, reason="聊得开心")],
            )),
            close=AsyncMock(),
        )
        self.bot = QQBotServer(
            write_config(
                work,
                life={"enabled": True, "check_interval_seconds": 3600},
                proactive={"enabled": False},
                personality={"enabled": True},
            ),
            write_persona(work),
            llm_factory=lambda *_: self.llm,
            now_fn=lambda: self.now,
        )
        self.bot.life.rng = random.Random(0)
        self.task = asyncio.create_task(self.bot.serve_forever())
        self.addAsyncCleanup(self.stop_bot)
        await asyncio.wait_for(self.bot.started.wait(), 10)
        self.peer = FakeNapCat(await connect_napcat(self.bot.listen_port))
        self.addAsyncCleanup(self.peer.close)

    async def stop_bot(self):
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        finally:
            self.bot.close()

    async def test_plan_and_summary_are_persisted(self):
        wish = "周末去山顶看日出"
        self.bot.life.add_wish(wish, self.now)
        await self.bot._run_life_plan(self.now)
        items = self.bot.life.summary_items(self.day)
        self.assertEqual([item.title for item in items], ["上班", "收拾房间"])
        self.llm.plan_day.assert_awaited_once()
        self.assertIn(wish, self.llm.plan_day.await_args.args[0][-1]["content"])
        await self.peer.send_text("/数据说明")
        notice = await self.peer.next_text(timeout=5)
        self.assertIn("愿望", notice)
        self.assertIn("总结模型", notice)

        # 午夜已过，但 04:00 之前仍属于前一生活日。
        self.now = datetime(2024, 12, 3, 3, 59)
        await self.bot._run_life_summary(self.now)
        summary = self.bot.life.store.get_summary(self.bot.life.persona_id, self.day)
        self.assertIsNotNone(summary)
        self.assertIn("收拾", summary["diary"])
        self.assertEqual(datetime.fromisoformat(summary["created_at"]), self.now)
        self.llm.summarize_day.assert_awaited_once()
        self.assertIn(wish, self.llm.summarize_day.await_args.args[0][-1]["content"])
        self.assertGreater(self.bot.personality.scores(self.now)["sociability"], 60)

        await self.peer.send_text("/日记")
        self.assertIn("今天上班", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/生活")
        self.assertIn(self.day, await self.peer.next_text(timeout=5))

        self.now += timedelta(minutes=1)
        await self.peer.send_text("/日记")
        self.assertIn("2024-12-03 还没有写日记", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/日记 昨天")
        self.assertIn("今天上班", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/生活")
        self.assertIn("2024-12-03", await self.peer.next_text(timeout=5))

    async def test_plan_failure_uses_routine_fallback_and_chat_keeps_working(self):
        self.llm.plan_day.side_effect = RuntimeError("offline")
        for _ in range(3):
            await self.bot._run_life_plan(self.now)
        items = self.bot.life.summary_items(self.day)
        self.assertTrue(items)
        self.assertTrue(all(item.kind == "routine" for item in items))
        await self.peer.send_text("在吗")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")

    async def test_single_style_merges_newlines_into_one_message(self):
        await self.bot._deliver_model_reply(
            self.peer_id, "第一句\n第二句\n第三句", reply_style="one",
        )
        text = await self.peer.next_text(timeout=5)
        self.assertIn("第一句", text)
        self.assertIn("第二句", text)

    async def test_reply_style_samples_configured_weights(self):
        styles = {self.bot.reply_style(self.now) for _ in range(50)}
        self.assertTrue(styles.issubset({"one", "two", "burst", "tiny"}))
        self.assertIn("one", styles)

    async def test_proactive_status_and_half_hour_boundary(self):
        self.bot.config.proactive.enabled = True
        self.bot.config.life.enabled = False
        uid = self.bot.state_user_id(self.peer_id)
        self.bot.memory.add_message(uid, "user", "先去忙了")
        self.now += timedelta(minutes=29, seconds=59)
        await self.peer.send_text("/主动状态")
        self.assertIn("沉默时间不足", await self.peer.next_text(timeout=5))
        scheduler = self.bot.proactive
        self.assertEqual((await scheduler.tick_once(self.now, self.bot))["greetings_sent"], 0)
        self.now += timedelta(seconds=1)
        self.assertEqual((await scheduler.tick_once(self.now, self.bot))["greetings_sent"], 1)
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        self.assertIn("发送间隔保护", self.bot._proactive_status(self.peer_id, self.now))
        self.assertFalse(scheduler.greeting_due(str(self.peer_id), self.now + timedelta(minutes=119)))
        self.assertTrue(scheduler.greeting_due(str(self.peer_id), self.now + timedelta(minutes=120)))

    async def test_unknown_delivery_and_midnight_spacing(self):
        cfg = self.bot.config.proactive
        cfg.enabled = True
        cfg.quiet_hours_start = cfg.quiet_hours_end = 0
        scheduler = self.bot.proactive
        uid = str(self.peer_id)
        self.bot.memory.add_message(uid, "user", "你好")
        self.bot.send_greeting = AsyncMock(side_effect=OneBotDeliveryUnknown())
        await scheduler.tick_once(self.now + timedelta(hours=1), self.bot)
        self.assertIn("投递结果未知", scheduler.blocker(uid, self.now + timedelta(hours=2), uid))
        self.assertEqual(scheduler.daily_count(uid, self.now), 0)
        late = self.now.replace(hour=23, minute=55)
        scheduler.record_greeting_sent(uid, late)
        self.assertFalse(scheduler.greeting_due(uid, late + timedelta(minutes=10)))
        self.assertTrue(scheduler.greeting_due(uid, late + timedelta(minutes=120)))

    async def test_failure_retries_without_random_draw_and_skip_cools_down(self):
        self.bot.config.proactive.enabled = True
        uid = self.bot.state_user_id(self.peer_id)
        self.bot.memory.add_message(uid, "user", "先去忙了")
        self.now = self.now.replace(hour=20, minute=30)
        self.bot.life.ensure_day(self.now)
        self.bot.life.rng = Mock()
        self.bot.life.rng.random.return_value = 0.999
        self.llm.chat.side_effect = [TimeoutError(), "SKIP", "收到"]

        async def tick():
            return await self.bot.proactive.tick_once(
                self.now, self.bot, life_reason_provider=self.bot._life_reason, life_enabled=True,
            )

        await tick()  # 8 小时兜底
        self.llm.chat.assert_awaited_once()
        self.bot.config.proactive.fallback_idle_hours = 24
        self.now += timedelta(minutes=4)
        await tick()
        self.llm.chat.assert_awaited_once()
        self.now += timedelta(minutes=1)
        await tick()
        self.assertEqual(self.llm.chat.await_count, 2)
        self.assertEqual(self.bot.proactive.skip_until(str(self.peer_id)), self.now + timedelta(minutes=30))
        self.assertEqual(self.bot.proactive.daily_count(str(self.peer_id), self.now), 0)

    async def test_life_greeting_after_five_sent_today(self):
        self.bot.config.proactive.enabled = True
        self.bot.config.proactive.max_daily_proactive = 5  # 旧版配置
        uid = str(self.peer_id)
        self.bot.memory.add_message(self.bot.state_user_id(self.peer_id), "user", "先去忙了")
        for hour in (10, 12, 14, 16, 18):
            self.bot.proactive.record_greeting_sent(uid, self.now.replace(hour=hour, minute=30))
        self.now = self.now.replace(hour=20, minute=30)
        stats = await self.bot.proactive.tick_once(
            self.now, self.bot, life_reason_provider=self.bot._life_reason, life_enabled=True,
        )
        self.assertEqual(stats["greetings_sent"], 1)
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        self.assertIn("今日已发 6 条（不限次数）", self.bot._proactive_status(self.peer_id, self.now))

    async def test_life_event_drives_proactive_message(self):
        self.bot.config.proactive.enabled = True
        self.bot.config.proactive.quiet_hours_start = 0
        self.bot.config.proactive.quiet_hours_end = 0
        uid = self.bot.state_user_id(self.peer_id)
        self.bot.memory.add_message(uid, "user", "我去忙了")
        busy = self.now.replace(hour=19, minute=30)
        self.assertIsNone(self.bot._life_reason(self.peer_id, busy))  # 示例人设正在做饭
        now = self.now = busy + timedelta(hours=1)
        self.bot.life.rng = random.Random(0)
        self.bot.life.ensure_day(now)
        self.bot.life.rng = Mock()
        self.bot.life.rng.random.return_value = 0.0
        stats = await self.bot.proactive.tick_once(
            now, self.bot, life_reason_provider=self.bot._life_reason, life_enabled=True,
        )
        self.assertEqual(stats["greetings_sent"], 1)
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        self.llm.chat.assert_awaited_once()
        self.assertIn("想主动", self.llm.chat.await_args.args[0][-1]["content"])
        self.assertEqual(self.bot.memory.get_last_message_time(uid), self.now)

    async def test_reminder_uses_same_clock_for_validation_and_delivery(self):
        await self.peer.send_text("/提醒 2024-12-02 10:01 吃药")
        self.assertIn("已记下提醒", await self.peer.next_text(timeout=5))
        self.bot.config.proactive.enabled = True
        self.bot.config.proactive.quiet_hours_start = 9
        self.bot.config.proactive.quiet_hours_end = 12
        self.now += timedelta(minutes=1)
        stats = await self.bot.proactive.tick_once(self.now, self.bot)
        self.assertEqual(stats["reminders_sent"], 1)
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")

    async def test_late_bedtime_is_independent_of_quiet_and_silent_windows(self):
        uid = self.bot.state_user_id(self.peer_id)
        self.bot.memory.add_message(uid, "user", "先去忙了")
        self.bot.config.proactive.enabled = True
        self.bot.config.life.proactive_chance_per_check = 1.0
        self.bot.config.life.deep_sleep_enabled = True  # 01:00–06:00
        day = self.bot.life.ensure_day(self.now)
        bedtime = datetime(2024, 12, 3, 4, 30)
        self.bot.life.store.update_day(day.persona_id, day.day, sleep_at=bedtime, sleep_decided=True)

        self.now = bedtime - timedelta(minutes=15)  # 已换生活日，昨晚的熬夜尚未结束
        self.assertFalse(self.bot.life.snapshot(self.now).asleep)
        self.assertFalse(self.bot._in_deep_sleep())
        self.assertGreater(self.bot._emotion_state("awake", self.now).energy, 40)
        self.assertIsNotNone(self.bot._life_reason(self.peer_id, self.now))

        self.bot.config.proactive.quiet_hours_start = 23
        self.bot.config.proactive.quiet_hours_end = 8
        self.assertIsNone(self.bot._life_reason(self.peer_id, self.now))
        self.assertFalse(self.bot._in_deep_sleep())
        self.bot.config.proactive.quiet_hours_start = self.bot.config.proactive.quiet_hours_end = 0

        self.now = bedtime
        self.assertTrue(self.bot.life.snapshot(self.now).asleep)
        self.assertTrue(self.bot._in_deep_sleep())
        self.assertLess(self.bot._emotion_state("asleep", self.now).energy, 40)
        self.assertIsNone(self.bot._life_reason(self.peer_id, self.now))

        self.bot.config.life.deep_sleep_enabled = False
        self.assertFalse(self.bot._in_deep_sleep())
        self.assertTrue(self.bot.life.snapshot(self.now).asleep)
        self.bot.config.life.enabled = False
        self.bot.config.emotion.sleep_start_hour = self.bot.config.emotion.sleep_end_hour = 0
        self.assertGreater(self.bot._emotion_state("fallback", self.now).energy, 40)

    async def test_wish_commands(self):
        await self.peer.send_text("/愿望 加 周末去吃拉面")
        self.assertIn("已加入愿望清单", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/愿望")
        self.assertIn("周末去吃拉面", await self.peer.next_text(timeout=5))
        wish_id = self.bot.life.open_wishes()[0]["id"]
        await self.peer.send_text(f"/愿望 完成 {wish_id}")
        self.assertIn("已标记愿望", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/愿望")
        self.assertIn("最近完成", await self.peer.next_text(timeout=5))

    async def test_deep_sleep_records_chat_without_reply_but_keeps_commands(self):
        self.now = datetime(2024, 12, 3, 2)
        self.bot.config.life.deep_sleep_enabled = True
        uid = self.bot.state_user_id(self.peer_id)

        await self.peer.send_text("睡不着，在吗")
        with self.assertRaises(TimeoutError):
            await self.peer.next_action(timeout=1.5)
        self.llm.chat.assert_not_awaited()
        recorded = self.bot.memory.get_recent_messages(uid, limit=1)[0]
        self.assertEqual(recorded.content, "睡不着，在吗")
        self.assertEqual(recorded.created_at, self.now)

        await self.peer.send_text("/使用菜单")
        self.assertIn("使用菜单", await self.peer.next_text(timeout=5))

        self.now = self.now.replace(hour=6)
        await self.peer.send_text("醒了")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")

    async def test_silent_message_cannot_commit_an_in_progress_index_switch(self):
        self.now = datetime(2024, 12, 3, 2)
        self.bot.config.life.deep_sleep_enabled = True
        uid = self.bot.state_user_id(self.peer_id)
        conn = self.bot.memory.conn
        async with self.bot._gate.write():
            conn.execute("INSERT INTO meta(key, value) VALUES ('index-candidate', 'unpublished')")
            try:
                self.bot._receive_message(self.peer_id, "晚安")
                await asyncio.sleep(0)
                self.assertTrue(conn.in_transaction)
                self.assertEqual(self.bot.memory.get_recent_messages(uid, 1), [])
            finally:
                conn.rollback()
        async with asyncio.timeout(2):
            while not self.bot.memory.get_recent_messages(uid, 1):
                await asyncio.sleep(0)
        self.assertIsNone(self.bot.memory.get_meta("index-candidate"))
        self.assertEqual(self.bot.memory.get_recent_messages(uid, 1)[0].content, "晚安")

    @property
    def peer_id(self) -> int:
        return self.bot.config.onebot.owner_qq[0]


if __name__ == "__main__":
    unittest.main()
