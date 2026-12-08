from __future__ import annotations

import asyncio
import random
import unittest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, Mock

from bot.config import LifeConfig
from bot.onebot import QQBotServer
from bot.schemas import LifePlan, LifePlanItem, LifeSummary, PersonalityDelta
from tests.support import FakeNapCat, connect_napcat, fresh_dir, write_config, write_persona


class LifeRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        work = fresh_dir(f"life_runtime_{self._testMethodName}")
        self.now = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)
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
        await self.bot._run_life_plan(self.now)
        items = self.bot.life.summary_items(self.day)
        self.assertEqual([item.title for item in items], ["上班", "收拾房间"])
        self.llm.plan_day.assert_awaited_once()

        # 模拟已经入夜：把入睡时间改到一小时前，再跑总结任务
        self.bot.life.store.update_day(
            self.bot.life.persona_id, self.day,
            sleep_at=self.now - timedelta(hours=1), status="planned",
            updated_at=self.now,
        )
        await self.bot._run_life_summary(self.now)
        summary = self.bot.life.store.get_summary(self.bot.life.persona_id, self.day)
        self.assertIsNotNone(summary)
        self.assertIn("收拾", summary["diary"])
        self.llm.summarize_day.assert_awaited_once()
        self.assertGreater(self.bot.personality.scores(self.now)["sociability"], 60)

        await self.peer.send_text("/日记")
        self.assertIn("今天上班", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/生活")
        self.assertIn("生活", await self.peer.next_text(timeout=5))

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
        await self.bot._send_reply_with_rhythm(
            self.peer_id, "第一句\n第二句\n第三句", None, reply_style="one",
        )
        text = await self.peer.next_text(timeout=5)
        self.assertIn("第一句", text)
        self.assertIn("第二句", text)

    async def test_reply_style_samples_configured_weights(self):
        styles = {self.bot.reply_style(self.now) for _ in range(50)}
        self.assertTrue(styles.issubset({"one", "two", "burst", "tiny"}))
        self.assertIn("one", styles)

    async def test_life_event_drives_proactive_message(self):
        self.bot.config.proactive.enabled = True
        self.bot.config.proactive.quiet_hours_start = 0
        self.bot.config.proactive.quiet_hours_end = 0
        uid = self.bot.state_user_id(self.peer_id)
        message_id = self.bot.memory.add_message(uid, "user", "我去忙了")
        now = datetime.now().replace(hour=19, minute=30, second=0, microsecond=0)
        with self.bot.memory.conn:
            self.bot.memory.conn.execute(
                "UPDATE messages SET created_at = ? WHERE id = ?",
                ((now - timedelta(hours=8)).isoformat(timespec="seconds"), message_id),
            )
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
        now = datetime.now()
        self.bot.life.ensure_day(now)
        self.bot.life.store.update_day(
            self.bot.life.persona_id, self.bot.life.resolve_day(now),
            sleep_at=now - timedelta(hours=1), updated_at=now,
        )
        self.bot.config.life.deep_sleep_enabled = True
        self.bot.config.life.deep_sleep_start = (now - timedelta(minutes=30)).strftime("%H:%M")
        self.bot.config.life.deep_sleep_end = (now + timedelta(minutes=30)).strftime("%H:%M")
        uid = self.bot.state_user_id(self.peer_id)

        await self.peer.send_text("睡不着，在吗")
        with self.assertRaises(TimeoutError):
            await self.peer.next_action(timeout=1.5)
        self.llm.chat.assert_not_awaited()
        self.assertEqual(self.bot.memory.get_recent_messages(uid, limit=1)[0].content, "睡不着，在吗")

        await self.peer.send_text("/使用菜单")
        self.assertIn("使用菜单", await self.peer.next_text(timeout=5))

        self.bot.config.life.deep_sleep_start = (now + timedelta(minutes=60)).strftime("%H:%M")
        self.bot.config.life.deep_sleep_end = (now + timedelta(minutes=120)).strftime("%H:%M")
        await self.peer.send_text("醒了")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")

    @property
    def peer_id(self) -> int:
        return self.bot.config.onebot.owner_qq[0]


if __name__ == "__main__":
    unittest.main()
