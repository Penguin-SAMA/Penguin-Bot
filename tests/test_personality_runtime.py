from __future__ import annotations

import asyncio
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from bot.onebot import QQBotServer
from tests.support import FakeNapCat, connect_napcat, fresh_dir, write_config, write_persona


class PersonalityRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        work = fresh_dir(f"personality_runtime_{self._testMethodName}")
        self.llm = Mock(chat=AsyncMock(return_value="收到"), close=AsyncMock())
        self.bot = QQBotServer(
            write_config(work, personality={"enabled": True}, proactive={"enabled": False}),
            write_persona(work),
            llm_factory=lambda *_: self.llm,
        )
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

    async def test_personality_report_and_reset(self):
        await self.peer.send_text("/人格")
        report = await self.peer.next_text(timeout=5)
        self.assertIn("人格属性", report)
        self.assertIn("懒惰", report)
        self.assertIn("MBTI", report)
        await self.peer.send_text("/人格 重置")
        self.assertIn("重置", await self.peer.next_text(timeout=5))

    async def test_personality_context_reaches_chat(self):
        persona_id = self.bot.personality.persona_id
        now = datetime.now()
        self.bot.personality.store.set_score(persona_id, "laziness", 90, now)
        await self.peer.send_text("在吗")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        messages = self.llm.chat.await_args.args[0]
        self.assertIn("懒", messages[-1]["content"])

    async def test_disabled_personality_is_inert(self):
        self.bot.config.personality.enabled = False
        self.bot.personality.update_config(self.bot.config.personality)
        await self.peer.send_text("/人格")
        self.assertIn("未启用", await self.peer.next_text(timeout=5))
        self.assertIsNone(self.bot.personality_context("u", datetime.now()))


    async def test_sulk_tag_and_comfort_clear(self):
        uid = self.bot.state_user_id(self.bot.config.onebot.owner_qq[0])
        self.llm.chat.return_value = "哼 [sulk:答应了又反悔]"
        await self.peer.send_text("你怎么又忘了")
        self.assertEqual(await self.peer.next_text(timeout=5), "哼")
        self.assertGreater(self.bot.personality.sulk_state(uid, datetime.now())[0], 0)
        await self.peer.send_text("/人格")
        self.assertIn("怒气", await self.peer.next_text(timeout=5))

        self.llm.chat.return_value = "收到"
        await self.peer.send_text("对不起，我错了，别生气")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        self.assertEqual(self.bot.personality.sulk_state(uid, datetime.now())[0], 0)

    async def test_sulk_suppresses_proactive(self):
        uid = self.bot.state_user_id(self.bot.config.onebot.owner_qq[0])
        now = datetime.now()
        self.bot.config.proactive.enabled = True
        self.bot.config.proactive.quiet_hours_start = 0
        self.bot.config.proactive.quiet_hours_end = 0
        self.bot.personality.trigger_sulk(uid, "被忽略了", now)
        self.assertTrue(self.bot.personality.suppresses_proactive(uid, now))
        stats = await self.bot.proactive.tick_once(
            now, self.bot, greeting_allowed=lambda owner: False,
        )
        self.assertEqual(stats["greetings_sent"], 0)

    async def test_feature_command_toggles_personality(self):
        await self.peer.send_text("/功能 关闭 人格")
        self.assertIn("已关闭", await self.peer.next_text(timeout=5))
        self.assertFalse(self.bot.config.personality.enabled)
        await self.peer.send_text("/人格")
        self.assertIn("未启用", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/功能 开启 人格")
        self.assertIn("已开启", await self.peer.next_text(timeout=5))
        self.assertTrue(self.bot.config.personality.enabled)
        await self.peer.send_text("/人格")
        self.assertIn("人格属性", await self.peer.next_text(timeout=5))

    async def test_feature_command_can_toggle_other_flags(self):
        await self.peer.send_text("/功能 开启 主动问候")
        reply = await self.peer.next_text(timeout=5)
        self.assertIn("已开启", reply)
        self.assertTrue(self.bot.config.proactive.enabled)
        await self.peer.send_text("/功能 关闭 主动问候")
        self.assertIn("已关闭", await self.peer.next_text(timeout=5))
        self.assertFalse(self.bot.config.proactive.enabled)


if __name__ == "__main__":
    unittest.main()
