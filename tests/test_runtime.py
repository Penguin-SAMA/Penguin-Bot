import asyncio
import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from bot.onebot import QQBotServer
from bot.onebot_transport import OneBotDeliveryUnknown, OneBotTransport
from bot.config import OneBotConfig
from bot.run_status import read_status, write_status
from bot.schemas import MemoryOps
from tests.support import OWNER_QQ, FakeNapCat, connect_napcat, fresh_dir, write_config, write_persona


class RuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        work = fresh_dir(f"runtime_{self._testMethodName}")
        self.llm = Mock(chat=AsyncMock(return_value="收到"), close=AsyncMock())
        self.bot = QQBotServer(write_config(work), write_persona(work), llm_factory=lambda *_: self.llm)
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

    async def test_send_failure_is_local_to_request(self):
        self.peer.fail_actions = True
        await self.peer.send_text("/使用菜单")
        await self.peer.next_text(timeout=5)
        self.peer.fail_actions = False
        await self.peer.send_text("/使用菜单")
        self.assertIn("使用菜单", await self.peer.next_text(timeout=5))
        self.assertFalse(self.task.done())

    async def test_bad_frame_does_not_stop_text_chat(self):
        await self.peer.ws.send("invalid JSON")
        await self.peer.send_text("/使用菜单")
        self.assertIn("使用菜单", await self.peer.next_text(timeout=5))

    async def test_voice_error_falls_back_to_text(self):
        self.bot.config.tts.enabled = True
        self.bot.tts = Mock(synthesize=AsyncMock(side_effect=RuntimeError("test")), close=AsyncMock())
        await self.bot._deliver_model_reply(OWNER_QQ, "你好", force_voice=True)
        self.assertEqual(await self.peer.next_text(timeout=5), "你好")

    async def test_bootstrap_text_chat_with_injected_model(self):
        await self.peer.send_text("你在吗")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        self.llm.chat.assert_awaited_once()

    async def test_online_context_dedup_can_be_disabled(self):
        uid = self.bot.state_user_id(OWNER_QQ)
        fact = "请记住：正式会议统一使用蓝色文件夹。"
        self.bot.memory.add_message(uid, "user", fact)
        self.bot.memory.add_message(uid, "assistant", "记下了。")
        self.bot.memory.add_memory(uid, fact, "profile", 5)

        async def send_and_count(text):
            await self.peer.send_text(text)
            self.assertEqual(await self.peer.next_text(timeout=5), "收到")
            messages = self.llm.chat.await_args.args[0]
            self.assertIn(text, messages[-1]["content"])
            return sum(message["content"].count(fact) for message in messages)

        self.assertEqual(await send_and_count("今天的会议怎么准备？"), 1)
        self.bot.config.optimization.enable_context_budget = False
        self.assertEqual(await send_and_count("明天的会议又怎么准备？"), 2)

    async def test_greeting_preference_does_not_cancel_reminders(self):
        self.bot.config.proactive.enabled = True
        self.bot.config.proactive.greetings_enabled = False
        self.assertFalse(self.bot.proactive.greetings_enabled(str(OWNER_QQ)))
        await self.peer.send_text("/主动问候 开启")
        self.assertIn("已开启", await self.peer.next_text(timeout=5))
        self.bot.memory.add_reminder(str(OWNER_QQ), datetime.now() + timedelta(days=1), "future appointment")
        await self.peer.send_text("/主动问候 关闭")
        self.assertIn("已关闭", await self.peer.next_text(timeout=5))
        self.assertFalse(self.bot.proactive.greetings_enabled(str(OWNER_QQ)))
        self.assertEqual(len(self.bot.memory.list_pending_reminders(str(OWNER_QQ))), 1)

    async def test_no_query_embedding_when_recall_is_disabled(self):
        self.bot.config.knowledge.enabled = False
        self.bot.config.optimization.recalled_memory_limit = 0
        self.bot.embedding = Mock(embed_text=AsyncMock(), close=AsyncMock())
        await self.peer.send_text("告诉我今天的安排是什么")
        self.assertEqual(await self.peer.next_text(timeout=5), "收到")
        self.bot.embedding.embed_text.assert_not_awaited()

    async def test_failed_model_still_delivers_plain_reminder(self):
        self.llm.chat.side_effect = RuntimeError("model offline")
        await self.bot.send_reminder(OWNER_QQ, "十点开会")
        self.assertEqual(await self.peer.next_text(timeout=5), "提醒：十点开会")

    async def test_delete_confirmation_and_page(self):
        self.bot.memory.add_message(str(OWNER_QQ), "user", "old dialog")
        for index in range(6):
            self.bot.memory.add_memory(str(OWNER_QQ), f"old fact {index}", "other", 3)
        await self.peer.send_text("/记忆 2")
        page = await self.peer.next_text(timeout=5)
        self.assertIn("第 2/2 页", page)
        self.assertEqual(page.count("old fact"), 1)
        await self.peer.send_text("/删除数据 全部")
        preview = await self.peer.next_text(timeout=5)
        self.assertIn("/确认删除 ", preview)
        command = preview.split("/确认删除 ", 1)[1].split()[0]
        self.assertTrue(self.bot.memory.list_memories(str(OWNER_QQ)))
        await self.peer.send_text(f"/确认删除 {command}")
        self.assertIn("已删除", await self.peer.next_text(timeout=5))
        await self.peer.send_text(f"/确认删除 {command}")
        self.assertIn("无效", await self.peer.next_text(timeout=5))
        await self.peer.send_text("/记忆 1")
        self.assertIn("没有", await self.peer.next_text(timeout=5))
        with closing(sqlite3.connect(self.bot.config.memory.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)

    async def test_deletion_disallows_stale_summarization(self):
        uid = str(OWNER_QQ)
        self.bot.memory.add_message(uid, "user", "old dialog")
        started = asyncio.Event()
        release = asyncio.Event()

        async def extract(_messages):
            started.set()
            await release.wait()
            return MemoryOps.model_validate({
                "add": [{"content": "stale fact", "category": "other", "importance": 3}],
                "update": [], "delete": [], "reminders": [],
            })

        self.bot.llm.extract_memories = extract
        job = asyncio.create_task(self.bot.run_memory_summarization(uid, force=True))
        try:
            await asyncio.wait_for(started.wait(), 5)
            preview = await self.bot._delete_data_command(OWNER_QQ, uid, "/delete-data", "历史")
            token = preview.split("/确认删除 ", 1)[1].split()[0]
            self.assertIn("已删除", await self.bot._delete_data_command(OWNER_QQ, uid, "/confirm-delete", token))
        finally:
            release.set()
            result = await asyncio.wait_for(job, 5)
        self.assertIsNone(result)
        self.assertEqual(self.bot.memory.list_memories(uid), [])

    async def test_failed_role_index_restores_previous_persona(self):
        root = Path(__file__).resolve().parents[1]
        original_persona = self.bot.persona_path.read_bytes()
        original_sync = self.bot.knowledge.sync
        self.bot.knowledge.sync = AsyncMock(side_effect=RuntimeError("index failed"))
        with self.assertRaises(RuntimeError):
            await self.bot._run_pack_command(f"switch {root / 'personas' / 'takanashi_rikka'}")
        self.assertEqual(self.bot.persona_path.read_bytes(), original_persona)
        self.bot.knowledge.sync = original_sync
        state = self.bot.state_user_id(OWNER_QQ)
        response = await self.bot._run_pack_command(f"switch {root / 'personas' / 'takanashi_rikka'}")
        self.assertIn("沿用原有共享记录", response)
        self.assertEqual(self.bot.state_user_id(OWNER_QQ), state)
        self.bot.config.memory.persona_scope = "isolated"
        self.assertNotEqual(self.bot.state_user_id(OWNER_QQ), state)


class TransportTest(unittest.IsolatedAsyncioTestCase):
    async def test_reports_matching_socket_host_and_dynamic_port(self):
        work = fresh_dir("runtime_status_address")
        status_path = work / "run_status.json"
        bot = QQBotServer(
            write_config(work, onebot={"host": "localhost", "port": 0}),
            write_persona(work),
            llm_factory=lambda *_: Mock(close=AsyncMock()),
            on_status=lambda host, port, connected: write_status(
                status_path, host=host, port=port, onebot_connected=connected,
            ),
        )
        task = asyncio.create_task(bot.serve_forever())
        try:
            await asyncio.wait_for(bot.started.wait(), 10)
            status = read_status(status_path, expected_host="localhost")
            self.assertIsNotNone(status)
            self.assertIn(status.host, {"127.0.0.1", "::1"})
            self.assertEqual(status.port, bot.listen_port)
            self.assertFalse(status.onebot_connected)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                bot.close()

    async def test_late_ack_cannot_consume_next_action(self):
        config = OneBotConfig(owner_qq=[OWNER_QQ], action_timeout_seconds=0.01)
        transport = OneBotTransport(lambda: config, Mock())
        ws = Mock(send=AsyncMock())
        transport._active = ws
        with self.assertRaises(OneBotDeliveryUnknown):
            await transport.call_action("send_private_msg", {})
        expired = json.loads(ws.send.await_args.args[0])["echo"]
        config.action_timeout_seconds = 2
        next_action = asyncio.create_task(transport.call_action("send_private_msg", {}))
        await asyncio.sleep(0)
        current = json.loads(ws.send.await_args.args[0])["echo"]
        transport.handle_frame(ws, json.dumps({"echo": expired, "status": "ok"}))
        self.assertFalse(next_action.done())
        transport.handle_frame(ws, json.dumps({"echo": current, "status": "ok"}))
        self.assertEqual((await next_action)["echo"], current)
