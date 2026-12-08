from __future__ import annotations

import asyncio
import os
import sqlite3
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from websockets.exceptions import InvalidStatus

from bot.onebot import QQBotServer

from tests.support import (
    EMBED_MODEL,
    OWNER_QQ,
    FakeNapCat,
    connect_napcat,
    fresh_dir,
    make_png,
    ollama_ready,
    write_config,
    write_persona,
)

# 公网上长期稳定的 PNG 图片，用于测试真实的图片下载与识图流程
PUBLIC_IMAGE_URL = "https://www.python.org/static/community_logos/python-logo-master-v3-TM.png"


def setUpModule() -> None:
    if os.environ.get("PENGUIN_TEST_OLLAMA") != "1":
        raise unittest.SkipTest("真实模型集成测试：设置 PENGUIN_TEST_OLLAMA=1 后运行")
    ollama_ready()


class ServerTestCase(unittest.IsolatedAsyncioTestCase):
    """启动真实的机器人服务，连接本机 Ollama 模型，用真实 WebSocket 客户端扮演 NapCatQQ。"""

    overrides: dict[str, dict[str, Any]] = {}

    async def asyncSetUp(self) -> None:
        self.dir = fresh_dir(f"server_{type(self).__name__}_{self._testMethodName}")
        self.prepare_dir(self.dir)
        self.config_path = write_config(self.dir, **self.overrides)
        self.server = QQBotServer(self.config_path, write_persona(self.dir))
        self.server_task = asyncio.create_task(self.server.serve_forever())
        async with asyncio.timeout(300):
            await self.server.started.wait()
        assert self.server.listen_port is not None
        self.napcat = FakeNapCat(await connect_napcat(self.server.listen_port))
        # 等待服务端登记这条连接
        async with asyncio.timeout(10):
            while not self.server.is_connected():
                await asyncio.sleep(0.05)

    async def asyncTearDown(self) -> None:
        if not self.server_task.done():
            await self.napcat.close()
            self.server_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await self.server_task
        self.server.close()

    def prepare_dir(self, directory: Path) -> None:
        return

    def db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.dir / "bot.db")
        conn.row_factory = sqlite3.Row
        return conn

    def messages(self) -> list[tuple[str, str]]:
        conn = self.db()
        try:
            return [(r["role"], r["content"]) for r in conn.execute("SELECT role, content FROM messages ORDER BY id")]
        finally:
            conn.close()


class ConnectionTest(ServerTestCase):
    async def test_rejects_wrong_token_and_path(self) -> None:
        port = self.server.listen_port
        assert port is not None
        with self.assertRaises(InvalidStatus) as ctx:
            await connect_napcat(port, token="wrong")
        self.assertEqual(ctx.exception.response.status_code, 401)
        with self.assertRaises(InvalidStatus) as ctx:
            await connect_napcat(port, path="/other")
        self.assertEqual(ctx.exception.response.status_code, 404)

    async def test_ignores_non_whitelisted_user(self) -> None:
        await self.napcat.send_text("你好", user_id=99999)
        await self.napcat.send_text("/使用菜单")
        menu = await self.napcat.next_text()
        self.assertIn("使用菜单", menu)
        self.assertTrue(self.napcat.sent.empty())
        self.assertEqual(self.messages(), [])

    async def test_failed_send_action_leaves_server_running(self) -> None:
        self.napcat.fail_actions = True
        await self.napcat.send_text("/使用菜单")
        await self.napcat.next_text(timeout=10)
        self.napcat.fail_actions = False
        await self.napcat.send_text("/使用菜单")
        self.assertIn("使用菜单", await self.napcat.next_text(timeout=10))
        self.assertFalse(self.server_task.done())


class ChatFlowTest(ServerTestCase):
    async def test_debounced_messages_produce_one_reply(self) -> None:
        await self.napcat.send_text("今天加班到十点")
        await self.napcat.send_text("累死了")
        reply_parts = [await self.napcat.next_text()]
        # 回复可能被拆成多条发送；等发送全部结束
        await asyncio.sleep(2)
        while not self.napcat.sent.empty():
            reply_parts.append(await self.napcat.next_text())

        msgs = self.messages()
        self.assertEqual(msgs[0], ("user", "今天加班到十点\n累死了"))
        self.assertEqual([role for role, _ in msgs], ["user", "assistant"])
        reply = msgs[1][1]
        self.assertEqual("\n".join(reply_parts), "\n".join(line.strip() for line in reply.split("\n") if line.strip()))
        self.assertNotIn("<s", reply)
        self.assertNotIn("<context>", reply)
        self.assertNotIn("[sticker", reply)

        conn = self.db()
        try:
            row = conn.execute("SELECT emotion_label FROM bot_state WHERE user_id = ?", (str(OWNER_QQ),)).fetchone()
        finally:
            conn.close()
        self.assertIsNotNone(row)

    async def test_reset_discards_pending_and_hides_history(self) -> None:
        await self.napcat.send_text("这条消息会被清空")
        await self.napcat.send_text("/清空对话")
        self.assertIn("已清空 0 条", await self.napcat.next_text())
        await asyncio.sleep(1)
        self.assertTrue(self.napcat.sent.empty())
        self.assertEqual(self.messages(), [])

    async def test_unknown_command_is_chat(self) -> None:
        await self.napcat.send_text("/摸鱼 好无聊")
        await self.napcat.next_text()
        self.assertEqual(self.messages()[0], ("user", "/摸鱼 好无聊"))

    async def test_commands(self) -> None:
        await self.napcat.send_text("/记住 我养了一只叫团团的橘猫")
        self.assertIn("已手动记住", await self.napcat.next_text())
        await self.napcat.send_text("/记忆")
        self.assertIn("团团", await self.napcat.next_text())

        future = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d %H:%M")
        await self.napcat.send_text(f"/提醒 {future} 去医院看牙")
        self.assertIn("已记下提醒", await self.napcat.next_text())
        await self.napcat.send_text("/提醒 2020-01-01 09:00 过去的事")
        self.assertIn("已经过去", await self.napcat.next_text())
        await self.napcat.send_text("/提醒 2026-13-45 09:00 无效日期")
        self.assertIn("不是有效的日期时间", await self.napcat.next_text())
        await self.napcat.send_text("/提醒列表")
        self.assertIn("去医院看牙", await self.napcat.next_text())

        await self.napcat.send_text("/状态")
        self.assertIn("当前状态", await self.napcat.next_text())
        await self.napcat.send_text("/成长")
        self.assertIn("成长档案", await self.napcat.next_text())
        await self.napcat.send_text("/忘记 abc")
        self.assertIn("用法", await self.napcat.next_text())


class ReloadTest(ServerTestCase):
    async def test_reload_applies_persona_and_rejects_listener_change(self) -> None:
        persona_path = self.dir / "persona.yaml"
        persona_path.write_text(
            persona_path.read_text(encoding="utf-8").replace('name: "大肥鱼"', 'name: "小肥鱼"'),
            encoding="utf-8",
        )
        await self.napcat.send_text("/重载")
        self.assertIn("小肥鱼", await self.napcat.next_text())

        self.config_path.write_text(
            self.config_path.read_text(encoding="utf-8").replace("test-token", "new-token"), encoding="utf-8"
        )
        await self.napcat.send_text("/重载")
        self.assertIn("需要重启", await self.napcat.next_text())


class BackgroundJobsTest(ServerTestCase):
    overrides = {
        "memory": {"db_path": "bot.db", "summarize_every_n_messages": 4},
        "growth": {"reflect_every_n_messages": 4},
    }

    async def test_summarization_and_reflection_run_after_chat(self) -> None:
        for text in ("我叫小王，住在杭州", "我最喜欢喝冰美式，每天早上一杯"):
            await self.napcat.send_text(text)
            await self.napcat.next_text()
            await asyncio.sleep(3)
            while not self.napcat.sent.empty():
                await self.napcat.next_text()

        conn = self.db()
        try:
            async with asyncio.timeout(300):
                while True:
                    if self.server_task.done():
                        # 后台任务出错导致服务终止：直接抛出服务端的异常
                        self.server_task.result()
                    pending = conn.execute("SELECT COUNT(*) FROM messages WHERE summarized = 0").fetchone()[0]
                    reflected = conn.execute("SELECT COUNT(*) FROM reflections").fetchone()[0]
                    if pending == 0 and reflected == 1:
                        break
                    await asyncio.sleep(1)
            memories = [r["content"] for r in conn.execute("SELECT content FROM memories")]
        finally:
            conn.close()
        self.assertTrue(memories, "记忆整理后应至少提取出一条长期记忆")


class SemanticSearchTest(ServerTestCase):
    overrides = {"embedding": {"enabled": True, "model": EMBED_MODEL}}

    def prepare_dir(self, directory: Path) -> None:
        kb_dir = directory / "knowledge"
        kb_dir.mkdir()
        (kb_dir / "pet.md").write_text("我家橘猫叫团团，每天早上七点准时要猫粮。", encoding="utf-8")
        (kb_dir / "dev.txt").write_text("本项目使用 Python 和 SQLite 搭建个人机器人。", encoding="utf-8")

    async def test_knowledge_and_memory_use_real_embeddings(self) -> None:
        await self.napcat.send_text("/知识库 搜索 宠物一般几点吃饭")
        result = await self.napcat.next_text()
        self.assertIn("pet.md", result.split("\n")[1])

        await self.napcat.send_text("/记住 我在学弹吉他")
        await self.napcat.next_text()
        await self.napcat.send_text("/记忆")
        self.assertIn("·向量", await self.napcat.next_text())

        hits = self.server.memory.get_relevant_memories(
            str(OWNER_QQ), "乐器", 1, await self.server.embedding.embed_text("乐器")  # type: ignore[union-attr]
        )
        self.assertEqual(hits[0].content, "我在学弹吉他")


class VisionTest(ServerTestCase):
    overrides = {"vision": {"enabled": True, "mode": "caption"}}

    async def test_caption_mode_describes_image_and_steal(self) -> None:
        await self.napcat.send_private([
            {"type": "text", "data": {"text": "看看这个"}},
            {"type": "image", "data": {"url": PUBLIC_IMAGE_URL, "summary": ""}},
        ])
        await self.napcat.next_text()
        user_text = self.messages()[0][1]
        self.assertTrue(user_text.startswith("看看这个[图片]\n[图片内容："), user_text)

        await asyncio.sleep(3)
        while not self.napcat.sent.empty():
            await self.napcat.next_text()
        await self.napcat.send_text("/偷图 蛇")
        self.assertIn("收藏成功", await self.napcat.next_text())
        self.assertEqual(len(list((self.dir / "stickers").glob("蛇_*.png"))), 1)


class ProactiveFlowTest(ServerTestCase):
    overrides = {"proactive": {"enabled": True, "quiet_hours_start": 0, "quiet_hours_end": 0}}

    async def test_greeting_then_reminders_with_real_model(self) -> None:
        uid = str(OWNER_QQ)
        now = datetime.now()
        store = self.server.memory
        mid = store.add_message(uid, "user", "我先睡了")
        with store.conn:
            store.conn.execute(
                "UPDATE messages SET created_at = ? WHERE id = ?",
                ((now - timedelta(hours=20)).isoformat(timespec="seconds"), mid),
            )

        # 1. 沉默 20 小时：真实模型决定问候或回复 SKIP，两种结果都会阻止下一轮立即再次调用模型
        stats = await self.server.proactive.tick_once(now, self.server)
        conn = self.db()
        try:
            skip_until = conn.execute("SELECT value FROM meta WHERE key = ?", (f"proactive_skip_until:{uid}",)).fetchone()
        finally:
            conn.close()
        if stats["greetings_sent"] == 1:
            await self.napcat.next_text()
            self.assertEqual(self.messages()[-1][0], "assistant")
        else:
            self.assertIsNotNone(skip_until)
        self.assertFalse(self.server.proactive.greeting_due(uid, now))
        await asyncio.sleep(3)
        while not self.napcat.sent.empty():
            await self.napcat.next_text()

        # 2. 一条刚到期的提醒和一条错过很久的提醒
        with store.conn:
            store.conn.executemany(
                "INSERT INTO reminders (user_id, remind_at, content, created_at) VALUES (?, ?, ?, ?)",
                [
                    (uid, now.isoformat(timespec="minutes"), "喝水", now.isoformat(timespec="seconds")),
                    (uid, (now - timedelta(days=1)).isoformat(timespec="minutes"), "交周报", now.isoformat(timespec="seconds")),
                ],
            )
        stats = await self.server.proactive.tick_once(now, self.server)
        self.assertEqual((stats["missed_notified"], stats["reminders_sent"]), (1, 1))
        self.assertIn("交周报", await self.napcat.next_text())

        conn = self.db()
        try:
            statuses = dict(conn.execute("SELECT content, status FROM reminders").fetchall())
        finally:
            conn.close()
        self.assertEqual(statuses, {"喝水": "sent", "交周报": "expired"})


if __name__ == "__main__":
    unittest.main()
