from __future__ import annotations

import asyncio
import re
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock

from bot.memory import scoped_user_id
from bot.onebot import QQBotServer, normalize_command
from bot.schemas import LifePlan, LifePlanItem, LifeSummary, MemoryOps
from tests.support import write_config


QQ, OTHER_QQ = 101, 202
PLAN = LifePlan(items=[LifePlanItem(title="读书", start="13:00", end="14:00")])


class DeletionWorkflowTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        work = Path(self.enterContext(TemporaryDirectory()))
        persona = work / "persona.yaml"
        persona.write_text("name: 测试角色\n", encoding="utf-8")
        self.now = datetime(2024, 12, 2, 12)
        self.llm = Mock(plan_day=AsyncMock(return_value=PLAN))
        self.bot = QQBotServer(
            write_config(
                work, onebot={"owner_qq": [QQ, OTHER_QQ]}, life={"enabled": False},
                personality={"enabled": False, "daily_reversion": 0}, emotion={"enabled": False},
            ),
            persona, now_fn=lambda: self.now, llm_factory=lambda *_: self.llm,
        )
        self.addCleanup(self.bot.close)
        self.mem = self.bot.memory
        self.life = self.bot.life
        self.personality = self.bot.personality.store
        self.role = self.life.persona_id
        self.uid = self.bot.state_user_id(QQ)

    async def command(self, text, qq=QQ):
        return await self.bot._run_command(qq, self.bot.state_user_id(qq), *normalize_command(text))

    async def preview(self, kind, qq=QQ):
        text = await self.command("/删除数据 " + kind, qq)
        match = re.search(r"/确认删除 ([a-f0-9]{8})\b", text)
        self.assertIsNotNone(match, text)
        return text, match[0]

    async def test_wish_only_with_life_disabled(self):
        self.life.add_wish("手动愿望", self.now)
        self.life.store.add_wish("another", "另一个角色", self.now)
        text, confirm = await self.preview("历史")
        for expected in [f"QQ {QQ}", self.role, "所有 QQ", "愿望（含手动添加） 1 条"]:
            self.assertIn(expected, text)
        self.assertIn("无效", await self.command(confirm, OTHER_QQ))
        self.assertEqual(len(self.life.open_wishes()), 1)
        self.assertIn("愿望（含手动添加） 1 条", await self.command(confirm))
        self.assertFalse(self.life.open_wishes())
        self.assertEqual(len(self.life.store.list_wishes("another")), 1)
        self.assertIn("无效", await self.command(confirm))
        self.assertIn("没有可删除", await self.command("/删除数据 历史"))

    async def test_history_then_all_with_other_qq_modes_and_disabled_domains(self):
        self.bot.config.memory.persona_scope = "isolated"
        uid = self.bot.state_user_id(QQ)
        other_uid = self.bot.state_user_id(OTHER_QQ)
        shared_uid = scoped_user_id(QQ, None)
        for key in (uid, other_uid, shared_uid):
            self.mem.add_message(key, "user", key)
            self.mem.add_memory(key, "fact", "profile", 3)
            self.personality.set_relationship(self.role, key, 50, "怒气", self.now)
        self.personality.set_relationship("another", uid, 50, "保留", self.now)
        self.personality.set_score(self.role, "temper", 70, self.now)
        day = self.life.claim_plan(self.now)
        self.assertTrue(self.life.finish_plan(self.role, day.day, PLAN, self.now))
        self.personality.log(self.role, day.day, "temper", 1, "变化", self.now)
        self.life.store.add_life_memory(self.role, "生活记忆", 4, self.now)
        self.life.store.insert_summary(self.role, day.day, "日记", [], [], [], self.now)
        self.life.add_wish("愿望", self.now)
        self.mem.add_reminder(str(QQ), self.now + timedelta(days=1), "提醒")
        self.bot.growth.add_persona_rule(uid, "成长规则")

        text, confirm = await self.preview("chat")
        self.assertIn("隔离模式", text)
        self.assertIn("当前记录模式的关系（怒气） 1 条", text)
        _, competing = await self.preview("历史", OTHER_QQ)
        self.assertIn("已删除", await self.command(confirm))
        self.assertIn("重新预览", await self.command(competing, OTHER_QQ))
        self.assertFalse(self.mem.get_recent_messages(uid, 10))
        self.assertEqual(len(self.mem.list_memories(uid)), 1)
        self.assertFalse(self.life.life_memories())
        self.assertFalse(self.life.open_wishes())
        self.assertIsNone(self.life.store.get_summary(self.role, day.day))
        self.assertIsNone(self.personality.get_relationship(self.role, uid))
        for key in (other_uid, shared_uid):
            self.assertIsNotNone(self.personality.get_relationship(self.role, key))
        self.assertEqual([x.title for x in self.life.summary_items(day.day)], ["读书"])
        self.assertEqual(self.personality.get_scores(self.role), {"temper": 70})
        self.assertEqual(len(self.personality.recent_log(self.role)), 1)

        text, confirm = await self.preview("all")
        for expected in ["所有记录模式的关系（怒气） 2 条", "人格变化日志 1 条", "计划事项 1 条", "生活日 1 条"]:
            self.assertIn(expected, text)
        self.assertIn("已删除", await self.command(confirm))
        self.assertFalse(self.mem.list_memories(uid))
        self.assertIsNone(self.life.store.get_day(self.role, day.day))
        self.assertFalse(self.life.summary_items(day.day))
        self.assertFalse(self.personality.get_scores(self.role))
        self.assertFalse(self.personality.recent_log(self.role))
        for key in (other_uid, shared_uid):
            self.assertIsNone(self.personality.get_relationship(self.role, key))
            self.assertEqual(len(self.mem.list_memories(key)), 1)
            self.assertEqual(len(self.mem.get_recent_messages(key, 10)), 1)
        self.assertIsNotNone(self.personality.get_relationship("another", uid))
        self.assertEqual(len(self.mem.list_pending_reminders(str(QQ))), 1)
        self.assertEqual(len(self.bot.growth.list_persona_rules(uid)), 1)

    async def test_memory_only_retains_new_facts_chat_and_role_data(self):
        self.mem.add_message(self.uid, "user", "仍存在的来源")
        old = self.mem.add_memory(self.uid, "旧记忆", "profile", 3)
        pruned = self.mem.add_memory(self.uid, "整理掉的记忆", "profile", 3)
        _, confirm = await self.preview("memory")
        # Pruning a row and re-indexing another don't edit the remaining fact.
        with self.mem.conn:
            self.mem.conn.execute("DELETE FROM memories WHERE id = ?", (pruned,))
            self.mem.conn.execute("UPDATE memories SET embedding = ? WHERE id = ?", (b"index", old))
        self.mem.add_memory(self.uid, "新记忆", "profile", 3)
        self.life.add_wish("新愿望", self.now)
        generation = self.mem.get_life_generation(self.role)
        self.assertIn("1 条长期记忆", await self.command(confirm))
        self.assertEqual([m.content for m in self.mem.list_memories(self.uid)], ["新记忆"])
        self.assertEqual(len(self.mem.get_recent_messages(self.uid, 10)), 1)
        self.assertEqual(len(self.life.open_wishes()), 1)
        self.assertEqual(self.mem.get_life_generation(self.role), generation)

    async def test_changed_role_rows_require_new_preview_without_partial_deletion(self):
        self.mem.add_message(self.uid, "user", "预览时的对话")
        self.life.add_wish("原有愿望", self.now)
        self.personality.set_score(self.role, "temper", 50, self.now)
        _, confirm = await self.preview("全部")
        self.life.add_wish("新增愿望", self.now)
        self.assertIn("重新预览", await self.command(confirm))
        _, confirm = await self.preview("全部")
        # Another connection: same primary key, same row count and timestamp.
        with closing(sqlite3.connect(self.bot.config.memory.db_path)) as writer, writer:
            writer.execute("UPDATE personality_scores SET value = 60 WHERE persona_id = ?", (self.role,))
        self.assertIn("重新预览", await self.command(confirm))
        self.assertEqual(self.personality.get_scores(self.role), {"temper": 60})
        self.assertEqual(len(self.life.open_wishes()), 2)
        self.assertEqual(len(self.mem.get_recent_messages(self.uid, 10)), 1)
        self.assertEqual(self.mem.get_generation(self.uid), 0)
        self.assertEqual(self.mem.get_life_generation(self.role), 0)
        self.assertIn("无效", await self.command(confirm))
        _, confirm = await self.preview("全部")
        self.mem.add_message(self.uid, "user", "预览后新对话")
        self.assertIn("已删除", await self.command(confirm))
        self.assertEqual([m.content for m in self.mem.get_recent_messages(self.uid, 10)], ["预览后新对话"])

    async def test_edited_memory_with_same_id_and_timestamp_survives_confirmation(self):
        mid = self.mem.add_memory(self.uid, "旧内容", "other", 3)
        self.life.add_wish("不能部分删除", self.now)
        _, confirm = await self.preview("全部")
        with self.mem.conn:
            self.mem.apply_memory_ops(self.uid, MemoryOps.model_validate({
                "add": [], "delete": [], "reminders": [],
                "update": [{"id": mid, "content": "新内容", "category": "other", "importance": 3}],
            }), None)
        self.assertIn("重新预览", await self.command(confirm))
        self.assertEqual([m.content for m in self.mem.list_memories(self.uid)], ["新内容"])
        self.assertEqual(len(self.life.open_wishes()), 1)

    async def test_late_sql_error_rolls_back_every_domain_and_token_can_retry(self):
        self.mem.add_message(self.uid, "user", "聊天")
        self.mem.add_memory(self.uid, "长期记忆", "profile", 3)
        self.mem.reset_context(self.uid)
        self.life.add_wish("愿望", self.now)
        self.personality.set_score(self.role, "temper", 66, self.now)
        self.personality.set_relationship(self.role, self.uid, 50, "晚失败", self.now)
        _, confirm = await self.preview("全部")
        # The relationship is deleted after the QQ, life and score rows.
        self.mem.conn.execute("CREATE TRIGGER reject_rel BEFORE DELETE ON personality_relationships "
                              "BEGIN SELECT RAISE(ABORT, 'injected'); END")
        before = list(self.mem.conn.iterdump())
        with self.assertLogs("bot.onebot", level="ERROR"):
            self.assertIn("原确认码重试", await self.command(confirm))
        self.assertEqual(list(self.mem.conn.iterdump()), before)
        self.mem.conn.execute("DROP TRIGGER reject_rel")
        text = await self.command(confirm)
        self.assertIn("已删除", text)
        self.assertIn("人格属性 1 条", text)
        self.assertIsNone(self.personality.get_relationship(self.role, self.uid))
        self.assertEqual(self.mem.get_generation(self.uid), 1)
        self.assertEqual(self.mem.get_life_generation(self.role), 1)
        self.assertIn("无效", await self.command(confirm))

    async def interrupt_model(self, operation, kind, *, queue_duplicate=False):
        """Commit a deletion only after the real workflow reaches its model await."""
        entered, release = asyncio.Event(), asyncio.Event()
        model = self.llm.plan_day if operation == "plan" else self.llm.summarize_day
        job = self.bot._run_life_plan if operation == "plan" else self.bot._run_life_summary
        result = model.return_value

        async def paused(*_):
            entered.set()
            await release.wait()
            return result

        model.side_effect = paused
        tasks = [asyncio.create_task(job(self.now))]
        try:
            await asyncio.wait_for(entered.wait(), 3)
            if queue_duplicate:
                # This old tick must not re-create the day after the first task unlocks.
                tasks.append(asyncio.create_task(job(self.now)))
                await asyncio.sleep(0)
            _, confirm = await self.preview(kind, OTHER_QQ)
            self.assertIn("已删除", await self.command(confirm, OTHER_QQ))
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), 3)
            model.side_effect = None

    async def test_inflight_and_queued_plan_cannot_recreate_deleted_day(self):
        self.bot.config.life.enabled = True
        self.life.add_wish("旧愿望", self.now)
        await self.interrupt_model("plan", "全部", queue_duplicate=True)
        self.llm.plan_day.assert_awaited_once()
        day = self.life.resolve_day(self.now)
        self.assertIsNone(self.life.store.get_day(self.role, day))
        self.assertFalse(self.life.summary_items(day))
        await self.bot._run_life_plan(self.now)
        self.assertEqual([x.title for x in self.life.summary_items(day)], ["读书"])

    async def test_history_releases_plan_even_if_other_day_fields_changed(self):
        self.bot.config.life.enabled = True
        day = self.life.ensure_day(self.now)
        self.life.store.update_day(self.role, day.day, plan_attempts=2)
        self.life.add_wish("旧愿望", self.now)
        entered, release = asyncio.Event(), asyncio.Event()

        async def paused(*_):
            entered.set()
            await release.wait()
            return None  # The discarded last attempt must not trigger the fallback plan.

        self.llm.plan_day.side_effect = paused
        job = asyncio.create_task(self.bot._run_life_plan(self.now))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            self.now += timedelta(minutes=1)
            self.life.store.update_day(self.role, day.day, sleep_decided=True)
            _, confirm = await self.preview("历史")
            self.assertIn("已删除", await self.command(confirm))
        finally:
            release.set()
            await asyncio.wait_for(job, 3)
        current = self.life.store.get_day(self.role, day.day)
        self.assertEqual((current.status, current.plan_attempts, current.sleep_decided), ("pending", 2, True))
        self.assertFalse(self.life.summary_items(day.day))

    async def test_inflight_summary_discards_all_derivatives_and_releases_history_claim(self):
        self.bot.config.life.enabled = self.bot.config.personality.enabled = True
        await self.bot._run_life_plan(self.now)
        day = self.life.store.get_day(self.role, self.life.resolve_day(self.now))
        self.life.store.update_day(self.role, day.day, summary_attempts=2)
        self.now = day.sleep_at + timedelta(minutes=self.bot.config.life.summary_delay_minutes + 1)
        self.life.add_wish("旧愿望", self.now)
        self.llm.summarize_day = AsyncMock(return_value=LifeSummary.model_validate({
            "diary": "过期总结", "wishes": ["过期愿望"], "self_memories": ["过期记忆"],
            "personality_deltas": [{"axis": "temper", "delta": 2, "reason": "过期人格变化"}],
        }))
        await self.interrupt_model("summary", "历史")
        self.assertIsNone(self.life.store.get_summary(self.role, day.day))
        self.assertFalse(self.life.open_wishes())
        self.assertFalse(self.life.life_memories())
        self.assertFalse(self.personality.recent_log(self.role))
        current = self.life.store.get_day(self.role, day.day)
        self.assertEqual((current.status, current.summary_attempts), ("planned", 2))
        self.assertEqual([x.title for x in self.life.summary_items(day.day)], ["读书"])
        self.llm.summarize_day.return_value = LifeSummary(diary="新总结")
        await self.bot._run_life_summary(self.now)
        self.assertEqual(self.life.store.get_summary(self.role, day.day)["diary"], "新总结")
