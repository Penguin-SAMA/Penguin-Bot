import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from bot.onebot import QQBotServer
from bot.schemas import MemoryOps, ReflectionResult
from tests.support import write_config, write_persona


class MemoryJobsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        config = write_config(work, memory={"summary_batch_limit": 2, "summarize_every_n_messages": 3},
                              growth={"reflect_every_n_messages": 81})
        self.model = Mock(
            extract_memories=AsyncMock(return_value=MemoryOps(add=[], update=[], delete=[], reminders=[])),
            run_reflection=AsyncMock(return_value=ReflectionResult(
                traits_add=[], traits_update=[], traits_delete=[], expr_add=[], expr_delete=[],
                memory_delete=[], memory_add=[], summary="完成",
            )),
        )
        self.bot = QQBotServer(config, write_persona(work), llm_factory=lambda *_: self.model)
        self.addCleanup(self.bot.close)

    async def test_threshold_uses_backlog_not_batch_size(self):
        bot = self.bot
        for i in range(81):
            bot.memory.add_message("42", "user", str(i))
        self.assertIsNotNone(await bot.run_memory_summarization("42", force=False))
        self.assertEqual(bot.memory.count_unsummarized_messages("42"), 79)
        self.assertIsNotNone(await bot.run_reflection("42", force=False))
        self.assertEqual(bot.memory.count_messages_after_id("42", bot.growth.get_last_reflected_message_id("42")), 1)
        self.assertIsNone(await bot.run_reflection("42", force=False))
        self.model.run_reflection.assert_awaited_once()

    async def test_reflection_reads_after_extraction_commits(self):
        bot = self.bot
        bot.memory.add_message("42", "user", "我喜欢小提琴")
        started = asyncio.Event()
        release = asyncio.Event()

        async def extract(_prompt):
            started.set()
            await release.wait()
            return MemoryOps.model_validate({"add": [{"content": "音乐偏好：弦乐", "importance": 4, "category": "preference"}],
                                             "update": [], "delete": [], "reminders": []})

        self.model.extract_memories.side_effect = extract
        summary = asyncio.create_task(bot.run_memory_summarization("42", force=True))
        await asyncio.wait_for(started.wait(), 2)
        reflection = asyncio.create_task(bot.run_reflection("42", force=True))
        try:
            await asyncio.sleep(0)
            self.model.run_reflection.assert_not_awaited()
        finally:
            release.set()
            await asyncio.gather(summary, reflection)
        prompt = self.model.run_reflection.await_args.args[0]
        self.assertIn("音乐偏好：弦乐", str(prompt))
        self.assertEqual(bot.memory.count_memories("42"), 1)
