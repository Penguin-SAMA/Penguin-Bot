import json
import unittest
from datetime import datetime
from types import SimpleNamespace

from pydantic import ValidationError

from bot.config import OptimizationConfig
from bot.context_budget import plan_context
from bot.knowledge import KnowledgeChunk
from bot.memory import ChatMessage, MemoryItem
from bot.model_usage import measured_request


NOW = datetime(2026, 12, 2)


def history(*texts):
    return [ChatMessage(i, "demo", "user" if i % 2 == 0 else "assistant", text, NOW, False)
            for i, text in enumerate(texts)]


def memory(i, text):
    return MemoryItem(i, "demo", "other", text, 3, NOW, NOW, None)


class BudgetTest(unittest.TestCase):
    def test_validate_extended_budget(self):
        with self.assertRaises(ValidationError):
            OptimizationConfig(context_budget_tokens=1500, context_extended_budget_tokens=1000)

    def test_exact_duplicates_dropped_across_blocks(self):
        msgs = history("今天的约定是下午三点开会。", "收到。", "把安排再说一遍")
        repeated = msgs[0].content
        result = plan_context(
            static_system="persona", history=msgs, memories=[memory(1, repeated), memory(2, "地点在三号楼。")],
            kb_chunks=[KnowledgeChunk(1, "meeting.md", 0, "地点在三号楼。", 0.9)],
            budget=2000, extended_budget=4000, protected_turns=3,
        )
        self.assertEqual(result.history, msgs)
        self.assertEqual(result.memories, [])
        self.assertEqual([k.file_path for k in result.kb_chunks], ["meeting.md"])

    def test_follow_up_can_keep_more_whole_turns(self):
        texts = ["日" * 280 + str(i) for i in range(10)]
        opts = dict(static_system="persona", memories=[], kb_chunks=[], budget=800, extended_budget=2200, protected_turns=1)
        normal = plan_context(history=history(*texts, "提供一个新话题"), **opts)
        follow = plan_context(history=history(*texts, "继续刚才的第二个方案"), **opts)
        self.assertGreater(len(follow.history), len(normal.history))
        self.assertEqual(follow.history[0].role, "user")
        self.assertEqual(follow.history[-1].content, "继续刚才的第二个方案")

    def test_protected_turn_can_exceed_soft_budget(self):
        msgs = history("旧话题", "旧答", "最近细节 " * 300, "最近答 " * 300, "新消息 " * 300)
        result = plan_context(static_system="角色规则" * 500, history=msgs, memories=[], kb_chunks=[],
                              budget=500, extended_budget=1000, protected_turns=1)
        self.assertEqual(result.history, msgs[-3:])
        self.assertGreater(result.estimated_tokens["history"], 500)

    def test_protected_evidence_outlives_soft_limit(self):
        msgs = history("新消息 " * 300)
        core = memory(1, "核心偏好")
        top = KnowledgeChunk(1, "first.md", 0, "首条知识", 0.9)
        result = plan_context(
            static_system="角色规则" * 500, history=msgs, memories=[core, memory(2, "次选记忆")],
            kb_chunks=[top, KnowledgeChunk(2, "second.md", 0, "次选知识", 0.7)],
            budget=500, extended_budget=1000, protected_turns=3, protected_memories=1,
        )
        self.assertEqual(result.memories, [core])
        self.assertEqual(result.kb_chunks, [top])


class UsageTest(unittest.IsolatedAsyncioTestCase):
    async def test_openai_usage_without_logging_content(self):
        async def create(**kwargs):
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40,
                                      prompt_tokens_details=SimpleNamespace(cached_tokens=25),
                                      completion_tokens_details=SimpleNamespace(reasoning_tokens=10)),
                choices=[SimpleNamespace(finish_reason="stop")],
            )
        with self.assertLogs("bot.model_usage") as logs:
            await measured_request("chat", create, "https://key:secret@example.com/v1?token=private",
                                   model="test-model", messages=["private content"])
        entry = json.loads(logs.records[0].getMessage().split(" ", 1)[1])
        self.assertEqual((entry["input_tokens"], entry["uncached_input_tokens"], entry["reasoning_tokens"]), (100, 75, 10))
        self.assertEqual(entry["provider"], "example.com")
        self.assertNotIn("private", logs.output[0])
        self.assertNotIn("secret", logs.output[0])

    async def test_compatible_provider_and_absent_usage(self):
        async def create(**kwargs):
            return SimpleNamespace(usage=kwargs["usage"])
        with self.assertLogs("bot.model_usage") as logs:
            await measured_request("reflection", create, "http://localhost:11434/v1", model="test",
                                   usage={"prompt_tokens": 15, "prompt_cache_hit_tokens": 10, "prompt_cache_miss_tokens": 5})
            await measured_request("embedding_remote", create, "http://localhost:11434/v1", model="test", usage=None)
        first, second = [json.loads(r.getMessage().split(" ", 1)[1]) for r in logs.records]
        self.assertEqual(first["cached_input_tokens"], 10)
        self.assertIsNone(second["input_tokens"])

    async def test_failed_calls_log_only_error_class(self):
        async def create(**kwargs):
            raise RuntimeError("private request body")
        with self.assertLogs("bot.model_usage") as logs, self.assertRaises(RuntimeError):
            await measured_request("image_caption", create, "https://example.com/v1", model="test")
        self.assertIn("RuntimeError", logs.output[0])
        self.assertNotIn("private request body", logs.output[0])

    async def test_telemetry_error_does_not_replace_response(self):
        class IncompatibleResponse:
            @property
            def usage(self):
                raise ValueError("unreadable metadata")

        response = IncompatibleResponse()

        async def create(**kwargs):
            return response

        with self.assertNoLogs("bot.model_usage"):
            self.assertIs(await measured_request("chat", create, "http://localhost/v1", model="test"), response)
