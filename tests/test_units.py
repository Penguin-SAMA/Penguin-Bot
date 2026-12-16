from __future__ import annotations

import asyncio
import json
import shutil
import socketserver
import sqlite3
import threading
import unittest
import zipfile
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from pydantic import ValidationError

from bot.config import AppConfig, EmbeddingConfig, TTSConfig, load_config, load_persona
from bot.embedding import LocalEmbeddingClient, cosine_scores, pack_embedding, unpack_embedding
from bot.growth import GrowthManager, extract_and_strip_persona_tags
from bot.images import DownloadedImage, to_vision_data_url, validate_image_url
from bot.knowledge import KnowledgeBase, split_text_chunks
from bot.memory import ChatMessage, MemoryStore
from bot.onebot import normalize_command, parse_onebot_message, should_skip_rag, split_reply_text
from bot.persona_pack import apply_pack, discover_packs, read_active_pack, validate_pack
from bot.prompt import build_chat_messages, build_dynamic_turn_context, build_static_system_prompt
from bot.proactive import ProactiveScheduler
from bot.schemas import MemoryOps, ReflectionResult
from bot.state import EmotionStateManager
from bot.stickers import StickerManager, extract_and_strip_sticker_tag, parse_sticker_tags_text
from bot.tts import TTSClient, extract_and_strip_voice_tag, prepare_speech_text, user_requested_voice

from tests.support import ROOT, fresh_dir, make_gif, make_png, write_config


def _base_config() -> dict:
    return {
        "onebot": {"owner_qq": [1]},
        "llm": {"api_key": "k", "base_url": "http://x", "model": "m"},
    }


class ConfigTest(unittest.TestCase):
    def test_example_config_is_valid(self) -> None:
        cfg = load_config(ROOT / "config.example.yaml")
        self.assertEqual(cfg.onebot.owner_qq, [123456789])
        self.assertEqual(cfg.memory.db_path, ROOT / "data" / "bot.db")
        self.assertFalse(cfg.vision.enabled)

    def test_persona_loads(self) -> None:
        persona = load_persona(ROOT / "persona.example.yaml")
        self.assertEqual(persona.name, "大肥鱼")
        self.assertGreater(len(persona.examples), 0)

    def test_rejects_unknown_key(self) -> None:
        raw = _base_config()
        raw["memory"] = {"max_long_term_memories": 25}
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw)

    def test_rejects_empty_whitelist(self) -> None:
        raw = _base_config()
        raw["onebot"]["owner_qq"] = []
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw)

    def test_remote_host_requires_token(self) -> None:
        raw = _base_config()
        raw["onebot"]["host"] = "0.0.0.0"
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw)
        raw["onebot"]["access_token"] = "secret"
        AppConfig.model_validate(raw)

    def test_rejects_invalid_vision_mode_and_missing_caption_model(self) -> None:
        raw = _base_config()
        raw["vision"] = {"enabled": True, "mode": "auto"}
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw)
        raw["vision"] = {"enabled": True, "mode": "caption"}
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw)

    def test_relative_paths_resolve_against_config_dir(self) -> None:
        tmp = fresh_dir("config_paths")
        cfg = load_config(write_config(tmp))
        self.assertEqual(cfg.memory.db_path, tmp / "bot.db")
        self.assertEqual(cfg.knowledge.dir, tmp / "knowledge")


class MemoryStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = fresh_dir(f"memory_{self._testMethodName}")
        self.store = MemoryStore(self.tmp / "bot.db")

    def tearDown(self) -> None:
        self.store.close()

    def _ops(self, **kwargs: list) -> MemoryOps:
        return MemoryOps.model_validate({"add": [], "update": [], "delete": [], "reminders": [], **kwargs})

    def test_long_term_memories_are_not_capped(self) -> None:
        ops = self._ops(add=[{"category": "other", "content": f"事实{i}", "importance": 3} for i in range(60)])
        with self.store.conn:
            stats = self.store.apply_memory_ops("u", ops, None)
        self.assertEqual(stats["added"], 60)
        self.assertEqual(len(self.store.list_memories("u")), 60)

    def test_update_delete_and_merge(self) -> None:
        with self.store.conn:
            self.store.apply_memory_ops(
                "u",
                self._ops(add=[
                    {"category": "profile", "content": "住在深圳", "importance": 4},
                    {"category": "preference", "content": "喜欢冰美式", "importance": 3},
                ]),
                None,
            )
        ids = {m.content: m.id for m in self.store.list_memories("u")}
        with self.store.conn:
            stats = self.store.apply_memory_ops(
                "u",
                self._ops(
                    update=[{"id": ids["喜欢冰美式"], "category": "profile", "content": "住在深圳", "importance": 5}],
                    delete=[9999],
                ),
                None,
            )
        self.assertEqual(stats["updated"], 1)
        self.assertEqual(stats["deleted"], 0)
        memories = self.store.list_memories("u")
        self.assertEqual([(m.content, m.importance) for m in memories], [("住在深圳", 5)])

    def test_failed_transaction_rolls_back(self) -> None:
        with self.assertRaises(KeyError):
            with self.store.conn:
                self.store.apply_memory_ops(
                    "u",
                    self._ops(add=[{"category": "other", "content": "甲", "importance": 3}]),
                    {},  # 启用向量但缺少该内容的向量
                )
        self.assertEqual(self.store.list_memories("u"), [])

    def test_reminders_reject_past_time(self) -> None:
        past = (datetime.now() - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
        future = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M")
        with self.store.conn:
            stats = self.store.apply_memory_ops(
                "u",
                self._ops(reminders=[
                    {"remind_at": past, "content": "过去的事"},
                    {"remind_at": future, "content": "明天的事"},
                ]),
                None,
            )
        self.assertEqual(stats["reminders"], 1)
        self.assertEqual([r.content for r in self.store.list_pending_reminders("u")], ["明天的事"])
        with self.assertRaises(ValueError):
            self.store.add_reminder("u", datetime.now() - timedelta(minutes=1), "过去")

    def test_reset_context_keeps_unsummarized_messages(self) -> None:
        self.store.add_message("u", "user", "第一句")
        self.store.add_message("u", "assistant", "回复")
        self.assertEqual(self.store.reset_context("u"), 2)
        self.store.add_message("u", "user", "重置后")
        self.assertEqual([m.content for m in self.store.get_recent_messages("u", 10)], ["重置后"])
        self.assertEqual(self.store.count_unsummarized_messages("u"), 3)

    def test_session_window_split(self) -> None:
        base_old = datetime(2026, 11, 28, 10, 0)
        base_new = datetime(2026, 11, 29, 10, 0)
        for i in range(6):
            mid = self.store.add_message("u", "user", f"旧{i}")
            with self.store.conn:
                self.store.conn.execute(
                    "UPDATE messages SET created_at = ? WHERE id = ?",
                    ((base_old + timedelta(minutes=i)).isoformat(timespec="seconds"), mid),
                )
        for i in range(3):
            mid = self.store.add_message("u", "user", f"新{i}")
            with self.store.conn:
                self.store.conn.execute(
                    "UPDATE messages SET created_at = ? WHERE id = ?",
                    ((base_new + timedelta(minutes=i)).isoformat(timespec="seconds"), mid),
                )
        window = self.store.get_recent_session_messages("u", limit=24, session_gap_hours=4.0)
        self.assertEqual([m.content for m in window], ["旧4", "旧5", "新0", "新1", "新2"])

    def test_vector_and_keyword_scores_share_scale(self) -> None:
        vec_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vec_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.store.add_memory("u", "养了一只橘猫", "other", 3, pack_embedding(vec_a))
        self.store.add_memory("u", "常用 Python 写后端", "other", 3, pack_embedding(vec_b))
        hits = self.store.get_relevant_memories("u", "毛孩子", 1, vec_a)
        self.assertEqual(hits[0].content, "养了一只橘猫")

        keyword_hits = self.store.get_relevant_memories("u", "橘猫最近", 1, None)
        self.assertEqual(keyword_hits[0].content, "养了一只橘猫")

    def test_semantic_search_falls_back_only_for_unusable_rows(self) -> None:
        query = np.array([1.0, 0.0], dtype=np.float32)
        semantic = self.store.add_memory("u", "团团的晚餐时间", "other", 3, pack_embedding(query))
        missing = self.store.add_memory("u", "橘猫", "other", 3)
        wrong_size = self.store.add_memory("u", "橘猫新窝", "other", 3, b"old")
        # A usable vector scores by meaning, even if its text matches exactly.
        self.store.add_memory("u", "橘猫猫粮", "other", 3, pack_embedding(-query))
        hits = self.store.get_relevant_memories("u", "橘猫", 3, query)
        self.assertEqual({m.id for m in hits}, {semantic, missing, wrong_size})


class EmbeddingMathTest(unittest.TestCase):
    def test_pack_roundtrip_and_cosine(self) -> None:
        vec = np.array([0.6, 0.8, 0.0], dtype=np.float32)
        restored = unpack_embedding(pack_embedding(vec))
        scores = cosine_scores(vec, np.stack([restored, np.array([0.0, 0.0, 1.0], dtype=np.float32)]))
        self.assertAlmostEqual(float(scores[0]), 1.0, places=5)
        self.assertAlmostEqual(float(scores[1]), 0.0, places=5)


class KnowledgeTest(unittest.TestCase):
    def test_chunking(self) -> None:
        text = "甲" * 1200
        chunks = split_text_chunks(text, chunk_size=500, overlap=100)
        self.assertEqual([len(c) for c in chunks], [500, 500, 400])

    def test_keyword_sync_search_and_rechunk(self) -> None:
        tmp = fresh_dir("kb_keyword")
        kb_dir = tmp / "knowledge"
        kb_dir.mkdir()
        (kb_dir / "pet.md").write_text("我家橘猫叫团团，每天早上七点准时要猫粮。", encoding="utf-8")
        (kb_dir / "README.txt").write_text("说明文件", encoding="utf-8")
        store = MemoryStore(tmp / "bot.db")
        try:
            cfg = load_config(write_config(tmp)).knowledge
            kb = KnowledgeBase(store.conn, cfg)
            self.assertEqual(asyncio.run(kb.sync(None))["indexed"], 1)
            self.assertEqual(asyncio.run(kb.sync(None))["skipped"], 1)
            hits = kb.search("团团几点吃猫粮", None, top_k=3, min_score=0.3)
            self.assertEqual(hits[0].file_path, "pet.md")

            kb.update_config(cfg.model_copy(update={"chunk_size": 200, "chunk_overlap": 20}))
            self.assertEqual(asyncio.run(kb.sync(None))["indexed"], 1)

            (kb_dir / "pet.md").unlink()
            self.assertEqual(asyncio.run(kb.sync(None))["removed"], 1)
        finally:
            store.close()

    def test_non_utf8_file_fails(self) -> None:
        tmp = fresh_dir("kb_gbk")
        kb_dir = tmp / "knowledge"
        kb_dir.mkdir()
        (kb_dir / "gbk.txt").write_bytes("中文内容".encode("gbk"))
        store = MemoryStore(tmp / "bot.db")
        try:
            kb = KnowledgeBase(store.conn, load_config(write_config(tmp)).knowledge)
            with self.assertRaises(UnicodeDecodeError):
                asyncio.run(kb.sync(None))
        finally:
            store.close()


class EmotionTest(unittest.TestCase):
    def test_compact_marker_variants(self) -> None:
        tmp = fresh_dir("emotion")
        store = MemoryStore(tmp / "bot.db")
        try:
            emo = EmotionStateManager(store.conn, load_config(write_config(tmp)).emotion)
            night = datetime(2026, 11, 29, 2, 0)
            s0 = emo.get_state("u", now=night)
            self.assertLess(s0.energy, 40.0)
            self.assertIn("当前状态", emo.format_status("u", "测试", night))
            self.assertIsNone(store.conn.execute("SELECT mood FROM bot_state WHERE user_id='u'").fetchone())

            self.assertEqual(emo.parse_and_apply_reply("u", "太好了\n<s +10,-2,5|超开心|他今天夸我了>", night), "太好了")
            s1 = emo.get_state("u", now=night)
            self.assertEqual((s1.emotion_label, s1.thought), ("超开心", "他今天夸我了"))

            # 缺少内心独白段、使用全角分隔符都能识别
            self.assertEqual(emo.parse_and_apply_reply("u", "嗯嗯\n<s 3，-1，1｜平静>", night), "嗯嗯")
            self.assertEqual(emo.get_state("u", now=night).emotion_label, "平静")

            # 格式错误的标记也不会发给用户
            self.assertEqual(emo.parse_and_apply_reply("u", "好的<s 3 -1 1 开心>", night), "好的")
        finally:
            store.close()


class StickerTest(unittest.TestCase):
    def test_scan_save_and_pick(self) -> None:
        tmp = fresh_dir("stickers")
        stk_dir = tmp / "stickers"
        stk_dir.mkdir()
        (stk_dir / "开心_摸鱼.png").write_bytes(make_png())
        store = MemoryStore(tmp / "bot.db")
        try:
            mgr = StickerManager(store.conn, load_config(write_config(tmp)).stickers)
            self.assertEqual(mgr.scan_directory()["added"], 1)
            saved = mgr.save_sticker_from_bytes(make_gif(), ["无语", "翻白眼"])
            self.assertTrue(saved.filename.endswith(".gif"))
            with self.assertRaises(Exception):
                mgr.save_sticker_from_bytes(b"not an image", ["坏图"])

            clean, tag = extract_and_strip_sticker_tag("笑死我了 [sticker：开心]")
            self.assertEqual((clean, tag), ("笑死我了", "开心"))
            picked = mgr.pick_by_tag("开心")
            assert picked is not None
            self.assertEqual(picked[0].filename, "开心_摸鱼.png")
            self.assertIsNone(mgr.pick_by_tag("不存在的标签"))
        finally:
            store.close()


class GrowthTest(unittest.TestCase):
    def test_reflection_apply_and_trim(self) -> None:
        tmp = fresh_dir("growth")
        store = MemoryStore(tmp / "bot.db")
        try:
            cfg = load_config(write_config(tmp, growth={"max_traits": 2, "max_expressions": 2})).growth
            growth = GrowthManager(store.conn, cfg)
            result = ReflectionResult.model_validate({
                "traits_add": ["喜欢轻松吐槽", "压力大时多给情绪价值", "第三条"],
                "traits_update": [],
                "traits_delete": [42],
                "expr_add": [
                    {"trigger": "加班", "expression": "先一起吐槽老板", "confidence": 5},
                    {"trigger": "打游戏", "expression": "喊他带飞", "confidence": 4},
                    {"trigger": "低", "expression": "会被裁剪", "confidence": 1},
                ],
                "expr_delete": [],
                "memory_delete": [],
                "memory_add": [],
                "summary": "相处更熟络了。",
            })
            with store.conn:
                stats = growth.apply_reflection("u", result, last_message_id=42)
            self.assertEqual(stats["traits_deleted"], 0)
            self.assertEqual(len(growth.list_traits("u")), 2)
            self.assertEqual([e.expression for e in growth.list_expressions("u")], ["先一起吐槽老板", "喊他带飞"])
            self.assertEqual(growth.get_last_reflected_message_id("u"), 42)
        finally:
            store.close()


class ProactiveTest(unittest.TestCase):
    def test_greeting_conditions_cooldown_and_missed_split(self) -> None:
        tmp = fresh_dir("proactive")
        store = MemoryStore(tmp / "bot.db")
        try:
            cfg = load_config(write_config(tmp, proactive={
                "enabled": True, "max_daily_proactive": 1, "skip_cooldown_minutes": 120, "reminder_grace_minutes": 60,
            })).proactive
            scheduler = ProactiveScheduler(store, cfg)
            uid = "10001"
            day = datetime(2026, 11, 29, 15, 0)

            # 从没聊过天不问候
            self.assertFalse(scheduler.greeting_due(uid, day))
            mid = store.add_message(uid, "user", "晚安")
            with store.conn:
                store.conn.execute(
                    "UPDATE messages SET created_at = ? WHERE id = ?",
                    ((day - timedelta(hours=20)).isoformat(timespec="seconds"), mid),
                )
                store.conn.executemany(
                    "INSERT INTO reminders (user_id, remind_at, content, created_at) VALUES (?, ?, ?, ?)",
                    [
                        (uid, "2026-11-29T15:00", "喝水", "2026-11-28T00:00:00"),
                        (uid, "2026-11-27T09:00", "前天的会", "2026-11-26T00:00:00"),
                        (uid, "2026-11-28T09:00", "昨天的会", "2026-11-26T00:00:00"),
                        (uid, "2026-11-29T18:00", "还没到", "2026-11-26T00:00:00"),
                    ],
                )

            fresh, missed = scheduler.split_due_reminders(day)
            self.assertEqual([r.content for r in fresh], ["喝水"])
            self.assertEqual({k: [r.content for r in v] for k, v in missed.items()}, {uid: ["前天的会", "昨天的会"]})

            self.assertTrue(scheduler.greeting_due(uid, day))
            self.assertFalse(scheduler.greeting_due(uid, datetime(2026, 11, 30, 2, 0)))  # 免打扰时段

            # 模型回复 SKIP 后冷却 120 分钟
            scheduler.record_greeting_skipped(uid, day)
            self.assertFalse(scheduler.greeting_due(uid, day + timedelta(minutes=119)))
            self.assertTrue(scheduler.greeting_due(uid, day + timedelta(minutes=120)))

            # 即使旧配置设为每天 1 条，间隔结束后仍可继续问候
            scheduler.record_greeting_sent(uid, day + timedelta(minutes=120))
            self.assertTrue(scheduler.greeting_due(uid, day + timedelta(hours=5)))
            self.assertTrue(scheduler.greeting_due(uid, datetime(2026, 11, 30, 10, 0)))
        finally:
            store.close()


class PromptTest(unittest.TestCase):
    def _history(self, *pairs: tuple[str, str]) -> list[ChatMessage]:
        now = datetime(2026, 11, 29, 12, 0)
        return [ChatMessage(i, "u", role, text, now, False) for i, (role, text) in enumerate(pairs)]

    def test_cache_layout_puts_context_on_latest_user_message(self) -> None:
        persona = load_persona(ROOT / "persona.example.yaml")
        static = build_static_system_prompt(persona, [], [], True, True, [])
        history = self._history(("user", "早"), ("assistant", "早呀"), ("user", "今天好累"))
        ctx1 = build_dynamic_turn_context([], [], None, None, datetime(2026, 11, 29, 12, 0))
        ctx2 = build_dynamic_turn_context([], [], None, None, datetime(2026, 11, 29, 12, 7))
        m1 = build_chat_messages(static, ctx1, history, [], cache_layout=True)
        m2 = build_chat_messages(static, ctx2, history, [], cache_layout=True)

        self.assertEqual([m["role"] for m in m1], ["system", "user", "assistant", "user"])
        self.assertEqual(m1[:-1], m2[:-1])
        self.assertNotIn("当前时间", m1[0]["content"])
        self.assertTrue(m1[-1]["content"].startswith("<context>"))
        self.assertTrue(m1[-1]["content"].endswith("今天好累"))
        self.assertIn("\n当前时间：2026-11-29 12:00", ctx1)

    def test_images_attach_to_latest_user_message(self) -> None:
        history = self._history(("user", "看图"))
        messages = build_chat_messages("S", "<context></context>", history, ["data:image/png;base64,AAAA"], cache_layout=False)
        self.assertEqual(messages[0]["content"], "S\n\n<context></context>")
        parts = messages[-1]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "看图"})
        self.assertEqual(parts[1]["type"], "image_url")


class ParsingTest(unittest.TestCase):
    def test_commands_and_rag_gate(self) -> None:
        self.assertEqual(normalize_command("/使用菜单"), ("/help", ""))
        self.assertEqual(normalize_command("/提醒 2026-12-01 09:00 看牙"), ("/remind", "2026-12-01 09:00 看牙"))
        self.assertTrue(should_skip_rag("哈哈"))
        self.assertTrue(should_skip_rag("早安！"))
        self.assertFalse(should_skip_rag("帮我查一下猫粮笔记"))
        self.assertFalse(should_skip_rag("在干嘛？"))

    def test_message_parsing(self) -> None:
        parsed = parse_onebot_message([
            {"type": "reply", "data": {"id": "123"}},
            {"type": "text", "data": {"text": "看看这个"}},
            {"type": "image", "data": {"url": "https://example.com/a.gif", "summary": "[动画表情]", "sub_type": 1}},
        ])
        self.assertEqual(parsed.text, "看看这个[图片[动画表情]]")
        self.assertEqual(parsed.image_urls, ["https://example.com/a.gif"])
        self.assertTrue(parsed.is_sticker_like)

        cq = parse_onebot_message("你好&#91;不是CQ&#93;[CQ:image,file=a.jpg,url=https://example.com/b.jpg]晚安")
        self.assertEqual(cq.image_urls, ["https://example.com/b.jpg"])
        self.assertEqual(cq.text, "你好[不是CQ][图片]晚安")

    def test_split_reply(self) -> None:
        self.assertEqual(split_reply_text("一\n二\n三\n四\n五", 3), ["一", "二", "三\n四\n五"])
        self.assertEqual(split_reply_text("a|||b", 3), ["a|||b"])


class ImageTest(unittest.TestCase):
    def test_private_addresses_rejected(self) -> None:
        for url in ("http://127.0.0.1/a.png", "http://192.168.1.1/a.png", "ftp://example.com/a.png", "http://u:p@example.com/a"):
            with self.assertRaises(ValueError):
                validate_image_url(url)

    def test_gif_converted_to_png_for_vision(self) -> None:
        url = to_vision_data_url(DownloadedImage(data=make_gif(), format="GIF"))
        self.assertTrue(url.startswith("data:image/png;base64,"))
        png = make_png()
        self.assertTrue(to_vision_data_url(DownloadedImage(data=png, format="PNG")).startswith("data:image/png;base64,"))


class SchemaTest(unittest.TestCase):
    def test_memory_ops_reject_invalid_output(self) -> None:
        with self.assertRaises(ValidationError):
            MemoryOps.model_validate({"add": [], "update": [], "delete": []})
        with self.assertRaises(ValidationError):
            MemoryOps.model_validate({
                "add": [{"category": "unknown", "content": "x", "importance": 3}],
                "update": [], "delete": [], "reminders": [],
            })
        for bad_time in ("2026-12-01T09:00:00Z", "2026-13-01 09:00", "明天早上"):
            with self.assertRaises(ValidationError):
                MemoryOps.model_validate({
                    "add": [], "update": [], "delete": [],
                    "reminders": [{"remind_at": bad_time, "content": "x"}],
                })


class LocalEmbeddingTest(unittest.TestCase):
    """本地 ONNX 向量模型必须真的能跑出有意义的相似度，不接受任何假实现。"""

    def test_local_model_retrieves_by_meaning(self) -> None:
        model_dir = ROOT / "models" / "bge-m3-onnx"
        if not (model_dir / "model_quantized.onnx").is_file():
            self.skipTest("本地向量模型未下载，先运行 python deploy.py model")
        client = LocalEmbeddingClient(EmbeddingConfig(enabled=True, provider="local", model_dir=model_dir))
        memories = ["养了一只橘猫", "常用 Python 写后端", "喜欢吃火锅", "我在学弹吉他"]
        queries = ["家里毛孩子最近怎么样", "最近在练什么乐器", "今天吃了什么好吃的"]
        mem = asyncio.run(client.embed_texts(memories))
        query = asyncio.run(client.embed_texts(queries))
        self.assertEqual(mem.shape, (4, 1024))
        for idx, expected in enumerate(("养了一只橘猫", "我在学弹吉他", "喜欢吃火锅")):
            self.assertEqual(memories[int((query[idx] @ mem.T).argmax())], expected)


class DatabaseSchemaTest(unittest.TestCase):
    def test_role_constraint(self) -> None:
        tmp = fresh_dir("schema")
        store = MemoryStore(tmp / "bot.db")
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                store.add_message("u", "system", "x")
        finally:
            store.close()


class TTSTest(unittest.TestCase):
    def test_config_validation(self) -> None:
        raw = _base_config()
        raw["tts"] = {"enabled": True, "provider": "gpt_sovits"}
        with self.assertRaises(ValidationError):
            AppConfig.model_validate(raw)

        raw["tts"] = {
            "enabled": True,
            "provider": "gpt_sovits",
            "ref_audio_path": "D:/refs/default.wav",
            "emotion_refs": {"开心": {"ref_audio_path": "D:/refs/happy.wav", "prompt_text": "好耶"}},
        }
        cfg = AppConfig.model_validate(raw)
        self.assertTrue(cfg.tts.enabled)
        self.assertEqual(cfg.tts.emotion_refs["开心"].prompt_text, "好耶")

    def test_voice_tag_and_request_detection(self) -> None:
        text, wants, emo = extract_and_strip_voice_tag("早点睡呀 [voice:温柔]")
        self.assertEqual(text, "早点睡呀")
        self.assertTrue(wants)
        self.assertEqual(emo, "温柔")

        text2, wants2, emo2 = extract_and_strip_voice_tag("明天见 [voice]")
        self.assertEqual(text2, "明天见")
        self.assertTrue(wants2)
        self.assertIsNone(emo2)

        text3, wants3, emo3 = extract_and_strip_voice_tag("普通文字回复")
        self.assertEqual(text3, "普通文字回复")
        self.assertFalse(wants3)
        self.assertIsNone(emo3)

        self.assertTrue(user_requested_voice("给我发条语音听听"))
        self.assertTrue(user_requested_voice("想听你说话"))
        self.assertFalse(user_requested_voice("别发语音，我开会呢"))
        self.assertFalse(user_requested_voice("今天吃什么"))
        self.assertEqual(normalize_command("/语音 测试 你好"), ("/voice", "测试 你好"))

    def test_prepare_speech_text_cleans_non_spoken_tokens(self) -> None:
        raw = "十点也太狠了（叹气）\n吃饭了没 https://example.com **快去吃** 😄"
        self.assertEqual(prepare_speech_text(raw), "十点也太狠了。吃饭了没 快去吃")

    def test_prompt_includes_voice_rule_when_enabled(self) -> None:
        persona = load_persona(ROOT / "persona.example.yaml")
        without_voice = build_static_system_prompt(persona, [], [], True, True, [], enable_voice=False)
        with_voice = build_static_system_prompt(persona, [], [], True, True, [], enable_voice=True)
        self.assertNotIn("[voice]", without_voice)
        self.assertIn("[voice]", with_voice)

    def test_synthesize_all_local_providers_and_emotion_refs(self) -> None:
        captured: list[tuple[str, dict]] = []
        fake_wav = b"RIFF\x24\x00\x00\x00WAVEfmt "

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append((self.path, body))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(fake_wav)))
                self.end_headers()
                self.wfile.write(fake_wav)

            def log_message(self, format: str, *args: object) -> None:
                return

        class _FastHTTPServer(HTTPServer):
            def server_bind(self) -> None:
                socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]

        server = _FastHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            async def run_all() -> None:
                # 1. GPT-SoVITS + 情绪参考音频切换
                g_client = TTSClient(
                    TTSConfig(
                        enabled=True,
                        provider="gpt_sovits",
                        base_url=f"http://127.0.0.1:{port}",
                        timeout_seconds=5.0,
                        ref_audio_path="D:/refs/default.wav",
                        prompt_text="默认参考",
                        emotion_refs={"开心": {"ref_audio_path": "D:/refs/happy.wav", "prompt_text": "开心参考"}},
                    )
                )
                try:
                    data = await g_client.synthesize("太好了\n今天去吃火锅", emotion="开心")
                    self.assertEqual(data, fake_wav)
                finally:
                    await g_client.close()

                # 2. Fish-Speech + 本地参考音频自动 base64 编码
                tmp = fresh_dir("tts_fish")
                ref_file = tmp / "ref.wav"
                ref_file.write_bytes(fake_wav)
                f_client = TTSClient(
                    TTSConfig(
                        enabled=True,
                        provider="fish_speech",
                        base_url=f"http://127.0.0.1:{port}",
                        ref_audio_path=str(ref_file),
                        prompt_text="参考台词",
                    )
                )
                try:
                    data = await f_client.synthesize("早点休息吧")
                    self.assertEqual(data, fake_wav)
                finally:
                    await f_client.close()

                # 3. OpenAI 兼容接口（CosyVoice2 / IndexTTS）
                o_client = TTSClient(
                    TTSConfig(
                        enabled=True,
                        provider="openai",
                        base_url=f"http://127.0.0.1:{port}",
                        model="cosyvoice2",
                        voice="default_v",
                        emotion_refs={"慵懒": {"voice": "lazy_v"}},
                    )
                )
                try:
                    data = await o_client.synthesize("好困啊", emotion="慵懒")
                    self.assertEqual(data, fake_wav)
                finally:
                    await o_client.close()

            asyncio.run(run_all())
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(len(captured), 3)
        self.assertEqual(captured[0][0], "/tts")
        self.assertEqual(captured[0][1]["ref_audio_path"], "D:/refs/happy.wav")
        self.assertEqual(captured[0][1]["text"], "太好了。今天去吃火锅")

        self.assertEqual(captured[1][0], "/v1/tts")
        self.assertEqual(len(captured[1][1]["references"]), 1)
        self.assertEqual(captured[1][1]["references"][0]["text"], "参考台词")

        self.assertEqual(captured[2][0], "/v1/audio/speech")
        self.assertEqual(captured[2][1]["voice"], "lazy_v")


class SmartStickerAndPersonaAdaptTest(unittest.TestCase):
    def test_parse_sticker_tags_text(self) -> None:
        self.assertEqual(parse_sticker_tags_text("笑死、无语 摸鱼，多余第四个"), ["笑死", "无语", "摸鱼"])
        self.assertEqual(parse_sticker_tags_text("【开心】「贴贴」"), ["开心", "贴贴"])
        self.assertEqual(parse_sticker_tags_text("   "), ["日常"])

    def test_extract_and_strip_persona_tags(self) -> None:
        reply = "好嘞老板，以后我说话会更简短！\n[persona:称呼对方为老板] [人设:回复保持简短口语化]"
        clean, rules = extract_and_strip_persona_tags(reply)
        self.assertEqual(clean, "好嘞老板，以后我说话会更简短！")
        self.assertEqual(rules, ["称呼对方为老板", "回复保持简短口语化"])

        self.assertEqual(normalize_command("/人设要求"), ("/rules", ""))
        self.assertEqual(normalize_command("/加要求 说话温柔一点"), ("/addrule", "说话温柔一点"))
        self.assertEqual(normalize_command("/删要求 2"), ("/delrule", "2"))

    def test_persona_rules_persist_and_inject_into_prompt(self) -> None:
        from bot.config import GrowthConfig

        tmp = fresh_dir("persona_rules")
        store = MemoryStore(tmp / "bot.db")
        try:
            gm = GrowthManager(store.conn, GrowthConfig(max_persona_rules=2))
            r1 = gm.add_persona_rule("u", "称呼对方为老板")
            r2 = gm.add_persona_rule("u", "不要总是用哈哈开头")
            self.assertEqual([r.rule for r in gm.list_persona_rules("u")], ["称呼对方为老板", "不要总是用哈哈开头"])

            persona = load_persona(ROOT / "persona.example.yaml")
            sys_prompt = build_static_system_prompt(
                persona,
                [],
                [],
                True,
                True,
                [],
                persona_rules=gm.list_persona_rules("u"),
                enable_persona_adapt=True,
            )
            self.assertIn("最高优先级", sys_prompt)
            self.assertIn("称呼对方为老板", sys_prompt)
            self.assertIn("[persona:", sys_prompt)
            self.assertIn("称呼对方为老板", gm.format_growth_report("u", persona.name))

            self.assertTrue(gm.delete_persona_rule("u", r1.id))
            self.assertEqual([r.id for r in gm.list_persona_rules("u")], [r2.id])
        finally:
            store.close()


class PersonaPackTest(unittest.TestCase):
    def test_builtin_packs_and_template_are_valid(self) -> None:
        personas_dir = ROOT / "personas"
        packs = discover_packs(personas_dir)
        ids = [m.id for m, _, _ in packs]
        self.assertIn("dafeiyu", ids)
        self.assertIn("takanashi_rikka", ids)
        self.assertNotIn("template_character", ids)
        self.assertEqual(ids[:2], ["dafeiyu", "takanashi_rikka"])

        rikka = validate_pack("takanashi_rikka", personas_dir=personas_dir)
        self.assertEqual(rikka.persona.name, "小鸟游六花")
        self.assertEqual(rikka.manifest.recommended_owner_call, "勇太")
        self.assertEqual(len(rikka.knowledge_files), 9)

        tpl = validate_pack(personas_dir / "_template")
        self.assertEqual(len(tpl.knowledge_files), 6)
        self.assertEqual(normalize_command("/人设包 切换 takanashi_rikka 勇太"), ("/pack", "切换 takanashi_rikka 勇太"))

    def test_rejects_invalid_packs_and_zip_slip(self) -> None:
        tmp = fresh_dir("persona_pack_invalid")

        # 1. pack.yaml 含未知字段
        bad_dir = tmp / "bad_field"
        shutil.copytree(ROOT / "personas" / "dafeiyu", bad_dir)
        (bad_dir / "pack.yaml").write_text(
            (bad_dir / "pack.yaml").read_text(encoding="utf-8") + "\nunknown_field: 123\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValidationError):
            validate_pack(bad_dir)

        # 2. 非 UTF-8 知识库文件
        gbk_dir = tmp / "bad_gbk"
        shutil.copytree(ROOT / "personas" / "dafeiyu", gbk_dir)
        (gbk_dir / "knowledge").mkdir()
        (gbk_dir / "knowledge" / "bad.md").write_bytes("中文GBK内容".encode("gbk"))
        with self.assertRaises(ValueError):
            validate_pack(gbk_dir)

        # 3. 损坏的图片伪装成表情包
        stk_dir = tmp / "bad_stk"
        shutil.copytree(ROOT / "personas" / "dafeiyu", stk_dir)
        (stk_dir / "stickers").mkdir()
        (stk_dir / "stickers" / "假图片.png").write_bytes(b"not an image")
        with self.assertRaises(Exception):
            validate_pack(stk_dir)

        # 4. Zip Slip 路径穿越压缩包
        evil_zip = tmp / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../escaped.txt", "boom")
        with self.assertRaises(ValueError):
            validate_pack(evil_zip)

    def test_isolated_zip_import_and_switching_preserves_user_assets(self) -> None:
        from bot.config import KnowledgeConfig, StickerConfig

        tmp = fresh_dir("persona_pack_apply")
        workspace = tmp / "ws"
        workspace.mkdir()
        shutil.copytree(ROOT / "personas", workspace / "personas")
        shutil.copy2(ROOT / "persona.example.yaml", workspace / "persona.yaml")

        # 用户私有知识库文档与私有表情包
        kb_dir = workspace / "knowledge"
        kb_dir.mkdir()
        (kb_dir / "my_note.md").write_text("这是用户自己的私人工作笔记，切换人设绝不能被删。", encoding="utf-8")

        stk_dir = workspace / "stickers"
        stk_dir.mkdir()
        (stk_dir / "摸鱼_私有.png").write_bytes(make_png((20, 180, 90)))

        # 制作一个带知识库、表情包和参考音频的自定义 .zip 人设包（单层目录包裹）
        src_pack = tmp / "custom_pack_src" / "kurisu"
        (src_pack / "knowledge").mkdir(parents=True)
        (src_pack / "stickers").mkdir(parents=True)
        (src_pack / "voices").mkdir(parents=True)
        (src_pack / "pack.yaml").write_text(
            "id: kurisu\n"
            "title: 牧濑红莉栖\n"
            "summary: 未来道具研究所 004 号成员\n"
            "recommended_owner_call: 冈部\n"
            "default_voice:\n"
            "  file: normal.wav\n"
            "  prompt_text: 我才不是克里斯蒂娜\n"
            "emotion_voices:\n"
            "  害羞:\n"
            "    file: shy.wav\n"
            "    prompt_text: 笨、笨蛋\n",
            encoding="utf-8",
        )
        shutil.copy2(ROOT / "personas" / "dafeiyu" / "persona.yaml", src_pack / "persona.yaml")
        (src_pack / "knowledge" / "01_lab.md").write_text("未来道具研究所位于秋叶原。", encoding="utf-8")
        (src_pack / "stickers" / "傲娇_叉腰.png").write_bytes(make_png((200, 40, 40)))
        (src_pack / "voices" / "normal.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        (src_pack / "voices" / "shy.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        zip_path = tmp / "kurisu_pack.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for file_path in src_pack.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(tmp / "custom_pack_src"))

        store = MemoryStore(workspace / "data" / "bot.db")
        try:
            kb = KnowledgeBase(store.conn, KnowledgeConfig(dir=kb_dir))
            sm = StickerManager(store.conn, StickerConfig(dir=stk_dir))

            # 导入 .zip 人设包并覆盖称呼
            res = apply_pack(zip_path, workspace, owner_call="凤凰院")
            self.assertEqual(res.pack_id, "kurisu")
            self.assertEqual(res.owner_call, "凤凰院")
            self.assertEqual(res.knowledge_count, 1)
            self.assertEqual(res.sticker_count, 1)
            self.assertTrue(res.default_voice_path.endswith("normal.wav"))
            self.assertIn("害羞", res.emotion_refs)
            self.assertEqual(load_persona(workspace / "data" / "active_persona" / "persona.yaml").owner_call, "凤凰院")
            self.assertEqual((workspace / "persona.yaml").read_bytes(), (ROOT / "persona.example.yaml").read_bytes())
            self.assertEqual(read_active_pack(workspace / "data")["id"], "kurisu")  # type: ignore[index]

            asyncio.run(kb.sync(None))
            sm.scan_directory()
            indexed_files = dict(kb.list_files())
            self.assertIn("my_note.md", indexed_files)
            self.assertIn("_persona/01_lab.md", indexed_files)
            self.assertIn("傲娇", sm.get_available_tags())
            self.assertIn("摸鱼", sm.get_available_tags())
            self.assertIsNotNone(sm.pick_by_tag("傲娇"))

            # 再切回无附加知识库的内置 dafeiyu 人设包：旧角色 _persona 资源应被清理，用户私有资源完好
            res2 = apply_pack("dafeiyu", workspace)
            self.assertEqual(res2.pack_id, "dafeiyu")
            kb_stats = asyncio.run(kb.sync(None))
            stk_stats = sm.scan_directory()
            self.assertEqual(kb_stats["removed"], 1)
            self.assertEqual(stk_stats["removed"], 1)
            self.assertEqual(dict(kb.list_files()), {"my_note.md": 1})
            self.assertTrue((kb_dir / "my_note.md").is_file())
            self.assertTrue((stk_dir / "摸鱼_私有.png").is_file())
            self.assertNotIn("傲娇", sm.get_available_tags())
            self.assertIn("摸鱼", sm.get_available_tags())
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
