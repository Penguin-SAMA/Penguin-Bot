import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from bot.config import load_config
from bot.onebot import QQBotServer
from bot.persona_pack import ACTIVE_PACK_FILE
from tests.support import OWNER_QQ, write_config, write_persona


class FeatureIndexBoundaries(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Mock(chat=AsyncMock(return_value="收到"), close=AsyncMock())
        self.sender = AsyncMock()

    def start(self, **overrides):
        path = write_config(self.root, **overrides)
        bot = QQBotServer(path, write_persona(self.root), llm_factory=lambda *_: self.model, action_sender=self.sender)
        self.addCleanup(bot.close)
        return bot

    async def test_disk_edits_stay_pending_and_reload_keeps_its_guard(self):
        bot = self.start()
        old = bot.config
        path = bot.config_path
        write_config(self.root, memory={"db_path": "next.db"}, llm={"model": "next-model"},
                     life={"retention_days": 42}, vision={"mode": "direct"})
        reply = await bot._feature_command("开启 生活 识图")
        self.assertIn("重启", reply)
        self.assertTrue(load_config(path).vision.enabled)
        self.assertFalse(bot.config.vision.enabled)
        self.assertTrue(bot.config.life.enabled)
        self.assertIs(bot.life.config, bot.config.life)
        self.assertEqual(bot.config.life.retention_days, old.life.retention_days)
        self.assertEqual(bot.config.memory.db_path, old.memory.db_path)
        self.assertEqual(bot.config.llm.model, old.llm.model)
        self.assertIs(bot.config.vision, old.vision)
        self.assertIs(bot.config.knowledge, bot.knowledge.config)
        self.assertIs(bot.config.personality, bot.personality.config)
        self.assertIn("识图已保存为开启", bot._feature_status())
        self.assertIn("重启", await bot._reload())
        self.assertFalse((self.root / "next.db").exists())
        path.write_text(path.read_text(encoding="utf-8").replace("next.db", "bot.db"), encoding="utf-8")
        self.assertIn("已重载", await bot._reload())
        self.assertTrue(bot.config.vision.enabled)
        self.assertEqual(bot.config.llm.model, "next-model")
        self.assertEqual(bot.life.config.retention_days, 42)
        self.assertNotIn("待重启或成功重载", bot._feature_status())

    async def test_failed_activation_and_retry_and_noop(self):
        bot = self.start(knowledge={"enabled": False})
        before = bot.config_path.read_bytes()
        with patch.object(bot.knowledge, "sync", AsyncMock(side_effect=RuntimeError("index failed"))):
            self.assertIn("失败", await bot._feature_command("开启 生活 知识库"))
        self.assertFalse(bot.life.config.enabled or bot.config.knowledge.enabled)
        self.assertEqual(bot.config_path.read_bytes(), before)
        with patch.object(bot.knowledge, "sync", wraps=bot.knowledge.sync) as sync:
            await bot._feature_command("开启 生活 知识库")
            await bot._feature_command("开启 生活 知识库")
            self.assertEqual(sync.await_count, 1)
        self.assertTrue(bot.life.config.enabled and load_config(bot.config_path).knowledge.enabled)

    async def test_enabling_knowledge_indexes_only_the_runtime_directory(self):
        bot = self.start(knowledge={"enabled": False})
        current = bot.config.knowledge.dir
        pending = self.root / "pending"
        for directory in (current, pending):
            directory.mkdir()
            (directory / f"{directory.name}.md").write_text(directory.name, encoding="utf-8")
        # The target flag is already true on disk, but still off in this runtime.
        write_config(self.root, knowledge={"enabled": True, "dir": pending.name})
        before = bot.config_path.read_bytes()
        await bot._feature_command("开启 知识库")
        self.assertEqual(bot.config_path.read_bytes(), before)
        self.assertIs(bot.knowledge.config, bot.config.knowledge)
        self.assertEqual(bot.config.knowledge.dir, current)
        self.assertEqual(bot.knowledge.list_files(), [("knowledge.md", 1)])
        await bot._reload()
        self.assertEqual(bot.knowledge.list_files(), [("pending.md", 1)])

    async def test_index_commit_failure_restores_yaml_backup_runtime_and_index(self):
        bot = self.start(knowledge={"enabled": False}, stickers={"enabled": False})
        before = bot.config_path.read_bytes()
        backup = bot.config_path.with_suffix(".yaml.bak")
        backup.write_bytes(b"older backup")
        kb = bot.config.knowledge.dir
        kb.mkdir()
        (kb / "new.md").write_text("candidate", encoding="utf-8")
        conn = bot.memory.conn
        conn.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE test_parent (id INTEGER PRIMARY KEY);
            CREATE TABLE test_child (id REFERENCES test_parent(id) DEFERRABLE INITIALLY DEFERRED);
        """)
        def fail_commit(*, commit):
            self.assertFalse(commit)
            self.assertEqual(bot.knowledge.list_files(), [("new.md", 1)])
            conn.execute("INSERT INTO test_child VALUES (9)")
            return {"total": 0}
        old = bot.config
        with patch.object(bot.stickers, "scan_directory", side_effect=fail_commit):
            self.assertIn("失败", await bot._feature_command("开启 生活 表情包 知识库 识图"))
        self.assertIs(bot.config, old)
        self.assertIs(bot.life.config, old.life)
        self.assertEqual(bot.config_path.read_bytes(), before)
        self.assertEqual(backup.read_bytes(), b"older backup")
        self.assertEqual(bot.knowledge.list_files(), [])
        self.assertFalse(conn.in_transaction)

    async def test_external_edit_during_preparation_wins_and_indexes_roll_back(self):
        bot = self.start(knowledge={"enabled": False})
        before = bot.config_path.read_bytes()
        external = before + b"\n# concurrent edit\n"
        kb = bot.config.knowledge.dir
        kb.mkdir()
        (kb / "new.md").write_text("candidate", encoding="utf-8")
        sync = bot.knowledge.sync
        async def edit_while_syncing(*args, **kwargs):
            result = await sync(*args, **kwargs)
            bot.config_path.write_bytes(external)
            return result
        with patch.object(bot.knowledge, "sync", side_effect=edit_while_syncing):
            self.assertIn("已被修改", await bot._feature_command("开启 生活 知识库"))
        self.assertEqual(bot.config_path.read_bytes(), external)
        self.assertFalse(bot.config.knowledge.enabled or bot.life.config.enabled)
        self.assertEqual(bot.knowledge.list_files(), [])
        self.assertFalse(bot.config_path.with_suffix(".yaml.bak").exists())

    async def test_bad_document_does_not_disable_semantic_memory_and_repair_clears_health(self):
        bot = self.start(embedding={"enabled": True})
        await bot.embedding.close()
        vector = np.array([0, 1], dtype=np.float32)
        embed = Mock(embed_texts=AsyncMock(side_effect=lambda texts: [vector] * len(texts)),
                     embed_text=AsyncMock(return_value=vector), close=AsyncMock())
        bot.embedding = embed
        uid = bot.state_user_id(OWNER_QQ)
        bot.memory.add_memory(uid, "青色信封", "other", 2)
        kb = bot.config.knowledge.dir
        kb.mkdir()
        (kb / "ok.txt").write_text("会议资料放在青色信封里。", encoding="utf-8")
        (kb / "bad.md").write_bytes(b"\xff")
        await bot._initialize_optional_indexes()
        self.assertIs(bot.embedding, embed)
        self.assertTrue(bot.config.knowledge.enabled and bot.config.embedding.enabled)
        self.assertIsNotNone(bot.memory.list_memories(uid)[0].embedding)
        self.assertIn("降级", bot._feature_status())
        self.assertIn("bad.md", await bot._run_kb_command("列表"))
        self.assertIn("ok.txt", await bot._run_kb_command("搜索 青色信封"))
        # A full reload must isolate the bad document as well.
        with patch.object(bot, "_build_embedding", return_value=embed):
            self.assertIn("bad.md", await bot._reload())
        self.assertIs(bot.embedding, embed)
        embed.close.assert_not_awaited()
        (kb / "bad.md").write_text("修好了", encoding="utf-8")
        await bot._run_kb_command("重载")
        self.assertNotIn("降级", bot._feature_status())
        self.assertEqual(len(bot.knowledge.list_files()), 2)

    async def test_model_change_does_not_mix_old_vectors_with_new_ones(self):
        old_vec = np.array([0, 1], dtype=np.float32)
        new_vec = np.array([1, 0], dtype=np.float32)
        embed = Mock(embed_texts=AsyncMock(side_effect=lambda texts: [old_vec] * len(texts)),
                     embed_text=AsyncMock(return_value=old_vec), close=AsyncMock())
        with patch.object(QQBotServer, "_build_embedding", return_value=embed):
            bot = self.start(embedding={"enabled": True})
        uid = bot.state_user_id(OWNER_QQ)
        bot.memory.add_memory(uid, "青色信封", "other", 2)
        kb = bot.config.knowledge.dir
        kb.mkdir()
        (kb / "same.md").write_text("unchanged", encoding="utf-8")
        await bot._initialize_optional_indexes()
        self.assertEqual(bot.memory.list_memories(uid)[0].embedding, old_vec.tobytes())
        write_config(self.root, embedding={"enabled": True, "model": "another-model"})

        def partial(texts):
            return [] if texts == ["青色信封"] else [new_vec] * len(texts)

        embed.embed_texts.side_effect = partial
        embed.embed_text.return_value = new_vec
        with patch.object(bot, "_build_embedding", return_value=embed):
            self.assertIn("降级", await bot._reload())
            self.assertIsNone(bot.memory.list_memories(uid)[0].embedding)
            self.assertEqual(bot.memory.conn.execute("SELECT embedding FROM kb_chunks").fetchone()[0], new_vec.tobytes())
            await bot._generate_and_send_reply(OWNER_QQ, "青色信封在哪里？", [])
            self.assertEqual(self.sender.await_args.args[1]["message"][0]["data"]["text"], "收到")
            embed.embed_texts.side_effect = lambda texts: [new_vec] * len(texts)
            await bot._reload()
        self.assertEqual(bot.memory.list_memories(uid)[0].embedding, new_vec.tobytes())
        self.assertNotIn("降级", bot._feature_status())

    async def test_incomplete_knowledge_vectors_fall_back_and_retry(self):
        bot = self.start()
        kb = bot.config.knowledge.dir
        kb.mkdir()
        (kb / "ok.md").write_text("会议资料放在青色信封里。", encoding="utf-8")
        vector = np.array([0, 1], dtype=np.float32)
        embed = Mock(embed_texts=AsyncMock(return_value=[]), embed_text=AsyncMock(return_value=vector))
        bot.embedding = embed
        self.assertIn("降级", await bot._run_kb_command("重载"))
        self.assertIn("ok.md", await bot._run_kb_command("搜索 青色信封"))
        with self.assertRaises(ValueError):
            await bot.knowledge.sync(embed, commit=False)
        embed.embed_texts.return_value = [vector]
        await bot._run_kb_command("重载")
        self.assertNotIn("降级", bot._feature_status())
        self.assertIsNotNone(bot.memory.conn.execute("SELECT embedding FROM kb_chunks").fetchone()[0])

    async def test_mixed_knowledge_vectors_preserve_both_routes(self):
        bot = self.start()
        kb = bot.config.knowledge.dir
        kb.mkdir()
        for name, text in {"semantic": "仅仅靠语义匹配", "keyword": "青色信封", "noise": "青色信封干扰项"}.items():
            (kb / f"{name}.md").write_text(text, encoding="utf-8")
        vec = np.array([1, 0], dtype=np.float32)
        def embed(texts):
            if texts == ["青色信封"]:
                raise ValueError("unavailable")
            return [vec if texts == ["仅仅靠语义匹配"] else -vec]
        bot.embedding = Mock(embed_texts=AsyncMock(side_effect=embed), embed_text=AsyncMock(return_value=vec))
        await bot._run_kb_command("重载")
        reply = await bot._run_kb_command("搜索 青色信封")
        self.assertIn("semantic.md", reply)
        self.assertIn("keyword.md", reply)
        self.assertNotIn("noise.md", reply)

    async def test_strict_pack_failure_restores_pointer_files_and_live_search(self):
        bot = self.start()
        def make_pack(name):
            pack = self.root / "personas" / name
            (pack / "knowledge").mkdir(parents=True)
            (pack / "pack.yaml").write_text(f"id: {name}\ntitle: {name}\nsummary: sample\n", encoding="utf-8")
            (pack / "persona.yaml").write_text(f"name: {name}\n", encoding="utf-8")
            (pack / "knowledge" / f"{name}.md").write_text(name, encoding="utf-8")
        make_pack("original")
        make_pack("candidate")
        vec = np.array([1, 0], dtype=np.float32)
        embed = Mock(embed_texts=AsyncMock(return_value=[vec]), embed_text=AsyncMock(return_value=vec))
        bot.embedding = embed
        await bot._run_pack_command("切换 original")
        data = bot.config.memory.db_path.parent
        original = (data / ACTIVE_PACK_FILE).read_bytes()
        original_files = bot.knowledge.list_files()
        for unusable in ([], [np.array([np.nan])]):
            with self.subTest(unusable=unusable):
                embed.embed_texts.return_value = unusable
                with self.assertRaises(ValueError):
                    await bot._run_pack_command("切换 candidate")
        self.assertEqual(bot.persona.name, "original")
        self.assertEqual(bot._persona_id, "original")
        self.assertEqual((data / ACTIVE_PACK_FILE).read_bytes(), original)
        self.assertTrue((bot.config.knowledge.dir / "_persona" / "original.md").is_file())
        self.assertFalse((bot.config.knowledge.dir / "_persona" / "candidate.md").exists())
        self.assertEqual(bot.knowledge.list_files(), original_files)
        self.assertIn("original.md", await bot._run_kb_command("搜索 original"))
        self.assertEqual(bot.memory.conn.execute("SELECT embedding FROM kb_chunks").fetchone()[0], vec.tobytes())

    async def test_missing_local_model_allows_actual_text_reply(self):
        bot = self.start(embedding={"enabled": True, "provider": "local", "model_dir": "missing"})
        await bot._initialize_optional_indexes()
        self.assertTrue(bot.config.embedding.enabled)
        self.assertIsNone(bot.embedding)
        self.assertIn("降级", bot._feature_status())
        await bot._generate_and_send_reply(OWNER_QQ, "今天准备什么会议资料？", [])
        self.assertEqual(self.sender.await_args.args[1]["message"][0]["data"]["text"], "收到")
