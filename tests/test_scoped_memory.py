from __future__ import annotations

import sqlite3
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from bot import memory
from bot.config import EmotionConfig, GrowthConfig
from bot.growth import GrowthManager
from bot.schemas import MemoryOps, ReflectionResult
from bot.state import EmotionStateManager


class ScopedMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(TemporaryDirectory())
        self.db_path = Path(tmp) / "bot.db"
        self.store = memory.MemoryStore(self.db_path)
        self.addCleanup(self.store.close)

    def test_scoped_user_ids_preserve_legacy_rows(self) -> None:
        self.store.add_message("42", "user", "legacy")
        shared = memory.scoped_user_id(42, None)
        first = memory.scoped_user_id(42, "first")
        second = memory.scoped_user_id(42, "second")
        self.assertEqual(shared, "42")
        self.assertEqual(first, memory.scoped_user_id("42", "first"))
        self.assertEqual(len({first, second, shared, memory.scoped_user_id(43, "first")}), 4)
        self.store.add_message(first, "user", "private")
        self.assertEqual([m.content for m in self.store.get_recent_messages(shared, 10)], ["legacy"])
        self.assertEqual([m.content for m in self.store.get_recent_messages(first, 10)], ["private"])
        self.assertEqual(self.store.get_recent_messages(second, 10), [])

    def test_memory_ops_can_route_reminders_to_shared_qq(self) -> None:
        ops = MemoryOps(
            add=[{"category": "profile", "content": "scope-local", "importance": 4}],
            update=[], delete=[],
            reminders=[{
                "remind_at": (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M"),
                "content": "appointment",
            }],
        )
        with self.store.conn:
            stats = self.store.apply_memory_ops("isolated", ops, None, reminder_user_id="42")
        self.assertEqual(stats["reminders"], 1)
        self.assertEqual([m.content for m in self.store.list_memories("isolated")], ["scope-local"])
        self.assertEqual(self.store.list_pending_reminders("isolated"), [])
        self.assertEqual([r.content for r in self.store.list_pending_reminders("42")], ["appointment"])

    def test_both_deletes_only_previewed_rows_without_reusing_ids(self) -> None:
        uid, other = "42", "43"
        old_chat = self.store.add_message(uid, "user", "old chat")
        old_fact = self.store.add_memory(uid, "old fact", "profile", 4, None)
        self.store.reset_context(uid)
        self.store.add_message(other, "user", "other chat")
        self.store.add_memory(other, "other fact", "profile", 4, None)
        self.store.add_reminder(uid, datetime.now() + timedelta(days=1), "keep")
        generation = self.store.get_generation(uid)
        other_generation = self.store.get_generation(other)
        snapshot = self.store.snapshot_deletion(uid, "both")
        self.assertEqual((snapshot.message_count, snapshot.memory_count), (1, 1))
        new_chat = self.store.add_message(uid, "user", "new chat")
        new_fact = self.store.add_memory(uid, "new fact", "profile", 4, None)
        self.assertEqual(self.store.apply_deletion(snapshot), {"messages": 1, "memories": 1})
        self.assertIsNone(self.store.apply_deletion(snapshot))
        self.assertFalse(self.store.is_generation_current(uid, generation))
        self.assertTrue(self.store.is_generation_current(other, other_generation))
        self.assertEqual([m.id for m in self.store.get_unsummarized_messages(uid, 10)], [new_chat])
        self.assertEqual([m.id for m in self.store.get_recent_messages(uid, 10)], [new_chat])
        self.assertEqual([m.id for m in self.store.list_memories(uid)], [new_fact])
        self.assertEqual(len(self.store.get_recent_messages(other, 10)), 1)
        self.assertEqual(len(self.store.list_memories(other)), 1)
        self.assertEqual(len(self.store.list_pending_reminders(uid)), 1)
        self.assertGreater(self.store.add_message(uid, "user", "another"), max(old_chat, new_chat))
        self.assertGreater(self.store.add_memory(uid, "old fact", "profile", 4, None), max(old_fact, new_fact))

    def test_long_term_deletion_retains_source_and_context(self) -> None:
        mid = self.store.add_message("42", "user", "original")
        previous = self.store.add_message("42", "assistant", "already summarized")
        with self.store.conn:
            self.store.mark_messages_summarized([previous])
        self.store.add_memory("42", "fact", "profile", 4, None)
        snapshot = self.store.snapshot_deletion("42", "long_term")
        self.assertEqual((snapshot.message_count, snapshot.memory_count), (0, 1))
        self.assertEqual(self.store.apply_deletion(snapshot), {"messages": 0, "memories": 1})
        self.assertEqual([m.id for m in self.store.get_unsummarized_messages("42", 10)], [mid])
        self.assertEqual([m.id for m in self.store.get_recent_messages("42", 10)], [mid, previous])
        self.assertEqual(self.store.list_memories("42"), [])

    def test_tail_ids_are_not_reused_and_overlapping_previews_cannot_replay(self) -> None:
        message_id = self.store.add_message("42", "user", "original")
        memory_id = self.store.add_memory("42", "fact", "profile", 4, None)
        first = self.store.snapshot_deletion("42", "both")
        overlap = self.store.snapshot_deletion("42", "chat")
        other_store = memory.MemoryStore(self.db_path)
        self.addCleanup(other_store.close)
        self.assertEqual(other_store.apply_deletion(first), {"messages": 1, "memories": 1})
        self.assertIsNone(self.store.apply_deletion(overlap))
        self.assertGreater(self.store.add_message("42", "user", "replacement"), message_id)
        self.assertGreater(self.store.add_memory("42", "replacement", "profile", 4, None), memory_id)

    def test_explicit_single_forget_also_invalidates_in_flight_work(self) -> None:
        uid = "42"
        mid = self.store.add_memory(uid, "fact", "profile", 4, None)
        generation = self.store.get_generation(uid)
        self.assertFalse(self.store.delete_memory("43", mid))
        self.assertTrue(self.store.is_generation_current(uid, generation))
        self.assertTrue(self.store.delete_memory(uid, mid))
        self.assertFalse(self.store.is_generation_current(uid, generation))

    def test_chat_deletion_clears_reflection_summary_not_growth_or_facts(self) -> None:
        growth = GrowthManager(self.store.conn, GrowthConfig())
        emotion = EmotionStateManager(self.store.conn, EmotionConfig())
        now = datetime.now()
        emotion.parse_and_apply_reply("42", "<s 5,0,0|test|private>", now)
        growth.add_persona_rule("42", "keep rule")
        self.store.add_memory("42", "keep fact", "profile", 4, None)
        mid = self.store.add_message("42", "user", "history")
        result = ReflectionResult(
            traits_add=["keep trait"], traits_update=[], traits_delete=[], expr_add=[], expr_delete=[],
            memory_delete=[], memory_add=[], summary="history summary",
        )
        with self.store.conn:
            growth.apply_reflection("42", result, mid)
            growth.apply_reflection("43", result, 0)
        snapshot = self.store.snapshot_deletion("42", "chat")
        self.assertEqual(snapshot.reflection_count, 1)
        self.assertEqual(self.store.apply_deletion(snapshot), {"messages": 1, "memories": 0})
        self.assertIsNone(growth.get_latest_reflection("42"))
        self.assertEqual(growth.get_last_reflected_message_id("42"), mid)
        self.assertIsNotNone(growth.get_latest_reflection("43"))
        self.assertEqual([t.trait for t in growth.list_traits("42")], ["keep trait"])
        self.assertEqual([r.rule for r in growth.list_persona_rules("42")], ["keep rule"])
        self.assertEqual(emotion.get_state("42", now).thought, "private")
        self.assertEqual([m.content for m in self.store.list_memories("42")], ["keep fact"])

    def test_deletion_rolls_back_generation_and_partial_deletes_on_error(self) -> None:
        self.store.add_message("42", "user", "history")
        self.store.add_memory("42", "fact", "profile", 4, None)
        snapshot = self.store.snapshot_deletion("42", "both")
        generation = self.store.get_generation("42")
        self.store.conn.execute(
            "CREATE TRIGGER reject_delete BEFORE DELETE ON memories "
            "BEGIN SELECT RAISE(ABORT, 'fail'); END"
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.apply_deletion(snapshot)
        self.assertTrue(self.store.is_generation_current("42", generation))
        self.assertEqual(len(self.store.get_recent_messages("42", 10)), 1)
        self.assertEqual(len(self.store.list_memories("42")), 1)
        self.store.conn.execute("DROP TRIGGER reject_delete")
        self.assertEqual(self.store.apply_deletion(snapshot), {"messages": 1, "memories": 1})

    def test_tiered_retrieval_scans_once_and_core_only_uses_sql_limit(self) -> None:
        low = self.store.add_memory("42", "cat topic", "other", 2, None)
        high = self.store.add_memory("42", "core", "profile", 4, None)
        self.store.add_memory("43", "cat other scope", "profile", 5, None)
        queries = []
        self.store.conn.set_trace_callback(queries.append)
        self.addCleanup(self.store.conn.set_trace_callback, None)
        got = self.store.get_tiered_memories("42", "cat topic", 1, 1, None)
        self.assertEqual([m.id for m in got], [high, low])
        self.assertEqual(sum("FROM memories" in q for q in queries), 1)
        queries.clear()
        self.assertEqual([m.id for m in self.store.get_tiered_memories("42", "", 1, 0, None)], [high])
        self.assertTrue(any("FROM memories" in q and "LIMIT 1" in q for q in queries))
