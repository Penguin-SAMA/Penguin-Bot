import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from bot.config import TTSConfig
from bot.onebot import QQBotServer
from bot.onebot_transport import OneBotActionError, OneBotDeliveryUnknown
from bot.reply_delivery import parse_reply, should_send_voice
from tests.support import OWNER_QQ, write_config, write_persona


TAGS = "<s +7,-1,2｜生气｜我记下了>[需要哄：忘了约定][人设：叫我企鹅]"


class ReplyDeliveryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.now = datetime(2026, 12, 1, 14)
        self.sender = AsyncMock(return_value={"status": "ok"})
        self.bot = QQBotServer(
            write_config(root, personality={"enabled": True}, proactive={"enabled": True, "greetings_enabled": False}),
            write_persona(root), llm_factory=lambda *_: Mock(close=AsyncMock()),
            action_sender=self.sender, now_fn=lambda: self.now,
        )
        self.addCleanup(self.bot.close)
        self.uid = self.bot.state_user_id(OWNER_QQ)

    def voice(self, **kwargs):
        self.bot.config.tts.enabled = True
        self.bot.config.tts.proactive_probability = 1.0
        self.bot.tts = Mock(synthesize=AsyncMock(**kwargs), close=AsyncMock())

    def history(self):
        return [r.content for r in self.bot.memory.get_recent_messages(self.uid, 20)]

    def assert_no_effects(self):
        self.assertEqual(self.history(), [])
        self.assertIsNone(self.bot.memory.conn.execute("SELECT mood FROM bot_state WHERE user_id=?", (self.uid,)).fetchone())
        self.assertEqual(self.bot.growth.list_persona_rules(self.uid), [])
        self.assertEqual(self.bot.personality.sulk_state(self.uid, self.now), (0.0, ""))

    def assert_delivered(self, body):
        self.assertEqual(self.history(), [body])
        state = self.bot.emotion.get_state(self.uid, self.now)
        self.assertEqual((state.mood, state.emotion_label, state.thought), (72, "生气", "我记下了"))
        self.assertEqual([r.rule for r in self.bot.growth.list_persona_rules(self.uid)], ["叫我企鹅"])
        self.assertEqual(self.bot.personality.sulk_state(self.uid, self.now)[1], "忘了约定")

    async def test_unconfirmed_first_action_has_no_effects(self):
        for voice, error in ((False, OneBotActionError), (True, OneBotDeliveryUnknown)):
            with self.subTest(voice=voice):
                if voice:
                    self.voice(return_value=b"audio")
                self.sender.reset_mock()
                self.sender.side_effect = error("no ack")
                with self.assertRaises(error):
                    await self.bot._deliver_model_reply(OWNER_QQ, "你好" + TAGS, force_voice=voice)
                self.assertEqual(self.sender.await_count, 1)
                self.assert_no_effects()

    async def test_only_tags_apply_nothing_even_when_emotion_disabled(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.bot.config.emotion.enabled = enabled
                with self.assertRaises(RuntimeError):
                    await self.bot._deliver_model_reply(OWNER_QQ, TAGS + "[VOICE][sticker:hi]")
                self.sender.assert_not_awaited()
                self.assert_no_effects()

    async def test_untagged_voice_preview_does_not_initialize_state(self):
        self.bot.config.life.enabled = True
        self.voice(return_value=b"sound")
        self.sender.side_effect = OneBotDeliveryUnknown("record not confirmed")
        with self.assertRaises(OneBotDeliveryUnknown):
            await self.bot._deliver_model_reply(OWNER_QQ, "你好", force_voice=True)
        self.assert_no_effects()
        self.assertEqual(self.bot.memory.conn.execute("SELECT COUNT(*) FROM life_days").fetchone()[0], 0)
        self.bot.tts.synthesize.assert_awaited_once_with("你好", emotion="平静放松")

    async def test_previous_voice_emotion_is_preserved_if_send_fails(self):
        self.bot.emotion.parse_and_apply_reply(self.uid, "<s 3,0,0|期待|昨晚的约定>", self.now)
        before = self.bot.emotion.get_state(self.uid, self.now)
        self.voice(return_value=b"sound")
        self.sender.side_effect = OneBotActionError("record rejected")
        with self.assertRaises(OneBotActionError):
            await self.bot._deliver_model_reply(OWNER_QQ, "你好<s 3,0,0||改变独白>", force_voice=True)
        self.bot.tts.synthesize.assert_awaited_once_with("你好", emotion="期待")
        self.assertEqual(self.bot.emotion.get_state(self.uid, self.now), before)
        self.assertEqual(self.history(), [])

    async def test_tts_failure_falls_back_before_any_state_is_committed(self):
        during_synthesis = []

        async def reject_synthesis(text, *, emotion):
            during_synthesis.append((self.bot.memory.conn.total_changes, self.bot.memory.conn.in_transaction))
            raise RuntimeError("offline")

        async def acknowledge(action, params):
            self.assert_no_effects()
            self.assertFalse(self.bot.memory.conn.in_transaction)
            self.assertEqual(params["message"], [{"type": "text", "data": {"text": "你好"}}])
            return {"status": "ok"}

        self.voice(side_effect=reject_synthesis)
        self.sender.side_effect = acknowledge
        initial_changes = self.bot.memory.conn.total_changes
        await self.bot._deliver_model_reply(OWNER_QQ, "你好" + TAGS + "[voice:期待]", force_voice=True)
        self.assertEqual(during_synthesis, [(initial_changes, False)])
        self.bot.tts.synthesize.assert_awaited_once_with("你好", emotion="期待")
        self.sender.assert_awaited_once()
        self.assert_delivered("你好")

    async def test_acknowledged_record_and_failed_transcript_finish_reminder_once(self):
        self.voice(return_value=b"sound")
        self.bot.config.tts.send_text_alongside = True
        self.bot._generate_proactive = AsyncMock(return_value="开会了" + TAGS + "[voice]")
        self.bot.is_connected = lambda: True
        due = self.now + timedelta(minutes=1)
        self.bot.memory.add_reminder(str(OWNER_QQ), due, "开会")
        self.now = due
        types = []
        snapshots = []

        async def send(action, params):
            types.append(params["message"][0]["type"])
            snapshots.append((self.history(), self.bot.memory.conn.in_transaction))
            if types[-1] == "text":
                raise OneBotActionError("transcript rejected")
            return {"status": "ok"}

        self.sender.side_effect = send
        first = await self.bot.proactive.tick_once(self.now, self.bot)
        second = await self.bot.proactive.tick_once(self.now, self.bot)
        self.assertEqual((first["reminders_sent"], second["reminders_sent"]), (1, 0))
        self.assertEqual(types, ["record", "text"])
        self.assertEqual(snapshots, [([], False), (["开会了"], False)])
        self.bot.tts.synthesize.assert_awaited_once_with("开会了", emotion="生气")
        self.assert_delivered("开会了")

    async def test_failed_third_chunk_keeps_only_acknowledged_prefix(self):
        self.sender.side_effect = [{"status": "ok"}, {"status": "ok"}, OneBotDeliveryUnknown("late ack")]
        body = await self.bot._deliver_model_reply(OWNER_QQ, "甲\n乙\n丙\n丁" + TAGS, reply_style="burst")
        self.assertEqual([call.args[1]["message"][0]["data"]["text"] for call in self.sender.await_args_list],
                         ["甲", "乙", "丙"])
        self.assertEqual(body, "甲\n乙")
        self.assert_delivered(body)

    async def test_cancelled_second_chunk_keeps_first_and_propagates_cancel(self):
        self.sender.side_effect = [{"status": "ok"}, asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await self.bot._deliver_model_reply(OWNER_QQ, "甲\n乙" + TAGS, reply_style="burst")
        self.assert_delivered("甲")

    async def test_full_burst_remains_one_turn(self):
        body = await self.bot._deliver_model_reply(OWNER_QQ, "甲\n\n乙" + TAGS, reply_style="burst")
        self.assertEqual(body, "甲\n\n乙")
        self.assertEqual(self.sender.await_count, 2)
        self.assert_delivered(body)


class ReplyPolicyTest(unittest.TestCase):
    def test_strip_all_markers_but_take_first_hints_and_unique_rules(self):
        reply = parse_reply(
            "你好<s 80,-80,80|开心><s 2,0,0|困><s bad>[VOICE：轻快][voice:困]"
            "[sticker:太阳][sticker:月亮][persona:早睡][rule:早睡][人设：认真][sulk:被忘了]"
        )
        self.assertEqual((reply.text, reply.sticker, reply.voice_emotion), ("你好", "太阳", "轻快"))
        self.assertEqual((reply.emotion.label, reply.emotion.mood, reply.emotion.energy, reply.emotion.closeness),
                         ("开心", 20, -15, 15))
        self.assertEqual((reply.sulk, reply.rules), ("被忘了", ("早睡", "认真")))

    def test_voice_policy_preserves_probability_length_and_unspeakable_filters(self):
        config = TTSConfig(enabled=True, provider="openai", max_chars=10, send_probability=0, proactive_probability=1)

        def choose(raw, *, force=False, proactive=False):
            return should_send_voice(parse_reply(raw), config, force_voice=force, proactive=proactive)

        self.assertFalse(choose("你好[voice]"))
        self.assertTrue(choose("你好[voice]", proactive=True))
        self.assertFalse(choose("你好", proactive=True))
        self.assertFalse(choose("好" * 11 + "[voice]", proactive=True))
        self.assertTrue(choose("好" * 20, force=True))
        self.assertFalse(choose("好" * 21, force=True))
        self.assertFalse(choose("（微笑）", force=True))
