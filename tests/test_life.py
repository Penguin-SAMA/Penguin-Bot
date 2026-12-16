from __future__ import annotations

import random
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

from bot.config import (
    CalendarConfig,
    LifeConfig,
    PersonaConfig,
    RoutineConfig,
    RoutineSlot,
    TemperamentConfig,
    load_persona,
)
from bot.life import LifeEngine, LifeItem
from bot.memory import MemoryStore
from bot.persona_pack import dump_persona_yaml
from bot.prompt import (
    build_chat_messages,
    build_dynamic_turn_context,
    build_proactive_messages,
    build_static_system_prompt,
    reply_style_instruction,
)
from bot.schemas import LifePlan, LifePlanItem, LifeSummary
from tests.support import ROOT, fresh_dir

PERSONA = PersonaConfig(
    name="测试角色",
    owner_call="你",
    personality=["话少"],
    temperament=TemperamentConfig(
        wake="08:00",
        sleep="23:00",
        procrastination=0.5,
        forgetfulness=0.3,
        chronotype="neutral",
        hobbies=["打游戏", "散步"],
    ),
    routine=RoutineConfig(
        workday=[
            RoutineSlot(time="08:30-12:00", activity="上班", availability="busy"),
            RoutineSlot(time="12:00-13:30", activity="午饭", availability="free"),
            RoutineSlot(time="14:00-18:00", activity="上班", availability="busy"),
            RoutineSlot(time="19:00-23:00", activity="自由时间", availability="free"),
        ],
        weekend=[
            RoutineSlot(time="10:00-12:00", activity="赖床", availability="free"),
            RoutineSlot(time="14:00-22:00", activity="自由时间", availability="free"),
        ],
        named_holidays={
            "春节": [RoutineSlot(time="10:00-12:00", activity="年饭", availability="busy")],
        },
    ),
)


class LifeTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = fresh_dir(f"life_{self._testMethodName}")
        self.store = MemoryStore(self.tmp / "bot.db")
        self.store.add_message("1", "user", "在吗")
        self.engine = LifeEngine(
            self.store,
            LifeConfig(enabled=True, day_rollover_hour=4, plan_lead_minutes=15, summary_delay_minutes=30),
            CalendarConfig(),
            persona_provider=lambda: PERSONA,
            persona_id_provider=lambda: "p1",
            owner_ids=lambda: [1],
            owner_uid=lambda qq: str(qq),
            rng=random.Random(7),
        )

    def tearDown(self) -> None:
        self.store.close()

    def _plan(self, day: str, now: datetime, items: list[LifePlanItem]) -> None:
        claimed = self.engine.claim_plan(now)
        self.assertIsNotNone(claimed)
        assert claimed is not None
        self.assertTrue(self.engine.finish_plan("p1", claimed.day, LifePlan(items=items), now))


class CalendarAndDayTest(LifeTestBase):
    def test_day_kind_precedence_and_ranges(self) -> None:
        engine = LifeEngine(
            self.store,
            LifeConfig(enabled=True),
            CalendarConfig(holidays=["2026-10-01..2026-10-03"], makeup_workdays=["2026-10-04"]),
            persona_provider=lambda: PERSONA,
            persona_id_provider=lambda: "p1",
            owner_ids=lambda: [1],
            owner_uid=lambda qq: str(qq),
        )
        self.assertEqual(engine.day_kind("2026-10-01"), "holiday")
        self.assertEqual(engine.day_kind("2026-10-04"), "workday")  # 调休优先
        self.assertEqual(engine.day_kind("2026-10-03"), "holiday")
        self.assertEqual(engine.day_kind("2026-10-10"), "weekend")
        self.assertEqual(engine.day_kind("2026-10-12"), "workday")

    def test_rollover_keeps_late_night_in_previous_day(self) -> None:
        self.assertEqual(self.engine.resolve_day(datetime(2026, 12, 8, 3, 59)), "2026-12-07")
        self.assertEqual(self.engine.resolve_day(datetime(2026, 12, 8, 4, 0)), "2026-12-08")

    def test_day_creation_uses_previous_sleep_delay(self) -> None:
        first = self.engine.ensure_day(datetime(2026, 12, 7, 9, 0))
        self.engine.store.update_day("p1", first.day, sleep_delay_min=120, updated_at=datetime(2026, 12, 7, 23, 0))
        next_day = self.engine.ensure_day(datetime(2026, 12, 8, 5, 0))
        self.assertEqual(next_day.day, "2026-12-08")
        self.assertGreaterEqual(next_day.wake_at, datetime(2026, 12, 8, 8, 0) + timedelta(minutes=30))
        self.assertLess(next_day.restedness, 1.0)

    def test_named_holiday_uses_specific_routine(self) -> None:
        engine = LifeEngine(
            self.store,
            LifeConfig(enabled=True),
            CalendarConfig(holiday_names={"春节": ["2027-02-06..2027-02-08"]}),
            persona_provider=lambda: PERSONA,
            persona_id_provider=lambda: "p1",
            owner_ids=lambda: [1],
            owner_uid=lambda qq: str(qq),
        )
        self.assertEqual(engine.day_kind("2027-02-06"), "holiday")
        self.assertEqual(engine.day_profile("2027-02-06"), "春节")
        self.assertEqual(engine.day_label("2027-02-06"), "春节")
        self.assertEqual([slot.activity for slot in engine.routine_slots("2027-02-06")], ["年饭"])
        self.assertEqual(engine.day_label("2027-02-10"), "工作日")


class PlanExecutionTest(LifeTestBase):
    def test_anchor_is_completed_and_plan_is_idempotent(self) -> None:
        now = datetime(2026, 12, 7, 8, 10)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="上班", start="9:00", end="12:00", kind="work", availability="busy"),
            LifePlanItem(title="午饭", start="12:00", end="13:00", kind="routine", availability="free"),
        ])
        self.assertFalse(self.engine.claim_plan(now))
        self.assertFalse(self.engine.finish_plan("p1", "2026-12-07", LifePlan(items=[]), now))

        later = datetime(2026, 12, 7, 12, 5)
        with patch.object(self.engine, "snapshot", wraps=self.engine.snapshot) as build_snapshot:
            self.engine.tick(later)
            build_snapshot.assert_not_called()
        snapshot = self.engine.snapshot(later)
        statuses = {item.title: item.status for item in snapshot.items}
        self.assertEqual(statuses["上班"], "done")
        self.assertEqual(snapshot.completed_today, 1)

    def test_discretionary_can_postpone_then_skip(self) -> None:
        now = datetime(2026, 12, 7, 13, 0)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="收拾房间", start="14:00", end="15:00", kind="chore", availability="free"),
        ])
        snapshot = self.engine.snapshot(datetime(2026, 12, 7, 14, 1))
        item = next(candidate for candidate in snapshot.items if candidate.title == "收拾房间")
        day = self.engine.ensure_day(datetime(2026, 12, 7, 14, 1))
        self.engine.rng = Mock()
        self.engine.rng.random.side_effect = [0.99, 0.99]
        self.engine.rng.randint.return_value = 30
        event = self.engine._roll_discretionary(day, item, datetime(2026, 12, 7, 14, 1))
        self.assertEqual(event.kind, "postponed")
        refreshed = next(
            candidate for candidate in self.engine.summary_items(day.day) if candidate.id == item.id
        )
        self.assertEqual(refreshed.attempts, 1)
        self.assertGreater(refreshed.planned_start, item.planned_start)

        self.engine.rng.random.side_effect = [0.99, 0.0]
        event = self.engine._roll_discretionary(day, refreshed, datetime(2026, 12, 7, 14, 40))
        self.assertEqual(event.kind, "skipped")

    def test_invalid_plan_falls_back_to_routine(self) -> None:
        now = datetime(2026, 12, 7, 9, 0)
        claimed = self.engine.claim_plan(now)
        assert claimed is not None
        # 空计划会被视为无效，改用作息模板兜底
        ok = self.engine.finish_plan("p1", claimed.day, LifePlan(items=[]), now)
        self.assertTrue(ok)
        items = self.engine.summary_items(claimed.day)
        self.assertTrue(items)
        self.assertTrue(all(item.kind == "routine" for item in items))

    def test_old_plan_notes_are_ignored_and_promises_are_filtered(self) -> None:
        now = datetime(2026, 12, 7, 9)
        plan = LifePlan.model_validate({
            "items": [
                {"title": "模型编的约定", "kind": "promise", "start": "12:00", "end": "13:00"},
                {"title": "午饭", "start": "12:00", "end": "13:00"},
            ],
            "wake_note": "起晚了", "shareable": "午饭", "mood_note": "有点累",
        })
        self.assertEqual(set(plan.model_dump()), {"items"})
        self.assertEqual(set(LifePlan.model_json_schema()["properties"]), {"items"})
        self._plan("2026-12-07", now, plan.items)
        self.assertEqual([item.title for item in self.engine.summary_items("2026-12-07")], ["午饭"])

    def test_impulse_is_recorded_and_deduplicated(self) -> None:
        now = datetime(2026, 12, 7, 13, 35)
        self._plan("2026-12-07", now, [])
        self.engine.rng = Mock()
        self.engine.rng.random.return_value = 0.0
        self.engine.rng.choice.return_value = "打游戏"
        self.engine.rng.randint.return_value = 30
        item = self.engine._maybe_impulse(self.engine.ensure_day(now), now)
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item.kind, "impulse")
        self.assertEqual(item.title, "打游戏")

    def test_study_is_skipped_when_lazy(self) -> None:
        now = datetime(2026, 12, 7, 13, 0)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="写作业", start="14:00", end="15:00", kind="study", availability="busy"),
        ])
        self.engine._personality_provider = lambda: {"laziness": 100}
        self.engine._maybe_impulse = lambda day, now: None
        self.engine.rng = Mock()
        self.engine.rng.random.return_value = 0.0
        tick = self.engine.tick(datetime(2026, 12, 7, 15, 1))
        items = self.engine.summary_items("2026-12-07")
        self.assertEqual(items[0].status, "skipped")
        self.assertTrue(any(event.kind == "skipped" and event.item.title == "写作业" for event in tick.events))

    def test_study_is_completed_when_laziness_low(self) -> None:
        now = datetime(2026, 12, 7, 13, 0)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="复习", start="14:00", end="15:00", kind="study", availability="busy"),
        ])
        self.engine._personality_provider = lambda: {"laziness": 0}
        self.engine._maybe_impulse = lambda day, now: None
        self.engine.rng = Mock()
        self.engine.rng.random.return_value = 0.99
        self.engine.tick(datetime(2026, 12, 7, 15, 1))
        self.assertEqual(self.engine.summary_items("2026-12-07")[0].status, "done")

    def test_laziness_delays_wake_up(self) -> None:
        low_store = MemoryStore(self.tmp / "low.db")
        high_store = MemoryStore(self.tmp / "high.db")
        try:
            low = LifeEngine(
                low_store, LifeConfig(enabled=True), CalendarConfig(),
                persona_provider=lambda: PERSONA, persona_id_provider=lambda: "p1",
                owner_ids=lambda: [1], owner_uid=lambda qq: str(qq),
                personality_provider=lambda: {"laziness": 0}, rng=random.Random(3),
            )
            high = LifeEngine(
                high_store, LifeConfig(enabled=True), CalendarConfig(),
                persona_provider=lambda: PERSONA, persona_id_provider=lambda: "p1",
                owner_ids=lambda: [1], owner_uid=lambda qq: str(qq),
                personality_provider=lambda: {"laziness": 100}, rng=random.Random(3),
            )
            low_day = low.ensure_day(datetime(2026, 12, 7, 5, 0))
            high_day = high.ensure_day(datetime(2026, 12, 7, 5, 0))
            self.assertGreater(high_day.wake_at, low_day.wake_at)
        finally:
            low_store.close()
            high_store.close()

    def test_personality_affects_proactive_chance_multiplier(self) -> None:
        self.engine._personality_provider = lambda: {"sociability": 100, "clinginess": 100}
        self.assertGreaterEqual(self.engine._proactive_multiplier(), 1.5)
        self.engine._personality_provider = lambda: {"sociability": 0, "clinginess": 0}
        self.assertLessEqual(self.engine._proactive_multiplier(), 0.5)


class SummaryTest(LifeTestBase):
    def test_summary_saved_once_and_visible(self) -> None:
        now = datetime(2026, 12, 7, 8, 30)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="上班", start="9:00", end="12:00", kind="work"),
        ])
        due = datetime(2026, 12, 7, 23, 40)
        claimed = self.engine.claim_summary(due)
        self.assertIsNotNone(claimed)
        assert claimed is not None
        summary = LifeSummary(
            diary="今天上班，晚上有点困。", highlights=["上班"], tomorrow_intent=["早点睡"],
            self_memories=[],
        )
        self.assertTrue(self.engine.save_summary("p1", claimed.day, summary, due))
        self.assertIsNone(self.engine.claim_summary(due))
        self.assertIn("今天上班", self.engine.format_diary(None, due))

    def test_summary_falls_back_after_repeated_failures(self) -> None:
        now = datetime(2026, 12, 7, 8, 30)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="上班", start="9:00", end="12:00", kind="work"),
        ])
        due = datetime(2026, 12, 7, 23, 40)
        self.engine.tick(datetime(2026, 12, 7, 12, 5))
        claimed = self.engine.claim_summary(due)
        assert claimed is not None
        self.engine.store.update_day("p1", claimed.day, summary_attempts=3)
        self.engine.fail_summary("p1", claimed.day, due)
        summary = self.engine.store.get_summary("p1", claimed.day)
        self.assertIsNotNone(summary)
        self.assertIn("上班", summary["diary"])

    def test_next_morning_catches_up_yesterdays_summary(self) -> None:
        now = datetime(2026, 12, 7, 8, 30)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="上班", start="9:00", end="12:00", kind="work"),
        ])
        tick = self.engine.tick(datetime(2026, 12, 8, 9, 0))
        self.assertTrue(tick.summary_needed)
        self.assertEqual(tick.summary_day, "2026-12-07")
        claimed = self.engine.claim_summary(datetime(2026, 12, 8, 9, 0), "2026-12-07")
        self.assertIsNotNone(claimed)


class ProactiveAndPromptTest(LifeTestBase):
    def test_event_affection_and_increasing_idle_chance(self) -> None:
        now = datetime(2026, 12, 7, 19, 30)
        self._plan("2026-12-07", now, [])
        snapshot = self.engine.snapshot(now)
        self.engine.rng = Mock()
        self.engine.config.proactive_chance_per_check = 0.05
        self.engine._proactive_multiplier = Mock(return_value=1.0)

        def decide(hours=0.5, **kwargs):
            return self.engine.proactive_opportunity(
                now, now - timedelta(hours=hours), sent_today=0, max_daily=5, min_idle_hours=0.5,
                quiet=False, snapshot=snapshot, **kwargs,
            )

        self.engine.rng.random.return_value = 0.08
        self.assertIsNone(decide())
        self.assertIsNotNone(decide(3))
        snapshot.last_completed = Mock(actual_end=now - timedelta(minutes=3), title="画画")
        self.assertIn("画画", decide())
        self.assertIsNone(decide(last_contact=now - timedelta(minutes=1)))
        snapshot.last_completed = None
        self.engine.rng.random.side_effect = [0.01, 0.99]
        self.assertIn("想 TA", decide(mood=90, closeness=90))
        self.assertIsNone(decide(hours=0.49))
        snapshot.availability = "busy"
        self.assertIsNone(decide(hours=10))

    def test_proactive_requires_awake_free_and_idle(self) -> None:
        now = datetime(2026, 12, 7, 19, 30)
        self._plan("2026-12-07", now, [])
        self.engine.rng = Mock()
        self.engine.rng.random.return_value = 0.0
        reason = self.engine.proactive_opportunity(
            now, now - timedelta(hours=8), sent_today=0, max_daily=2, min_idle_hours=6, quiet=False,
        )
        self.assertIsNotNone(reason)
        self.assertIn("现在", reason or "")
        self.assertIsNone(self.engine.proactive_opportunity(
            now, now - timedelta(hours=8), sent_today=2, max_daily=2, min_idle_hours=6, quiet=False,
        ))
        self.assertIsNone(self.engine.proactive_opportunity(
            datetime(2026, 12, 7, 23, 30), now - timedelta(hours=8),
            sent_today=0, max_daily=2, min_idle_hours=6, quiet=False,
        ))

    def test_prompt_contains_routine_and_style_instruction(self) -> None:
        static = build_static_system_prompt(PERSONA, [], [], True, True, [])
        self.assertIn("你的日常作息", static)
        self.assertIn("上班", static)
        self.assertIn("不要主动汇报行程", static)
        self.assertIn("不要主动说自己困了", static)
        tiny = reply_style_instruction("tiny")
        self.assertIsNotNone(tiny)
        self.assertNotIn("困", tiny)
        ctx = build_dynamic_turn_context([], [], None, None, datetime(2026, 12, 7, 10, 0), life_context="你此刻：上班。")
        self.assertIn("你此刻：上班", ctx)
        history = [__import__("bot.memory", fromlist=["ChatMessage"]).ChatMessage(
            1, "u", "user", "在吗", datetime(2026, 12, 7, 10, 0), False,
        )]
        messages = build_chat_messages(
            static, ctx, history, [], cache_layout=True, turn_instruction=reply_style_instruction("one"),
        )
        self.assertTrue(messages[-1]["content"].endswith("【本轮要求】这一轮尽量只回一句话，一条消息发完；不要换行分条。"))
        proactive = build_proactive_messages(static, ctx, None, "你现在刚下班")
        self.assertIn("你现在刚下班", proactive[-1]["content"])

    def test_persona_pack_roundtrip_preserves_life_settings(self) -> None:
        path = self.tmp / "persona.yaml"
        path.write_text(dump_persona_yaml(PERSONA), encoding="utf-8")
        loaded = load_persona(path)
        self.assertEqual(loaded.temperament.wake, "08:00")
        self.assertEqual(loaded.routine.workday[0].activity, "上班")
        self.assertEqual(loaded.routine.weekend[1].availability, "free")


class BehaviorAndWishTest(LifeTestBase):
    def _insert_item(self, day: str, seq: int, status: str, kind: str = "chore") -> None:
        self.engine.store.insert_item(LifeItem(
            id=0, persona_id="p1", day=day, seq=seq, kind=kind, title=f"事项{seq}",
            planned_start=datetime(2026, 12, 7, 9, 0), planned_end=datetime(2026, 12, 7, 10, 0),
            availability="free", status=status, attempts=0,
            actual_start=None, actual_end=None, note="",
        ))

    def test_behavior_traits_learn_from_history_and_clamp(self) -> None:
        base = self.engine.effective_traits(datetime(2026, 12, 7, 12, 0))
        self.assertAlmostEqual(base.procrastination, PERSONA.temperament.procrastination)
        for seq in range(6):
            self._insert_item("2026-12-06", seq, "skipped")
        learned = self.engine.effective_traits(datetime(2026, 12, 7, 12, 0))
        self.assertGreater(learned.procrastination, base.procrastination)
        self.assertGreater(learned.forgetfulness, base.forgetfulness)
        self.assertLessEqual(learned.procrastination, 0.9)
        self.assertLessEqual(learned.forgetfulness, 0.6)

        day = self.engine.ensure_day(datetime(2026, 12, 7, 12, 0))
        self.engine.store.update_day("p1", day.day, sleep_delay_min=120, sleep_decided=1)
        night = self.engine.effective_traits(datetime(2026, 12, 7, 12, 0))
        self.assertGreater(night.night_owl_probability, base.night_owl_probability)
        self.assertGreater(night.avg_sleep_delay, 0)

    def test_wishes_can_be_added_completed_deleted(self) -> None:
        now = datetime(2026, 12, 7, 12, 0)
        wish_id = self.engine.add_wish("周末去吃拉面", now)
        self.assertIsNotNone(wish_id)
        self.assertIsNone(self.engine.add_wish("周末去吃拉面", now))
        text = self.engine.format_wishes(now)
        self.assertIn("周末去吃拉面", text)
        assert wish_id is not None
        self.assertTrue(self.engine.complete_wish(wish_id, now))
        self.assertFalse(self.engine.complete_wish(wish_id, now))
        self.assertIn("最近完成", self.engine.format_wishes(now))
        self.assertTrue(self.engine.delete_wish(wish_id))
        self.assertNotIn("周末去吃拉面", self.engine.format_wishes(now))

    def test_summary_wishes_are_saved(self) -> None:
        now = datetime(2026, 12, 7, 8, 30)
        self._plan("2026-12-07", now, [
            LifePlanItem(title="上班", start="9:00", end="12:00", kind="work"),
        ])
        due = datetime(2026, 12, 7, 23, 40)
        claimed = self.engine.claim_summary(due)
        assert claimed is not None
        summary = LifeSummary(
            diary="今天上班。", highlights=[], tomorrow_intent=[], wishes=["这周去看海"], self_memories=[],
        )
        self.assertTrue(self.engine.save_summary("p1", claimed.day, summary, due))
        self.assertEqual([item["content"] for item in self.engine.open_wishes()], ["这周去看海"])

    def test_plan_prompt_includes_holiday_traits_and_wishes(self) -> None:
        from bot.prompt import build_life_plan_messages

        messages = build_life_plan_messages(
            PERSONA, "holiday", datetime(2027, 2, 6, 9, 0),
            day_label="春节", procrastination=0.5, forgetfulness=0.2, night_owl=0.45,
            personality={"laziness": 72, "sociability": 40},
            wishes=[{"id": 1, "content": "去吃拉面"}],
        )
        content = messages[1]["content"]
        self.assertIn("春节", content)
        self.assertIn("年饭", content)
        self.assertIn("这周想做的事", content)
        self.assertIn("去吃拉面", content)
        self.assertIn("拖延 50%", content)
        self.assertIn("人格倾向", content)
        self.assertIn("懒惰 72", content)
        self.assertIn("study", messages[0]["content"])


class DeepSleepTest(LifeTestBase):
    def _engine(self, **overrides) -> LifeEngine:
        life = {"enabled": True, "deep_sleep_enabled": True, **overrides}
        return LifeEngine(
            self.store,
            LifeConfig(**life),
            CalendarConfig(),
            persona_provider=lambda: PERSONA,
            persona_id_provider=lambda: "p1",
            owner_ids=lambda: [1],
            owner_uid=lambda qq: str(qq),
            rng=random.Random(7),
        )

    def test_deep_sleep_only_inside_window_while_asleep(self) -> None:
        engine = self._engine()
        self.assertFalse(engine.in_deep_sleep(datetime(2026, 12, 7, 23, 30)))
        self.assertTrue(engine.in_deep_sleep(datetime(2026, 12, 8, 1, 30)))
        self.assertTrue(engine.in_deep_sleep(datetime(2026, 12, 8, 5, 0)))
        self.assertFalse(engine.in_deep_sleep(datetime(2026, 12, 8, 6, 0)))
        self.assertFalse(engine.in_deep_sleep(datetime(2026, 12, 8, 0, 30)))
        self.assertIn("当前生效中", engine.format_status(datetime(2026, 12, 8, 2, 0)))

    def test_window_may_cross_midnight(self) -> None:
        engine = self._engine(deep_sleep_start="23:30", deep_sleep_end="02:00")
        self.assertTrue(engine.in_deep_sleep(datetime(2026, 12, 7, 23, 45)))
        self.assertTrue(engine.in_deep_sleep(datetime(2026, 12, 8, 1, 0)))
        self.assertFalse(engine.in_deep_sleep(datetime(2026, 12, 8, 2, 30)))

    def test_awake_or_disabled_never_deep_sleeps(self) -> None:
        awake = self._engine(deep_sleep_start="10:00", deep_sleep_end="12:00")
        self.assertFalse(awake.in_deep_sleep(datetime(2026, 12, 7, 11, 0)))
        self.assertFalse(self._engine(deep_sleep_enabled=False).in_deep_sleep(datetime(2026, 12, 8, 2, 0)))
        self.assertFalse(self._engine(enabled=False).in_deep_sleep(datetime(2026, 12, 8, 2, 0)))

    def test_deep_sleep_clock_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            LifeConfig(deep_sleep_start="03:00", deep_sleep_end="03:00")
        with self.assertRaises(ValueError):
            LifeConfig(deep_sleep_start="25:00")


class PersonaValidationTest(unittest.TestCase):
    def test_routine_overlap_and_window_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RoutineConfig(workday=[
                RoutineSlot(time="09:00-12:00", activity="上班"),
                RoutineSlot(time="11:00-13:00", activity="午饭"),
            ])
        with self.assertRaises(ValueError):
            PersonaConfig(
                name="x",
                temperament=TemperamentConfig(wake="08:00", sleep="23:00"),
                routine=RoutineConfig(workday=[RoutineSlot(time="06:00-07:00", activity="太早")]),
            )

    def test_life_schema_tolerates_string_arrays(self) -> None:
        plan = LifePlan.model_validate({"items": [], "shareable": "收拾了房间"})
        self.assertEqual(plan.items, [])
        summary = LifeSummary.model_validate({
            "diary": ["今天上班", "晚上有点困"], "highlights": "上班",
            "tomorrow_intent": "早点睡", "self_memories": [],
        })
        self.assertIn("今天上班", summary.diary)
        self.assertEqual(summary.highlights, ["上班"])
        self.assertEqual(summary.tomorrow_intent, ["早点睡"])
