from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock

from bot.config import DispositionConfig, PersonaConfig, PersonalityConfig, load_persona
from bot.memory import MemoryStore
from bot.persona_pack import dump_persona_yaml
from bot.personality import AXES, PersonalityManager, extract_and_strip_sulk_tag
from bot.prompt import build_static_system_prompt
from tests.support import ROOT, fresh_dir

PERSONA = PersonaConfig(
    name="测试角色",
    disposition=DispositionConfig(
        laziness=55, sociability=60, imagination=45,
        agreeableness=65, temper=30, clinginess=60,
    ),
)


class PersonalityTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = fresh_dir(f"personality_{self._testMethodName}")
        self.store = MemoryStore(self.tmp / "bot.db")
        self.config = PersonalityConfig(enabled=True)
        self.manager = PersonalityManager(
            self.store.conn,
            self.config,
            persona_provider=lambda: PERSONA,
            persona_id_provider=lambda: "p1",
        )

    def tearDown(self) -> None:
        self.store.close()


class PersonalityScoreTest(PersonalityTestBase):
    def test_defaults_come_from_disposition(self) -> None:
        values = self.manager.scores(datetime(2026, 12, 7, 10, 0))
        self.assertEqual(set(values), set(AXES))
        self.assertEqual(values["laziness"], 55)
        self.assertEqual(values["sociability"], 60)

    def test_apply_respects_daily_cap_and_clamps(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.assertEqual(self.manager.apply("laziness", 10, "测试", now), 5.0)
        self.assertEqual(self.manager.apply("laziness", 10, "继续", now), 0.0)
        self.assertEqual(self.manager.scores(now)["laziness"], 60.0)
        self.assertEqual(self.manager.apply("laziness", -100, "反向", now), 0.0)

    def test_daily_reversion_runs_once_and_is_not_capped(self) -> None:
        self.manager.config.daily_reversion = 0.1
        day1 = datetime(2026, 12, 7, 10, 0)
        day2 = datetime(2026, 12, 8, 10, 0)
        self.manager.store.set_score("p1", "laziness", 100, day1)
        first = self.manager.scores(day1)["laziness"]
        self.assertAlmostEqual(first, 95.5)
        self.assertEqual(self.manager.scores(day1)["laziness"], first)
        second = self.manager.scores(day2)["laziness"]
        self.assertAlmostEqual(second, 95.5 + (55 - 95.5) * 0.1, places=3)

    def test_reset_restores_base(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.apply("sociability", -5, "测试", now)
        self.manager.reset(now)
        self.assertEqual(self.manager.scores(now)["sociability"], 60)

    def test_disabled_does_nothing(self) -> None:
        manager = PersonalityManager(
            self.store.conn,
            PersonalityConfig(enabled=False),
            persona_provider=lambda: PERSONA,
            persona_id_provider=lambda: "p1",
        )
        now = datetime(2026, 12, 7, 10, 0)
        self.assertIsNone(manager.prompt_context("u", now))
        self.assertEqual(manager.apply("laziness", 5, "测试", now), 0.0)
        self.assertEqual(manager.adjust_style("burst"), "burst")


class PersonalityDisplayTest(PersonalityTestBase):
    def test_mbti_mapping(self) -> None:
        self.assertEqual(self.manager.mbti({
            "laziness": 55, "sociability": 60, "imagination": 45,
            "agreeableness": 65, "temper": 30, "clinginess": 60,
        }), "ESFP")
        self.assertEqual(self.manager.mbti({
            "laziness": 20, "sociability": 20, "imagination": 80,
            "agreeableness": 20, "temper": 80, "clinginess": 20,
        }), "INTJ")

    def test_prompt_context_is_descriptive_and_short(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.store.set_score("p1", "laziness", 85, now)
        self.manager.store.set_score("p1", "sociability", 20, now)
        self.manager.store.set_score("p1", "imagination", 90, now)
        self.manager.store.set_score("p1", "agreeableness", 20, now)
        context = self.manager.prompt_context("u", now)
        assert context is not None
        self.assertIn("懒", context)
        self.assertIn("话少", context)
        self.assertIn("脑洞", context)
        self.assertLessEqual(len(context.splitlines()), 3)
        self.assertNotIn("85", context)

    def test_report_contains_axes_mbti_and_recent_changes(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.apply("temper", 2, "被气到", now)
        report = self.manager.format_report(now)
        for label in ("懒惰", "外向", "想象力", "温和", "脾气", "黏人", "MBTI", "最近变化"):
            self.assertIn(label, report)
        self.assertIn("被气到", report)

    def test_style_bias(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.store.set_score("p1", "laziness", 90, now)
        rng = Mock()
        rng.random.return_value = 0.1
        self.assertEqual(self.manager.adjust_style("two", rng=rng), "one")
        self.manager.store.set_score("p1", "laziness", 50, now)
        self.manager.store.set_score("p1", "sociability", 90, now)
        rng.random.return_value = 0.1
        self.assertEqual(self.manager.adjust_style("one", rng=rng), "two")

    def test_life_events_update_laziness(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.apply_life_event("skipped", "study", now)
        self.assertEqual(self.manager.scores(now)["laziness"], 56.5)
        self.manager.apply_life_event("done", "chore", now)
        self.assertEqual(self.manager.scores(now)["laziness"], 56.0)
        self.manager.apply_life_event("sleep_delay", "", now, "90min")
        self.assertEqual(self.manager.scores(now)["laziness"], 56.5)
        self.manager.apply_life_event("skipped", "work", now)
        self.assertEqual(self.manager.scores(now)["laziness"], 56.5)

    def test_summary_deltas_are_clamped_and_gated(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.apply_summary_deltas([
            {"axis": "laziness", "delta": 2.0, "reason": "今天很摆"},
            {"axis": "sociability", "delta": 2.0, "reason": "聊得开心"},
            {"axis": "unknown", "delta": 2.0, "reason": "忽略"},
        ], now)
        values = self.manager.scores(now)
        self.assertEqual(values["laziness"], 55.5)  # 懒惰最多 ±0.5
        self.assertEqual(values["sociability"], 62.0)
        self.manager.config.update_from_summary = False
        self.manager.apply_summary_deltas([{"axis": "temper", "delta": 2.0}], now)
        self.assertEqual(self.manager.scores(now)["temper"], 30)

    def test_proactive_multiplier(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.config.daily_reversion = 0
        self.assertAlmostEqual(self.manager.proactive_multiplier(now), 1.1)
        self.manager.store.set_score("p1", "sociability", 100, now)
        self.manager.store.set_score("p1", "clinginess", 100, now)
        self.assertGreaterEqual(self.manager.proactive_multiplier(now), 1.5)

    def test_persona_pack_roundtrip_preserves_disposition(self) -> None:
        path = self.tmp / "persona.yaml"
        path.write_text(dump_persona_yaml(PERSONA), encoding="utf-8")
        loaded = load_persona(path)
        self.assertEqual(loaded.disposition.laziness, 55)
        self.assertEqual(loaded.disposition.temper, 30)

    def test_disposition_validation(self) -> None:
        with self.assertRaises(ValueError):
            DispositionConfig(laziness=101)


class SulkTest(PersonalityTestBase):
    def test_sulk_tag_parsing(self) -> None:
        self.assertEqual(
            extract_and_strip_sulk_tag("哼 [sulk:答应了又反悔]"),
            ("哼", "答应了又反悔"),
        )
        self.assertEqual(extract_and_strip_sulk_tag("普通回复"), ("普通回复", None))
        self.assertEqual(extract_and_strip_sulk_tag("[生气]"), ("", None))

    def test_emotion_fallback_triggers_only_when_very_upset(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.assertEqual(self.manager.maybe_trigger_from_emotion("u", "平静", 10, now), 0.0)
        self.assertEqual(self.manager.maybe_trigger_from_emotion("u", "生气", 60, now), 0.0)
        self.assertGreater(self.manager.maybe_trigger_from_emotion("u", "生气", 10, now), 0.0)

    def test_user_text_fallback(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.assertEqual(self.manager.maybe_trigger_from_user_text("u", "今天吃什么", now), 0.0)
        self.assertGreater(self.manager.maybe_trigger_from_user_text("u", "我不想理你了", now), 0.0)
        self.assertEqual(self.manager.maybe_trigger_from_user_text("u", "你根本不在乎我", now), 0.0)

    def test_trigger_and_prompt(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.config.sulk_grace_hours = 48
        sulk = self.manager.trigger_sulk("u", "答应了又反悔", now)
        self.assertGreater(sulk, 30)
        score, reason = self.manager.sulk_state("u", now)
        self.assertEqual(score, sulk)
        self.assertEqual(reason, "答应了又反悔")
        self.assertTrue(self.manager.suppresses_proactive("u", now))
        context = self.manager.prompt_context("u", now)
        assert context is not None
        self.assertIn("生", context)
        self.assertEqual(self.manager.adjust_style("burst", user_id="u", now=now), "one")

    def test_comfort_reduces_and_clears(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.trigger_sulk("u", "被忽略了", now)
        changed, cleared = self.manager.comfort("u", "对不起，我错了", now)
        self.assertTrue(changed)
        self.assertTrue(cleared)
        self.assertEqual(self.manager.sulk_state("u", now), (0.0, ""))
        self.assertFalse(self.manager.suppresses_proactive("u", now))

        self.manager.trigger_sulk("u", "被忽略了", now)
        changed, cleared = self.manager.comfort("u", "怎么啦", now)
        self.assertTrue(changed)
        self.assertFalse(cleared)
        self.assertGreater(self.manager.sulk_state("u", now)[0], 0)

    def test_sulk_decays_over_time(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        initial = self.manager.trigger_sulk("u", "被忽略了", now)
        row = self.manager.store.get_relationship("p1", "u")
        for hours in (6, 8, 9, 10, 48):
            with self.subTest(hours=hours):
                later = now + timedelta(hours=hours)
                self.manager.format_sulk("u", later)
                self.manager.suppresses_proactive("u", later)
                score = max(0, initial - max(0, hours - 6) * 2)
                self.assertEqual(self.manager.sulk_state("u", later), (score, "被忽略了" if score else ""))
                self.assertEqual(self.manager.store.get_relationship("p1", "u"), row)

    def test_report_and_reset_show_sulk(self) -> None:
        now = datetime(2026, 12, 7, 10, 0)
        self.manager.trigger_sulk("u", "被忽略了", now)
        report = self.manager.format_report(now, "u")
        self.assertIn("怒气", report)
        self.manager.reset(now, "u")
        self.assertEqual(self.manager.sulk_state("u", now), (0.0, ""))

    def test_static_prompt_includes_sulk_rule_only_when_enabled(self) -> None:
        without = build_static_system_prompt(PERSONA, [], [], True, True, [])
        with_rule = build_static_system_prompt(
            PERSONA, [], [], True, True, [], enable_personality=True,
        )
        self.assertNotIn("[sulk:", without)
        self.assertIn("[sulk:", with_rule)


class PersonalityRuntimePromptTest(PersonalityTestBase):
    def test_prompt_context_flows_into_dynamic_context(self) -> None:
        from bot.prompt import build_dynamic_turn_context

        now = datetime(2026, 12, 7, 10, 0)
        context = self.manager.prompt_context("u", now)
        dynamic = build_dynamic_turn_context(
            [], [], None, None, now, personality_context=context,
        )
        if context:
            self.assertTrue(any(line in dynamic for line in context.splitlines()))

    def test_real_persona_has_disposition(self) -> None:
        persona = load_persona(ROOT / "persona.example.yaml")
        self.assertEqual(len(persona.disposition.values()), 6)
