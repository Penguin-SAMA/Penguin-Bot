from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from bot.config_migration import migrate_defaults, sync_defaults


class DefaultMigrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.example = self.root / "config.example.yaml"
        self.example.write_bytes((Path(__file__).resolve().parents[1] / self.example.name).read_bytes())
        self.config = self.root / "config.yaml"
        self.backup = self.root / "config.yaml.bak"
        self.state = self.root / "data/config_defaults.json"
        self.original = (
            'onebot: {owner_qq: [456789], access_token: "user-token"}\r\n'
            'llm: {api_key: "my-secret", model: custom, base_url: "https://example.org"}\r\n'
            'proactive:\r\n'
            '  min_idle_hours: 6  # 保留注释\r\n'
            '  failure_retry_minutes: 9\r\n'
            '  skip_cooldown_minutes: 120\r\n'
            'chat: {reply_style_weights: {one: 0.55, two: 0.5, burst: 0.1, tiny: 0.05}}\r\n'
        ).encode()
        self.config.write_bytes(self.original)

    def release(self, **changes):
        data = yaml.safe_load(self.example.read_bytes())
        for path, value in changes.items():
            *parents, key = path.split("__")
            group = data
            for parent in parents:
                group = group[parent]
            group[key] = value
        self.example.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    def test_bootstrap_mixed_values_and_non_destructive_rerun(self):
        self.assertCountEqual(migrate_defaults(self.root), [
            "proactive.min_idle_hours", "proactive.skip_cooldown_minutes",
        ])
        self.assertEqual(self.backup.read_bytes(), self.original)
        expected = self.original.replace(b"hours: 6 ", b"hours: 0.5 ").replace(b"minutes: 120", b"minutes: 30")
        self.assertEqual(self.config.read_bytes(), expected)
        snapshot = self.state.read_text(encoding="utf-8")
        for secret in ("user-token", "my-secret", "456789", "api_key", "owner_qq"):
            self.assertNotIn(secret, snapshot)
        self.config.write_bytes(self.original)
        self.assertEqual(migrate_defaults(self.root), [])
        self.assertEqual(self.config.read_bytes(), self.original)

    def test_successive_releases_nested_settings_and_custom_value_matching_new_default(self):
        migrate_defaults(self.root)
        self.release(proactive__min_idle_hours=1, proactive__failure_retry_minutes=9,
                     chat__reply_style_weights__one=0.65, chat__reply_style_weights__two=0.2)
        self.assertCountEqual(migrate_defaults(self.root), [
            "proactive.min_idle_hours", "chat.reply_style_weights.one",
        ])
        self.release(proactive__failure_retry_minutes=7, proactive__min_idle_hours=1.5)
        self.assertEqual(migrate_defaults(self.root), ["proactive.min_idle_hours"])
        data = yaml.safe_load(self.config.read_bytes())
        self.assertEqual(data["proactive"]["failure_retry_minutes"], 9)
        self.assertEqual(data["chat"]["reply_style_weights"]["two"], 0.5)
        self.assertEqual(data["chat"]["reply_style_weights"]["one"], 0.65)
        self.assertNotIn("fallback_idle_hours", data["proactive"])

    def test_new_install_does_not_infer_legacy_defaults(self):
        self.assertEqual(migrate_defaults(self.root, fresh=True), [])
        self.assertEqual(self.config.read_bytes(), self.original)
        self.assertFalse(self.backup.exists())
        self.assertTrue(self.state.exists())

    def test_failure_to_write_snapshot_rolls_back_backup_and_config(self):
        self.backup.write_bytes(b"existing backup")
        with patch("bot.config_migration._atomic_json", side_effect=OSError()):
            self.assertFalse(sync_defaults(self.root))
        self.assertEqual(self.config.read_bytes(), self.original)
        self.assertEqual(self.backup.read_bytes(), b"existing backup")
        self.assertFalse(self.state.exists())

    def test_invalid_snapshot_or_config_never_overwrites_user_values(self):
        self.state.parent.mkdir()
        self.state.write_text(json.dumps({"version": 999}), encoding="utf-8")
        self.assertFalse(sync_defaults(self.root))
        self.assertEqual(self.config.read_bytes(), self.original)
        self.state.unlink()
        self.config.write_bytes(b"invalid: [")
        self.assertFalse(sync_defaults(self.root))
        self.assertEqual(self.config.read_bytes(), b"invalid: [")
        self.assertFalse(self.state.exists())

    def test_anchor_is_not_rewritten(self):
        anchored = self.original.replace(b"hours: 6 ", b"hours: &shared 6 ")
        self.config.write_bytes(anchored)
        self.assertFalse(sync_defaults(self.root))
        self.assertEqual(self.config.read_bytes(), anchored)
        self.assertFalse(self.state.exists())
