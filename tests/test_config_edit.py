from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from bot.config import load_config
from bot.config_edit import ConfigEditError, set_section_flag, set_section_flags
from tests.support import fresh_dir, write_config


class ConfigEditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = fresh_dir(f"config_edit_{self._testMethodName}")

    def test_add_missing_section_and_backup(self) -> None:
        path = write_config(self.tmp)
        set_section_flag(path, "life", "enabled", True)
        text = path.read_text(encoding="utf-8")
        self.assertIn("life:", text)
        self.assertTrue(load_config(path).life.enabled)
        self.assertTrue(path.with_suffix(".yaml.bak").is_file())

    def test_update_existing_section_preserves_comment(self) -> None:
        path = write_config(self.tmp)
        text = path.read_text(encoding="utf-8")
        text = text.replace("chat:", "life:\n  enabled: false  # 保持注释\n\nchat:", 1)
        path.write_text(text, encoding="utf-8")
        set_section_flag(path, "life", "enabled", True)
        updated = path.read_text(encoding="utf-8")
        self.assertIn("enabled: true  # 保持注释", updated)
        self.assertTrue(load_config(path).life.enabled)

    def test_invalid_config_is_not_replaced(self) -> None:
        path = self.tmp / "config.yaml"
        original = "onebot: {}\n"
        path.write_text(original, encoding="utf-8")
        with self.assertRaises(ConfigEditError):
            set_section_flag(path, "life", "enabled", True)
        self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_no_change_does_not_write_backup(self) -> None:
        path = write_config(self.tmp, life={"enabled": False})
        set_section_flag(path, "life", "enabled", False)
        self.assertFalse(path.with_suffix(".yaml.bak").exists())

    def test_batch_keeps_exact_pre_batch_backup_and_unrelated_settings(self) -> None:
        path = write_config(self.tmp)
        original = path.read_text(encoding="utf-8").replace(
            "chat:", "life: {enabled: false, retention_days: 42}  # custom\nchat:", 1
        ).replace("\n", "\r\n").encode()
        path.write_bytes(original)
        edits = {("life", "enabled"): True, ("personality", "enabled"): True}
        set_section_flags(path, edits)
        config = load_config(path)
        self.assertTrue(config.life.enabled and config.personality.enabled)
        self.assertEqual(config.life.retention_days, 42)
        self.assertIn(b"# custom\r\n", path.read_bytes())
        self.assertEqual(path.with_suffix(".yaml.bak").read_bytes(), original)
        set_section_flags(path, edits)
        self.assertEqual(path.with_suffix(".yaml.bak").read_bytes(), original)

    def test_invalid_last_edit_changes_neither_file_nor_backup(self) -> None:
        path = write_config(self.tmp)
        original = path.read_bytes()
        backup = path.with_suffix(".yaml.bak")
        backup.write_bytes(b"previous")
        with self.assertRaises(ConfigEditError):
            set_section_flags(path, {("life", "enabled"): True, ("tts", "enabled"): True})
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(backup.read_bytes(), b"previous")

    def test_failed_config_replace_does_not_consume_previous_backup(self) -> None:
        path = write_config(self.tmp)
        backup = path.with_suffix(".yaml.bak")
        backup.write_bytes(b"older backup")
        before = path.read_bytes()
        replace = Path.replace

        def fail_target(source, dest):
            if dest == path:
                raise PermissionError("config busy")
            return replace(source, dest)

        with patch.object(Path, "replace", fail_target), self.assertRaises(ConfigEditError):
            set_section_flags(path, {("life", "enabled"): True, ("personality", "enabled"): True})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(backup.read_bytes(), b"older backup")
        self.assertEqual(sorted(self.tmp.iterdir()), sorted((path, backup)))


if __name__ == "__main__":
    unittest.main()
