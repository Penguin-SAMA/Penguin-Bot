from __future__ import annotations

import unittest
from pathlib import Path

from bot.config import load_config
from bot.config_edit import ConfigEditError, set_section_flag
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


if __name__ == "__main__":
    unittest.main()
