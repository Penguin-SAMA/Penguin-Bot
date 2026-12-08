from __future__ import annotations

import unittest

from bot.config import load_config
from bot.features import (
    FEATURES,
    bulk_features,
    feature_enabled,
    resolve_feature,
    status_lines,
    usage_text,
)
from tests.support import fresh_dir, write_config


class FeatureRegistryTest(unittest.TestCase):
    def test_resolves_ids_labels_and_aliases(self) -> None:
        self.assertEqual(resolve_feature("life").id, "life")
        self.assertEqual(resolve_feature("生活模拟").id, "life")
        self.assertEqual(resolve_feature("voice").id, "tts")
        self.assertEqual(resolve_feature("主动消息").id, "proactive")
        self.assertIsNone(resolve_feature("不存在的功能"))

    def test_bulk_excludes_advanced_features(self) -> None:
        ids = {feature.id for feature in bulk_features()}
        self.assertIn("life", ids)
        self.assertIn("personality", ids)
        self.assertNotIn("embedding", ids)
        self.assertNotIn("vision", ids)
        self.assertNotIn("tts", ids)

    def test_status_and_usage_read_config(self) -> None:
        tmp = fresh_dir("features_status")
        config = load_config(write_config(tmp, life={"enabled": True}))
        lines = status_lines(config)
        self.assertTrue(any("生活模拟：已开启" in line for line in lines))
        self.assertTrue(any("人格属性：已关闭" in line for line in lines))
        self.assertIn("生活模拟", usage_text())
        self.assertEqual(len(FEATURES), len({feature.id for feature in FEATURES}))


if __name__ == "__main__":
    unittest.main()
