import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from bot.commands import GROUPS, HELP_TEXT, normalize_command
from bot.onebot import QQBotServer
from tests.support import OWNER_QQ, write_config, write_persona


class CommandCatalogueTest(unittest.IsolatedAsyncioTestCase):
    async def test_every_menu_command_routes_and_names_are_unique(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bot = QQBotServer(write_config(root), write_persona(root), llm_factory=lambda *_: Mock(close=AsyncMock()))
        self.addCleanup(bot.close)
        seen = set()
        for _, group in GROUPS:
            for cmd in group:
                with self.subTest(command=cmd.name):
                    self.assertIn(f"  {cmd.aliases[0]} ", HELP_TEXT)
                    for alias in (cmd.name, *cmd.aliases):
                        self.assertNotIn(alias, seen)
                        seen.add(alias)
                        self.assertEqual(normalize_command(f" {alias} 测试 参数 "), (cmd.name, "测试 参数"))
                    # Empty/invalid arguments ask for usage or list local data;
                    # none of these requests needs a running QQ connection.
                    reply = await bot._run_command(OWNER_QQ, str(OWNER_QQ), cmd.name, "")
                    self.assertIsNotNone(reply)
        self.assertEqual(normalize_command("/STATUS"), ("/status", ""))
        self.assertIsNone(await bot._run_command(OWNER_QQ, str(OWNER_QQ), "/unknown", ""))
