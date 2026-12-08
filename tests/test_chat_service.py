import unittest
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from bot.chat_service import ChatContextBuilder, ChatService, PreparedTurn
from bot.config import AppConfig


class ChatServiceTest(unittest.IsolatedAsyncioTestCase):
    async def test_reply_uses_prepared_context_and_schedules_after_delivery(self):
        messages = [{"role": "user", "content": "用语音回复"}]
        context = Mock(spec=ChatContextBuilder, prepare=AsyncMock(return_value=PreparedTurn(messages, "tiny")))
        generate = AsyncMock(return_value="收到")
        deliver, done = AsyncMock(), Mock()
        service = ChatService(context, generate, deliver, done)
        now = datetime(2026, 12, 8, 3, 59)
        config = Mock(spec=AppConfig)
        await service.reply(7, "role:7", "用语音回复", [], False, config, now)
        context.prepare.assert_awaited_once_with("role:7", "用语音回复", [], False, config, now)
        generate.assert_awaited_once_with(messages)
        deliver.assert_awaited_once_with(7, "收到", force_voice=True, reply_style="tiny")
        done.assert_called_once_with("role:7", 7)

        done.reset_mock()
        deliver.side_effect = RuntimeError("未确认")
        with self.assertRaises(RuntimeError):
            await service.reply(7, "role:7", "你好", [], False, config, now)
        done.assert_not_called()
