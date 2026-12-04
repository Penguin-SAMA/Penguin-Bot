"""OneBot v11 connection, incoming frames, and action acknowledgements."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import uuid
from collections import OrderedDict
from collections.abc import Callable
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from .config import OneBotConfig

logger = logging.getLogger(__name__)
SEEN_MESSAGE_CACHE = 4096


class OneBotActionError(RuntimeError):
    """The action failed or its delivery could not be confirmed."""


class OneBotDeliveryUnknown(OneBotActionError):
    """A send was attempted but may or may not have reached the peer."""


class OneBotTransport:
    def __init__(
        self,
        config: Callable[[], OneBotConfig],
        on_message: Callable[[int, Any], None],
        on_connection_change: Callable[[], None] = lambda: None,
    ) -> None:
        self._config = config
        self._on_message = on_message
        self._on_connection_change = on_connection_change
        self._active: ServerConnection | None = None
        self._pending: dict[str, tuple[ServerConnection, asyncio.Future[dict[str, Any]]]] = {}
        self._seen: OrderedDict[tuple[str, str], None] = OrderedDict()

    def is_connected(self) -> bool:
        return self._active is not None

    async def call_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        ws = self._active
        if ws is None:
            raise OneBotActionError(f"OneBot 未连接：{action}")
        echo = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending[echo] = (ws, future)
        try:
            async with asyncio.timeout(self._config().action_timeout_seconds):
                await ws.send(json.dumps({"action": action, "params": params, "echo": echo}, ensure_ascii=False))
                response = await future
        except (ConnectionClosed, TimeoutError) as exc:
            raise OneBotDeliveryUnknown(f"OneBot 动作未得到确认：{action}") from exc
        finally:
            self._pending.pop(echo, None)
            if future.done() and not future.cancelled():
                future.exception()
            elif not future.done():
                future.cancel()
        if response.get("status") != "ok":
            raise OneBotActionError(f"OneBot 动作失败：{action}（retcode={response.get('retcode')}）")
        return response

    def process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        config = self._config()
        target = urlparse(request.path)
        if target.path != config.path:
            return connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")
        supplied = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not supplied:
            supplied = (parse_qs(target.query).get("access_token") or [""])[0]
        if config.access_token and not hmac.compare_digest(supplied.encode(), config.access_token.encode()):
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        return None

    def handle_frame(self, ws: ServerConnection, raw: str | bytes) -> None:
        try:
            event = json.loads(raw) if isinstance(raw, str) else None
            if not isinstance(event, dict):
                raise ValueError("期待 JSON 对象")
            if "post_type" not in event:
                echo = event.get("echo")
                pending = self._pending.get(echo) if isinstance(echo, str) else None
                if pending is not None and pending[0] is ws and not pending[1].done():
                    pending[1].set_result(event)
                return
            if event["post_type"] != "message" or event.get("message_type") != "private":
                return
            message_id = (str(event.get("self_id", "")), str(event["message_id"]))
            user_id = int(event["user_id"])
            message = event["message"]
            if not isinstance(message, (str, list)):
                raise ValueError("消息不是文本或消息段列表")
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("忽略无效 OneBot 消息帧：%s", type(exc).__name__)
            return
        if message_id in self._seen:
            return
        self._seen[message_id] = None
        if len(self._seen) > SEEN_MESSAGE_CACHE:
            self._seen.popitem(last=False)
        self._on_message(user_id, message)

    async def connection_loop(self, ws: ServerConnection) -> None:
        old = self._active
        self._active = ws
        self._on_connection_change()
        try:
            if old is not None:
                await old.close(code=1012, reason="Replaced by a newer connection")
            logger.info("OneBot 客户端已连接: %s", ws.remote_address)
            async for raw in ws:
                if self._active is ws:
                    self.handle_frame(ws, raw)
        except ConnectionClosed:
            logger.warning("OneBot 连接异常断开")
        finally:
            if self._active is ws:
                self._active = None
                self._on_connection_change()
            for conn, future in self._pending.values():
                if conn is ws and not future.done():
                    future.set_exception(OneBotDeliveryUnknown("OneBot 在确认发送前断开"))
