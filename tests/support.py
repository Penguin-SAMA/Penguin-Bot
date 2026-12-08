from __future__ import annotations

import asyncio
import atexit
import io
import json
import shutil
import tempfile
import threading
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from websockets.asyncio.client import ClientConnection, connect

ROOT = Path(__file__).resolve().parent.parent
# 测试产生的中间文件统一放在这里（已加入 .gitignore）
WORK_DIR = ROOT / ".test_work"

# 测试使用本机 Ollama 提供的真实模型（OpenAI 兼容接口）
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "bge-m3"
VISION_MODEL = "qwen2.5vl:3b"
OWNER_QQ = 10001


def ollama_ready() -> None:
    """确认 Ollama 已启动且测试所需模型都已下载；否则直接报错。"""
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as resp:
        names = {m["name"] for m in json.load(resp)["models"]}
    missing = [m for m in (CHAT_MODEL, EMBED_MODEL, VISION_MODEL) if m not in names and f"{m}:latest" not in names]
    if missing:
        raise RuntimeError(f"Ollama 缺少测试模型 {missing}，请先执行 ollama pull")


@cache
def _session_dir() -> Path:
    # Concurrent discoveries must not delete each other's SQLite files.
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="run-", dir=WORK_DIR))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def fresh_dir(name: str) -> Path:
    path = _session_dir() / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def write_config(directory: Path, **overrides: dict[str, Any]) -> Path:
    """在测试目录写入一份完整配置，返回配置文件路径。"""
    config: dict[str, Any] = {
        "onebot": {"host": "127.0.0.1", "port": 0, "access_token": "test-token", "owner_qq": [OWNER_QQ]},
        "llm": {
            "api_key": "ollama",
            "base_url": OLLAMA_BASE_URL,
            "model": CHAT_MODEL,
            "temperature": 0.3,
            "max_tokens": 256,
            "timeout_seconds": 180,
            "json_mode": "json_schema",
        },
        "embedding": {"enabled": False, "model": EMBED_MODEL},
        "vision": {"enabled": False, "mode": "caption", "model": VISION_MODEL},
        "proactive": {"enabled": False},
        "chat": {"debounce_seconds": 0.3, "typing_delay_min": 0.0, "typing_delay_max": 0.0},
        "memory": {"db_path": "bot.db"},
        "knowledge": {"dir": "knowledge"},
        "stickers": {"dir": "stickers"},
    }
    for section, values in overrides.items():
        config.setdefault(section, {}).update(values)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def write_persona(directory: Path) -> Path:
    path = directory / "persona.yaml"
    shutil.copyfile(ROOT / "persona.example.yaml", path)
    return path


def make_png(color: tuple[int, int, int] = (220, 30, 30), size: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buf, format="PNG")
    return buf.getvalue()


def make_gif() -> bytes:
    frames = [Image.new("RGB", (48, 48), c) for c in ((255, 0, 0), (0, 0, 255))]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buf.getvalue()


@contextmanager
def image_server(files: dict[str, bytes]) -> Iterator[str]:
    """在本机启动一个真实的 HTTP 图片服务器，返回基础地址。"""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = files[self.path.lstrip("/")]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class FakeNapCat:
    """用真实 WebSocket 客户端扮演 NapCatQQ：发送私聊事件，并像实现端一样回应发送动作。"""

    def __init__(self, ws: ClientConnection, fail_actions: bool = False) -> None:
        self.ws = ws
        self.fail_actions = fail_actions
        self.sent: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._next_message_id = 1
        self.reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        async for raw in self.ws:
            frame = json.loads(raw)
            await self.sent.put(frame)
            status = "failed" if self.fail_actions else "ok"
            await self.ws.send(
                json.dumps({"status": status, "retcode": 0 if status == "ok" else 100, "data": {"message_id": 1}, "echo": frame["echo"]})
            )

    async def send_private(self, message: list[dict[str, Any]] | str, user_id: int = OWNER_QQ) -> None:
        event = {
            "post_type": "message",
            "message_type": "private",
            "sub_type": "friend",
            "message_id": self._next_message_id,
            "user_id": user_id,
            "message": message,
            "raw_message": "",
        }
        self._next_message_id += 1
        await self.ws.send(json.dumps(event, ensure_ascii=False))

    async def send_text(self, text: str, user_id: int = OWNER_QQ) -> None:
        await self.send_private([{"type": "text", "data": {"text": text}}], user_id)

    async def next_action(self, timeout: float = 300.0) -> dict[str, Any]:
        async with asyncio.timeout(timeout):
            return await self.sent.get()

    async def next_text(self, timeout: float = 300.0) -> str:
        action = await self.next_action(timeout)
        segments = action["params"]["message"]
        return "".join(seg["data"]["text"] for seg in segments if seg["type"] == "text")

    async def close(self) -> None:
        await self.ws.close()
        await self.reader


async def connect_napcat(port: int, token: str = "test-token", path: str = "/onebot/v11/ws") -> ClientConnection:
    return await connect(f"ws://127.0.0.1:{port}{path}", additional_headers={"Authorization": f"Bearer {token}"})
