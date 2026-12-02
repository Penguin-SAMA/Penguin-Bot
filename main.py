from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from bot.onebot import QQBotServer

ROOT = Path(__file__).resolve().parent


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # 降低第三方库日志噪音
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


def main() -> None:
    setup_logging()
    server = QQBotServer(config_path=ROOT / "config.yaml", persona_path=ROOT / "persona.yaml")
    try:
        asyncio.run(server.serve_forever())
    finally:
        server.close()


if __name__ == "__main__":
    main()
