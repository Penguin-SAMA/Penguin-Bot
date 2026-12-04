from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

from bot.onebot import QQBotServer
from bot.persona_pack import pack_runtime_session
from bot.run_status import STATUS_ENV, STATUS_RELATIVE_PATH, write_status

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
    status_path = Path(os.environ.get(STATUS_ENV, str(ROOT / STATUS_RELATIVE_PATH)))
    config_path = ROOT / "config.yaml"

    def publish(host: str, port: int, connected: bool) -> None:
        write_status(status_path, host=host, port=port, onebot_connected=connected)

    with pack_runtime_session(ROOT / "data"):
        server = QQBotServer(config_path=config_path, persona_path=ROOT / "persona.yaml", on_status=publish)
        try:
            asyncio.run(server.serve_forever())
        finally:
            server.close()


if __name__ == "__main__":
    main()
