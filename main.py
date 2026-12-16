from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _self_update() -> None:
    """启动前从 GitHub 检查更新；有更新时拉取并重启自身以加载新代码。"""
    from bot.updater import SKIP_ENV, check_and_update, install_requirements, recover_pending_update

    result = recover_pending_update(ROOT)
    if result is None and os.environ.get(SKIP_ENV) != "1":
        from bot.run_status import STATUS_ENV, STATUS_RELATIVE_PATH, read_status

        if read_status(Path(os.getenv(STATUS_ENV, ROOT / STATUS_RELATIVE_PATH))) is not None:
            raise SystemExit("机器人正在运行；请先停止后再启动。")
        result = check_and_update(ROOT)
    if result is None:
        return
    if result.status == "blocked":
        raise SystemExit(result.detail)
    if result.status in {"updated", "recovered"}:
        print(f"  {result.detail}")
        if result.requirements_changed:
            ok, detail = install_requirements(ROOT, sys.executable)
            if not ok:
                print(f"  依赖安装失败，继续用当前依赖启动：{detail}")
        os.environ[SKIP_ENV] = "1"
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    elif result.status == "error":
        print(f"  自动更新已跳过：{result.detail}")


if __name__ == "__main__":
    _self_update()

import asyncio  # noqa: E402
import logging  # noqa: E402

from bot.onebot import QQBotServer  # noqa: E402
from bot.config_migration import sync_defaults  # noqa: E402
from bot.persona_pack import pack_runtime_session  # noqa: E402
from bot.run_status import STATUS_ENV, STATUS_RELATIVE_PATH, write_status  # noqa: E402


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
        sync_defaults(ROOT)
        server = QQBotServer(config_path=config_path, persona_path=ROOT / "persona.yaml", on_status=publish)
        try:
            asyncio.run(server.serve_forever())
        finally:
            server.close()


if __name__ == "__main__":
    main()
