"""一键部署脚本：准备 Python 环境、引导填写配置、启动协议端与机器人。

只使用标准库，可以在没有装任何第三方包的情况下运行：

    python deploy.py            # 按菜单选择
    python deploy.py setup      # 最小部署
    python deploy.py run        # 启动机器人与协议端（启动前自动检查更新）
    python deploy.py doctor     # 检查环境
    python deploy.py features   # 启用/关闭生活模拟与人格属性（更新后补全新字段）
    python deploy.py update     # 手动检查并更新到 GitHub 最新版本

脚本只询问最基本配置，其余参数使用默认值（可稍后直接改 config.yaml）。
"""

from __future__ import annotations

import argparse
import errno
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from bot.updater import SKIP_ENV, check_and_update, install_requirements, recover_pending_update

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if __name__ == "__main__":
    # Recovery precedes application imports, even for --no-update and the menu.
    recovery = recover_pending_update(ROOT)
    if recovery:
        if recovery.status == "blocked":
            raise SystemExit(recovery.detail)
        print(recovery.detail, flush=True)
        if recovery.requirements_changed and VENV_PYTHON.is_file():
            ok, detail = install_requirements(ROOT, str(VENV_PYTHON))
            if not ok:
                print(f"依赖安装失败，请在项目虚拟环境中运行 pip install -r requirements.txt：{detail}", flush=True)
        os.environ[SKIP_ENV] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])

from bot.run_status import STATUS_ENV, STATUS_LAUNCH_ID_ENV, STATUS_RELATIVE_PATH, connect_host, read_status

CONFIG_PATH = ROOT / "config.yaml"
LLBOT_DIR = ROOT / "llbot"
LLBOT_EXE = LLBOT_DIR / ("LuckyLillia.exe" if os.name == "nt" else "LuckyLillia")
LLBOT_WEBUI_PORT = 3080
MODEL_DIR = ROOT / "models" / "bge-m3-onnx"
TTS_MODELS_DIR = ROOT / "tts_models"
RUN_STATUS_PATH = ROOT / STATUS_RELATIVE_PATH
REQUIREMENTS = ROOT / "requirements.txt"

LLBOT_RELEASE_URL = (
    "https://github.com/LuckyLilliaDev/LuckyLilliaBot/releases/latest/download/LuckyLillia-CLI-win-x64.zip"
)
# 默认使用国内 hf-mirror 镜像站，如需切换可在环境变量中覆盖 HF_ENDPOINT
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
EMBEDDING_MODEL_REPO = "onnx-community/bge-m3-ONNX"
TTS_DEFAULT_URLS = {
    "deepseek": "https://api.deepseek.com",
    "gpt_sovits": "http://127.0.0.1:9880",
    "fish_speech": "http://127.0.0.1:8081",
    "openai": "http://127.0.0.1:8000",
}
LOCAL_TTS_SPECS: dict[str, dict[str, str]] = {
    "fish_speech": {
        "name": "Fish-Speech 1.5",
        "provider": "fish_speech",
        "base_url": "http://127.0.0.1:8081",
        "git_url": "https://github.com/fishaudio/fish-speech.git",
        "hf_repo": "fishaudio/fish-speech-1.5",
        "weights_subdir": "checkpoints/fish-speech-1.5",
        "launch_args": (
            "-m tools.api_server --listen 127.0.0.1:8081 "
            "--llama-checkpoint-path checkpoints/fish-speech-1.5 "
            "--decoder-checkpoint-path checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
        ),
    },
    "cosyvoice2": {
        "name": "CosyVoice2-0.5B",
        "provider": "openai",
        "base_url": "http://127.0.0.1:8000",
        "git_url": "https://github.com/FunAudioLLM/CosyVoice.git",
        "hf_repo": "FunAudioLLM/CosyVoice2-0.5B",
        "weights_subdir": "pretrained_models/CosyVoice2-0.5B",
        "launch_args": "openai_tts_server.py --port 8000",
    },
    "gpt_sovits": {
        "name": "GPT-SoVITS",
        "provider": "gpt_sovits",
        "base_url": "http://127.0.0.1:9880",
        "git_url": "https://github.com/RVC-Boss/GPT-SoVITS.git",
        "hf_repo": "lj1995/GPT-SoVITS",
        "weights_subdir": "GPT_SoVITS/pretrained_models",
        "launch_args": "api_v2.py -a 127.0.0.1 -p 9880",
    },
}
_COSYVOICE_SERVER_SCRIPT = '''"""CosyVoice2 OpenAI 兼容语音服务（由 deploy.py 自动生成）。"""
from __future__ import annotations

import argparse
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "Matcha-TTS"))

import torch
import torchaudio
from cosyvoice.cli.cosyvoice import CosyVoice2
from cosyvoice.utils.file_utils import load_wav


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", default=str(ROOT / "pretrained_models" / "CosyVoice2-0.5B"))
    parser.add_argument("--ref-audio", default="")
    parser.add_argument("--prompt-text", default="")
    args = parser.parse_args()

    model = CosyVoice2(args.model_dir, load_jit=False, load_trt=False, fp16=torch.cuda.is_available())
    prompt_speech = load_wav(args.ref_audio, 16000) if args.ref_audio and Path(args.ref_audio).is_file() else None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path not in ("/v1/audio/speech", "/audio/speech"):
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            text = str(body.get("input", "")).strip()
            speed = float(body.get("speed", 1.0))
            if not text:
                self.send_error(400, "empty input")
                return

            chunks = []
            if prompt_speech is not None:
                gen = model.inference_zero_shot(text, args.prompt_text, prompt_speech, stream=False, speed=speed)
            else:
                gen = model.inference_instruct2(text, "用自然、轻松的日常聊天语气说", prompt_speech, stream=False, speed=speed)
            for item in gen:
                chunks.append(item["tts_speech"])
            wav = torch.cat(chunks, dim=1)
            buf = io.BytesIO()
            torchaudio.save(buf, wav, model.sample_rate, format="wav")
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"CosyVoice2 OpenAI 兼容服务已启动: http://{args.host}:{args.port}/v1/audio/speech", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
'''
EMBEDDING_MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "onnx/model_quantized.onnx",
)
# 下载大文件时按块读取，避免一次性占用几百 MB 内存
DOWNLOAD_CHUNK = 1024 * 1024


class DeployError(RuntimeError):
    """部署过程中可以明确描述、需要用户处理的错误。"""


# -------------------- 交互 --------------------


def ask(prompt: str, default: str = "", *, allow_empty: bool = False) -> str:
    suffix = f"（默认 {default}）" if default else ""
    while True:
        answer = input(f"{prompt}{suffix}：").strip()
        if answer:
            return answer
        if default:
            return default
        if allow_empty:
            return ""
        print("  这一项不能留空。")


def ask_choice(prompt: str, options: list[tuple[str, str]], default_index: int = 0) -> str:
    print(prompt)
    for idx, (_, label) in enumerate(options, start=1):
        print(f"  {idx}. {label}")
    while True:
        answer = input(f"请选择（默认 {default_index + 1}）：").strip()
        if not answer:
            return options[default_index][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f"  请输入 1 到 {len(options)} 之间的数字。")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    answer = input(f"{prompt}（{hint}）：").strip().lower()
    if not answer:
        return default
    return answer in {"y", "yes", "是", "好"}


def section(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)
    sys.stdout.flush()


def notice(text: str = "") -> None:
    """立即输出引导信息；被重定向到文件或管道时 print 会缓冲，必须显式刷新。"""
    print(text)
    sys.stdout.flush()


# -------------------- 下载 --------------------


def download(url: str, destination: Path) -> None:
    """下载到同目录临时文件，完成后原子替换；失败时保留旧文件。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "dafeiyu-deploy/1.0"})
    total = 0
    temp = None
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            length = response.headers.get("Content-Length")
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False) as handle:
                temp = Path(handle.name)
                while chunk := response.read(DOWNLOAD_CHUNK):
                    handle.write(chunk)
                    total += len(chunk)
                    print(f"\r  已下载 {total / 1024 / 1024:6.1f} MB", end="", flush=True)
                if not total or (length is not None and total != int(length)):
                    raise DeployError(f"下载内容为空或长度不完整：{destination.name}")
                handle.flush()
                os.fsync(handle.fileno())
        temp.replace(destination)
        print()
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise DeployError(f"下载 {destination.name} 失败：{exc}") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def download_embedding_model(force: bool = False) -> None:
    """下载 bge-m3 的量化 ONNX 模型与分词器文件（约 560 MB）。"""
    section("下载本地向量模型（bge-m3 量化 ONNX，约 560 MB）")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    previous = MODEL_DIR.with_name(f".{MODEL_DIR.name}.previous")
    if previous.exists() and not MODEL_DIR.exists():
        previous.replace(MODEL_DIR)
    pending = []
    for remote in EMBEDDING_MODEL_FILES:
        target = MODEL_DIR / Path(remote).name
        if target.is_file() and target.stat().st_size > 0 and not force:
            print(f"  已存在，跳过：{target.name}")
            continue
        pending.append(remote)
    if pending:
        if previous.exists():
            raise DeployError(f"找到未清理的模型备份：{previous}，请检查后再重试")
        with tempfile.TemporaryDirectory(dir=MODEL_DIR.parent, prefix=".embedding-") as folder:
            stage = Path(folder) / "model"
            stage.mkdir()
            replace_names = {Path(remote).name for remote in pending}
            if MODEL_DIR.is_dir():
                shutil.copytree(
                    MODEL_DIR, stage, dirs_exist_ok=True,
                    ignore=lambda path, _: replace_names if Path(path) == MODEL_DIR else set(),
                )
            for remote in pending:
                print(f"  从 {HF_ENDPOINT} 下载 {remote}")
                download(f"{HF_ENDPOINT}/{EMBEDDING_MODEL_REPO}/resolve/main/{remote}", stage / Path(remote).name)
            _promote_directory(stage, MODEL_DIR, previous)
    print(f"  模型文件已就绪：{MODEL_DIR}")


def install_llbot(force: bool = False) -> None:
    """下载并解压 LLBot 协议端（自带 QQ 协议实现，不需要另外安装 QQ 客户端）。"""
    section("下载 QQ 协议端（LLBot）")
    if LLBOT_EXE.is_file() and not force:
        print(f"  已安装，跳过：{LLBOT_EXE}")
        return
    if os.name != "nt":
        raise DeployError(
            "自动安装协议端目前只支持 Windows。其他系统请手动下载 "
            "https://github.com/LuckyLilliaDev/LuckyLilliaBot/releases 的对应包，"
            f"解压到 {LLBOT_DIR} 后重新运行本脚本。"
        )
    # 用固定的恢复目录处理两次移动之间的中断，下次 setup 会恢复旧安装。
    old_dir = LLBOT_DIR.with_name(f".{LLBOT_DIR.name}.previous")
    if old_dir.exists():
        if not LLBOT_DIR.exists():
            old_dir.replace(LLBOT_DIR)
            if LLBOT_EXE.is_file() and not force:
                return
        else:
            raise DeployError(f"找到未清理的协议端备份：{old_dir}，请检查后再重试")
    with tempfile.TemporaryDirectory(dir=LLBOT_DIR.parent, prefix=".llbot-") as folder:
        archive = Path(folder) / "llbot.zip"
        stage = Path(folder) / "install"
        download(LLBOT_RELEASE_URL, archive)
        try:
            shutil.unpack_archive(archive, stage)
        except (OSError, ValueError, shutil.ReadError) as exc:
            raise DeployError(f"协议端压缩包解压失败：{exc}") from exc
        if not (stage / LLBOT_EXE.name).is_file():
            raise DeployError(f"解压后没有找到 {LLBOT_EXE.name}，请检查压缩包内容")
        if LLBOT_DIR.exists():
            # 保留已有运行数据、账号和插件，只更新发行包提供的文件。
            merged = Path(folder) / "merged"
            shutil.copytree(LLBOT_DIR, merged)
            shutil.copytree(stage, merged, dirs_exist_ok=True, ignore=shutil.ignore_patterns("data"))
            stage = merged
        _promote_directory(stage, LLBOT_DIR, old_dir)


def _promote_directory(stage: Path, destination: Path, backup: Path) -> None:
    if destination.exists():
        destination.replace(backup)
    try:
        stage.replace(destination)
    except BaseException:
        if backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def has_nvidia_gpu() -> tuple[bool, str]:
    """检测本机是否存在 NVIDIA 显卡，并返回简短型号/显存信息。"""
    if shutil.which("nvidia-smi") is None:
        return False, "未检测到 nvidia-smi"
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return False, "无法读取 NVIDIA 显卡信息"
    return True, result.stdout.strip().splitlines()[0]


def install_local_tts(choice: str, force: bool = False) -> tuple[Path, str]:
    """自动克隆仓库、创建独立虚拟环境并下载指定本地开源 TTS 模型权重。

    返回 (工作目录, 启动命令)。
    """
    spec = LOCAL_TTS_SPECS[choice]
    section(f"自动部署本地语音模型：{spec['name']}")

    if shutil.which("git") is None:
        raise DeployError("未检测到 git，请先安装 Git（https://git-scm.com/downloads）后重试")

    gpu_ok, gpu_info = has_nvidia_gpu()
    if gpu_ok:
        print(f"  检测到 NVIDIA 显卡：{gpu_info}")
    else:
        print(f"  提示：{gpu_info}。将安装 CPU 版本 PyTorch（生成语音速度会较慢，建议有 NVIDIA 独显时再本地跑）。")

    target_dir = TTS_MODELS_DIR / choice
    TTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if target_dir.is_dir() and (target_dir / ".git").exists():
        print(f"  源码目录已存在，跳过克隆：{target_dir}")
    else:
        if target_dir.exists():
            raise DeployError(f"{target_dir} 已存在但不是 Git 工作目录，请移动到其他位置后重试")
        with tempfile.TemporaryDirectory(dir=TTS_MODELS_DIR, prefix=".tts-source-") as folder:
            stage = Path(folder) / "source"
            clone_cmd = ["git", "clone", "--depth", "1"]
            if choice == "cosyvoice2":
                clone_cmd.append("--recursive")
            clone_cmd.extend([spec["git_url"], str(stage)])
            print(f"  克隆官方仓库：{spec['git_url']}")
            if subprocess.run(clone_cmd, cwd=TTS_MODELS_DIR).returncode != 0:
                raise DeployError(f"克隆 {spec['name']} 仓库失败，请检查网络连接")
            stage.replace(target_dir)

    tts_venv = target_dir / ".venv"
    tts_python = tts_venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not tts_python.is_file():
        print(f"  创建独立虚拟环境：{tts_venv}")
        venv.EnvBuilder(with_pip=True, clear=False).create(str(tts_venv))

    print("  安装 PyTorch 与依赖（首次安装体积较大，请耐心等待）……")
    torch_cmd = [str(tts_python), "-m", "pip", "install", "--disable-pip-version-check", "torch", "torchaudio"]
    if gpu_ok:
        torch_cmd.extend(["--index-url", "https://download.pytorch.org/whl/cu124"])
    if subprocess.run(torch_cmd, cwd=target_dir).returncode != 0:
        raise DeployError(f"为 {spec['name']} 安装 PyTorch 失败")

    if subprocess.run(
        [str(tts_python), "-m", "pip", "install", "--disable-pip-version-check", "huggingface_hub"],
        cwd=target_dir,
    ).returncode != 0:
        raise DeployError("安装 huggingface_hub 失败")

    req_file = target_dir / "requirements.txt"
    if req_file.is_file():
        if subprocess.run(
            [str(tts_python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(req_file)],
            cwd=target_dir,
        ).returncode != 0:
            raise DeployError(f"安装 {spec['name']} 依赖失败，请查看上面的 pip 输出")
    elif (target_dir / "pyproject.toml").is_file():
        if subprocess.run(
            [str(tts_python), "-m", "pip", "install", "--disable-pip-version-check", "-e", "."],
            cwd=target_dir,
        ).returncode != 0:
            raise DeployError(f"安装 {spec['name']} 依赖失败，请查看上面的 pip 输出")

    weights_dir = target_dir / spec["weights_subdir"]
    weights_dir.parent.mkdir(parents=True, exist_ok=True)
    marker = ".deploy-download-complete"
    backup = weights_dir.with_name(f".{weights_dir.name}.previous")
    if backup.exists() and not weights_dir.exists():
        backup.replace(weights_dir)
    if (weights_dir / marker).is_file() and not force:
        print(f"  模型权重已经完整下载，跳过：{weights_dir}")
    else:
        if backup.exists():
            raise DeployError(f"找到未清理的模型备份：{backup}，请检查后再重试")
        print(f"  从镜像站（{HF_ENDPOINT}）下载模型权重：{spec['hf_repo']} -> {weights_dir}")
        with tempfile.TemporaryDirectory(dir=weights_dir.parent, prefix=".tts-weights-") as folder:
            stage = Path(folder) / "weights"
            dl_code = (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id={spec['hf_repo']!r}, local_dir={str(stage)!r}, endpoint={HF_ENDPOINT!r})"
            )
            dl_env = {**os.environ, "HF_ENDPOINT": HF_ENDPOINT}
            result = subprocess.run([str(tts_python), "-c", dl_code], cwd=target_dir, env=dl_env)
            if result.returncode or not stage.is_dir() or not any(p.name != ".cache" for p in stage.iterdir()):
                raise DeployError(f"下载 {spec['hf_repo']} 模型权重失败，请检查网络或代理设置")
            (stage / marker).touch()
            _promote_directory(stage, weights_dir, backup)

    if choice == "cosyvoice2":
        (target_dir / "openai_tts_server.py").write_text(_COSYVOICE_SERVER_SCRIPT, encoding="utf-8")

    rel_py = tts_python.relative_to(target_dir).as_posix()
    launch_cmd = f"{rel_py} {spec['launch_args']}"
    print(f"  {spec['name']} 已部署完成：{target_dir}")
    return target_dir, launch_cmd


# -------------------- Python 环境 --------------------


def venv_python() -> Path:
    if not VENV_PYTHON.is_file():
        raise DeployError(f"虚拟环境不存在：{VENV_DIR}，请先运行 python deploy.py setup")
    return VENV_PYTHON


def setup_venv() -> None:
    section("准备 Python 虚拟环境")
    if VENV_PYTHON.is_file():
        print(f"  已存在：{VENV_DIR}")
    else:
        print(f"  创建虚拟环境：{VENV_DIR}")
        venv.EnvBuilder(with_pip=True, clear=False).create(str(VENV_DIR))
    print("  安装依赖……")
    result = subprocess.run(
        [str(VENV_PYTHON), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)],
        cwd=ROOT,
    )
    if result.returncode != 0:
        raise DeployError("依赖安装失败，请查看上面的 pip 输出")


# -------------------- 配置 --------------------


def _read_yaml(text: bytes) -> dict:
    import yaml

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f"（第 {mark.line + 1} 行，第 {mark.column + 1} 列）" if mark is not None else ""
        raise DeployError(f"{CONFIG_PATH.name} 不是有效的 YAML{location}，未修改原文件") from exc
    if not isinstance(data, dict):
        raise DeployError(f"{CONFIG_PATH.name} 顶层必须是键值对")
    return data


def read_existing_config() -> dict:
    return _read_yaml(CONFIG_PATH.read_bytes()) if CONFIG_PATH.is_file() else {}


def _validation_details(exc: Any) -> str:
    # Pydantic's default error output may include config values (API keys etc.).
    return "；".join(f"{'.'.join(map(str, err['loc'])) or '顶层'} ({err['type']})" for err in exc.errors())


def _load_runtime_config():
    from bot.config import AppConfig
    from pydantic import ValidationError

    try:
        return AppConfig.model_validate(_read_yaml(CONFIG_PATH.read_bytes()))
    except ValidationError as exc:
        raise DeployError(f"配置校验失败：{_validation_details(exc)}") from exc


def config_value(data: dict, section_name: str, key: str) -> str:
    section_data = data.get(section_name)
    if not isinstance(section_data, dict):
        return ""
    value = section_data.get(key, "")
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return "" if value is None else str(value)


def needs(value: str, placeholder: tuple[str, ...]) -> bool:
    return not value or value in placeholder


def _render_yaml_value(value: object) -> str | None:
    import yaml

    try:
        rendered = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, sort_keys=False).strip()
    except yaml.YAMLError:
        return None
    # PyYAML 对标量会附加文档结束标记（"...\n"），去掉它才能内联写回。
    if rendered.endswith("\n..."):
        rendered = rendered[: -len("\n...")].strip()
    return rendered if rendered and "\n" not in rendered else None


def render_commented_config(base_text: str, data: dict) -> str | None:
    """用带注释的模板文本渲染完整配置，保留每一行注释。

    渲染后会重新解析文本，只有与 `data` 完全一致才返回；否则返回 None 由调用方回退。
    """
    lines = base_text.replace("\r\n", "\n").splitlines()
    output: list[str] = []
    section = ""
    index = 0
    while index < len(lines):
        raw = lines[index]
        top = re.match(r"^([A-Za-z_]\w*):\s*$", raw)
        if top:
            section = top.group(1)
            output.append(raw)
            index += 1
            continue
        child = re.match(r"^  ([A-Za-z_]\w*):(.*)$", raw)
        section_data = data.get(section)
        if child and isinstance(section_data, dict) and child.group(1) in section_data:
            key = child.group(1)
            rendered = _render_yaml_value(section_data[key])
            if rendered is None:
                return None
            block_form = not child.group(2).strip()
            output.append(f"  {key}: {rendered}")
            index += 1
            while block_form and index < len(lines):
                nxt = lines[index]
                if not nxt.strip():
                    break
                if len(nxt) - len(nxt.lstrip(" ")) <= 2:
                    break
                index += 1
            continue
        output.append(raw)
        index += 1
    text = "\n".join(output) + "\n"
    import yaml

    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    return text if parsed == data else None


def write_config_yaml(values: dict[tuple[str, str], object]) -> None:
    """合并指定字段并写成一份带完整注释的配置；校验通过后才替换原文件。"""
    import yaml
    from pydantic import ValidationError
    from bot.config import AppConfig

    example_bytes = (ROOT / "config.example.yaml").read_bytes()
    original = CONFIG_PATH.read_bytes() if CONFIG_PATH.exists() else None
    data = _read_yaml(example_bytes)
    if original is not None:
        existing = _read_yaml(original)
        for name, section_data in existing.items():
            merged = data.get(name)
            if isinstance(section_data, dict) and isinstance(merged, dict):
                data[name] = {**merged, **section_data}
            else:
                data[name] = section_data
    for (name, key), value in values.items():
        section_data = data.setdefault(name, {})
        if not isinstance(section_data, dict):
            raise DeployError(f"{name} 必须是键值对，未修改原文件")
        if key not in section_data or type(section_data[key]) is not type(value) or section_data[key] != value:
            data[name] = {**section_data, key: value}
    try:
        AppConfig.model_validate(data)
    except ValidationError as exc:
        raise DeployError(f"配置校验失败，未修改原文件：{_validation_details(exc)}") from exc
    example_text = example_bytes.decode("utf-8")
    base_text = (original or example_bytes).decode("utf-8")
    rendered = render_commented_config(base_text, data) if "#" in base_text else None
    if rendered is None:
        # 现有文件结构不完整时，用带完整注释的模板重新生成（值仍取合并后的 data）
        rendered = render_commented_config(example_text, data)
    candidate = (rendered if rendered is not None else yaml.safe_dump(data, sort_keys=False, allow_unicode=True)).encode("utf-8")
    if original is not None and candidate == original:
        return
    staged = _stage_bytes(CONFIG_PATH, candidate)
    try:
        if original is not None:
            backup = CONFIG_PATH.with_suffix(".yaml.bak")
            staged_backup = _stage_bytes(backup, original)
            try:
                staged_backup.replace(backup)
            finally:
                staged_backup.unlink(missing_ok=True)
        staged.replace(CONFIG_PATH)
    finally:
        staged.unlink(missing_ok=True)


def _stage_bytes(destination: Path, data: bytes) -> Path:
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return temp
    except BaseException:
        if temp is not None:
            temp.unlink(missing_ok=True)
        raise


def _current_value(existing: dict, section_name: str, key: str) -> Any:
    section_data = existing.get(section_name)
    if not isinstance(section_data, dict):
        return None
    return section_data.get(key)


def _bool_default(existing: dict, section_name: str, key: str, default: bool) -> bool:
    current = _current_value(existing, section_name, key)
    return current if isinstance(current, bool) else default


def _text_default(existing: dict, section_name: str, key: str, default: str) -> str:
    current = _current_value(existing, section_name, key)
    if isinstance(current, (str, int, float)) and str(current).strip():
        return str(current)
    return default


def _ask_choice_field(
    existing: dict,
    section_name: str,
    key: str,
    label: str,
    choices: tuple[tuple[str, str], ...],
    default: str,
) -> str:
    current = _current_value(existing, section_name, key)
    value = str(current) if any(str(current) == name for name, _ in choices) else default
    index = next((i for i, (name, _) in enumerate(choices) if name == value), 0)
    return ask_choice(label, list(choices), default_index=index)


def _set_optional_flag(values: dict[tuple[str, str], object], existing: dict, section_name: str, key: str, value: bool) -> None:
    """默认关闭的开关：原配置里没有这一项且保持关闭时，不必写进文件。"""
    if _current_value(existing, section_name, key) is None and value is False:
        return
    values[(section_name, key)] = value


def configure() -> None:
    """只询问最基本配置；其余参数使用默认值，可稍后直接改 config.yaml。"""
    section("填写基础配置")
    print("只询问最基本配置；其余参数保持默认值，可稍后直接修改 config.yaml。")
    existing = read_existing_config()
    for name in ("onebot", "llm"):
        if name in existing and not isinstance(existing[name], dict):
            raise DeployError(f"{name} 必须是键值对，未修改原文件")
    values: dict[tuple[str, str], object] = {}
    download_embedding = False

    owner_default = "" if needs(config_value(existing, "onebot", "owner_qq"), ("123456789",)) else config_value(existing, "onebot", "owner_qq")
    while True:
        raw = ask("你自己的 QQ 号（多个用逗号分隔）", default=owner_default)
        parts = [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]
        if parts and all(part.isascii() and part.isdigit() and int(part) not in (0, 123456789) for part in parts):
            values[("onebot", "owner_qq")] = [int(part) for part in parts]
            break
        print("  请填写真实的纯数字 QQ 号；示例占位号 123456789 不可用。")

    api_key = config_value(existing, "llm", "api_key")
    key_default = "" if needs(api_key, ("sk-your-api-key",)) else api_key
    while True:
        answer = ask("对话模型 API Key（DeepSeek 可在 platform.deepseek.com 创建）", default=key_default)
        if answer and answer != "sk-your-api-key":
            values[("llm", "api_key")] = answer
            break
        print("  请使用实际 API Key，而非示例占位符。")

    existing_base = config_value(existing, "llm", "base_url")
    existing_model = config_value(existing, "llm", "model")
    if existing_base and existing_model:
        base_url = ask("模型接口地址", default=existing_base)
        model = ask("模型名称", default=existing_model)
    elif ask_yes_no("模型接口与名称使用 DeepSeek 默认值吗？", default=True):
        base_url, model = "https://api.deepseek.com", "deepseek-flash"
    else:
        base_url = ask("模型接口地址", default="https://api.deepseek.com")
        model = ask("模型名称", default="deepseek-flash")
    values[("llm", "base_url")] = base_url
    values[("llm", "model")] = model
    existing_mode = config_value(existing, "llm", "json_mode")
    if existing_mode not in {"json_object", "json_schema"} or existing_base != base_url:
        # 未显式配置过，或接口地址变了：按服务商自动选择
        values[("llm", "json_mode")] = "json_object" if urlparse(base_url).hostname == "api.deepseek.com" else "json_schema"

    section("功能开关")
    embedding_enabled = ask_yes_no(
        "是否启用语义向量检索？（关闭时改用关键词检索）",
        default=_bool_default(existing, "embedding", "enabled", False),
    )
    _set_optional_flag(values, existing, "embedding", "enabled", embedding_enabled)
    if embedding_enabled:
        provider = _ask_choice_field(
            existing,
            "embedding",
            "provider",
            "向量检索方式：",
            (
                ("local", "本地 ONNX 模型 bge-m3（进程内运行、零接口费用；需约 560 MB 模型文件）"),
                ("openai", "OpenAI 兼容 /embeddings 接口（无需下载模型，按调用计费）"),
            ),
            "local",
        )
        values[("embedding", "provider")] = provider
        if provider == "local":
            model_dir = _text_default(existing, "embedding", "model_dir", "models/bge-m3-onnx")
            values[("embedding", "model_dir")] = model_dir
            resolved = Path(model_dir) if Path(model_dir).is_absolute() else (CONFIG_PATH.parent / model_dir).resolve()
            model_files = [resolved / name for name in ("model_quantized.onnx", "tokenizer.json")]
            if resolved == MODEL_DIR.resolve() and not all(path.is_file() and path.stat().st_size for path in model_files):
                download_embedding = ask_yes_no("现在下载本地向量模型（约 560 MB）吗？", default=True)
        else:
            values[("embedding", "model")] = ask(
                "Embedding 模型名称",
                default=_text_default(existing, "embedding", "model", "text-embedding-3-small"),
            )

    vision_enabled = ask_yes_no(
        "是否允许机器人看你发的图片？",
        default=_bool_default(existing, "vision", "enabled", False),
    )
    _set_optional_flag(values, existing, "vision", "enabled", vision_enabled)
    if vision_enabled:
        mode = _ask_choice_field(
            existing,
            "vision",
            "mode",
            "识图方式：",
            (
                ("direct", "direct（主模型本身能看图，如 deepseek-flash / gpt-4o / gemini / qwen-vl）"),
                ("caption", "caption（主模型是纯文本，先用视觉模型把图片转成文字描述）"),
            ),
            "direct",
        )
        values[("vision", "mode")] = mode
        if mode == "caption":
            values[("vision", "model")] = ask(
                "视觉模型名称（必填）",
                default=_text_default(existing, "vision", "model", ""),
            )

    tts_enabled = ask_yes_no(
        "是否启用语音回复？",
        default=_bool_default(existing, "tts", "enabled", False),
    )
    _set_optional_flag(values, existing, "tts", "enabled", tts_enabled)
    if tts_enabled:
        _collect_tts_config(existing, values, force_reconfigure=True)

    write_config_yaml(values)
    print(f"  配置已就绪：{CONFIG_PATH}")
    if download_embedding:
        download_embedding_model()


def _utf8_env() -> dict[str, str]:
    return {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def _run_persona_pack_cli(*cli_args: str) -> Any:
    python = venv_python()
    cmd = [str(python), "-m", "bot.persona_pack", *cli_args, "--root", str(ROOT), "--json"]
    result = subprocess.run(cmd, cwd=ROOT, env=_utf8_env(), capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise DeployError(f"人设包操作失败：{detail}")
    return json.loads(result.stdout)


def _select_and_import_pack() -> dict[str, Any]:
    packs: list[dict[str, Any]] = _run_persona_pack_cli("list")
    options: list[tuple[str, str]] = [
        (p["id"], f"{p['title']}（设定知识库 {p['knowledge_count']} 篇）— {p['summary']}")
        for p in packs
    ]
    options.append(("__external__", "从外部目录或 .zip 压缩包导入自定义人设包"))

    choice = ask_choice(
        "请选择要使用的机器人人设包（也可参考 personas/AGENT_PROMPT_人设卡制作规范.md 让你的 Agent 定制）：",
        options,
        default_index=0,
    )
    source = ask("请输入人设包目录路径或 .zip 文件路径") if choice == "__external__" else choice

    info: dict[str, Any] = _run_persona_pack_cli("validate", source)
    default_call = info.get("recommended_owner_call") or info.get("owner_call") or "你"
    owner_call = ask(f"希望「{info['persona_name']}」怎么称呼你", default=default_call)
    applied: dict[str, Any] = _run_persona_pack_cli("apply", source, "--owner-call", owner_call)
    print(
        f"  已导入人设包「{applied['title']}」：角色={applied['persona_name']}，称呼={applied['owner_call']}，"
        f"同步设定知识库 {applied['knowledge_count']} 篇，专属表情包 {applied['sticker_count']} 张。"
    )
    return applied


def manage_persona(extra_args: list[str] | None = None) -> None:
    """独立的人设包管理入口：支持列表、校验与导入切换。"""
    if extra_args:
        sub = extra_args[0].lower()
        if sub == "check":
            from bot.persona_pack import check_local_persona

            ok, detail = check_local_persona(ROOT / "persona.yaml")
            if not ok:
                raise DeployError(f"本地人设校验失败：{detail}")
            print(detail)
            return
        if sub == "list":
            packs = _run_persona_pack_cli("list")
            for p in packs:
                print(f"- {p['id']}: {p['title']}（知识库 {p['knowledge_count']} 篇）— {p['summary']}")
            return
        if sub == "validate" and len(extra_args) >= 2:
            info = _run_persona_pack_cli("validate", extra_args[1])
            print(
                f"校验通过：{info['title']} (id={info['id']}, 角色={info['persona_name']}, "
                f"知识库={info['knowledge_count']} 篇, 表情包={info['sticker_count']} 张, 音频={info['voice_count']} 个)"
            )
            return
        if sub in ("import", "apply", "switch") and len(extra_args) >= 2:
            source = extra_args[1]
            call_arg = extra_args[2] if len(extra_args) >= 3 else ""
            cmd_args = ["apply", source] + (["--owner-call", call_arg] if call_arg else [])
            applied = _run_persona_pack_cli(*cmd_args)
            print(
                f"已导入人设包「{applied['title']}」：角色={applied['persona_name']}，称呼={applied['owner_call']}，"
                f"知识库 {applied['knowledge_count']} 篇，表情包 {applied['sticker_count']} 张。"
            )
            return
        raise DeployError("用法：python deploy.py persona [list | check | validate <路径或ID> | apply <路径、ID或@local> [称呼]]")

    section("管理机器人人设包")
    action = ask_choice(
        "请选择人设包操作：",
        [
            ("import", "选择或导入人设包（支持 personas/ 内置包、外部目录或 .zip 压缩包）"),
            ("validate", "校验自定义人设包格式是否合法"),
            ("list", "查看 personas/ 下已发现的人设包列表"),
            ("local", "切回本地 persona.yaml（停用包知识、表情和音色）"),
            ("check", "仅校验本地 persona.yaml"),
        ],
        default_index=0,
    )
    if action in ("list", "check"):
        manage_persona([action])
    elif action == "local":
        manage_persona(["apply", "@local"])
    elif action == "validate":
        target = ask("请输入要校验的人设包 ID、目录路径或 .zip 文件路径")
        manage_persona(["validate", target])
    else:
        _select_and_import_pack()
        print("  下次启动时生效。在线切换请在 QQ 私聊发送 /人设包 切换。")


def _collect_tts_config(
    existing: dict,
    values: dict[tuple[str, str], object],
    force_reconfigure: bool = False,
    applied_pack: dict[str, Any] | None = None,
) -> None:
    """引导用户选择云端 API 或本地开源模型部署，并写入对应的 tts 配置项。"""
    existing_provider = config_value(existing, "tts", "provider")
    existing_url = config_value(existing, "tts", "base_url")
    existing_key = config_value(existing, "tts", "api_key")
    existing_ref = config_value(existing, "tts", "ref_audio_path")
    existing_launch = config_value(existing, "tts", "launch_cmd")

    already_configured = (
        not force_reconfigure
        and existing_provider in TTS_DEFAULT_URLS
        and bool(existing_url)
        and (bool(existing_key) or bool(existing_ref) or bool(existing_launch))
    )
    if already_configured:
        print(f"  已配置的语音方案：{existing_provider}（{existing_url}），保留现有配置。")
        for field_name in (
            "provider",
            "base_url",
            "api_key",
            "media_type",
            "ref_audio_path",
            "prompt_text",
            "reference_id",
            "model",
            "voice",
            "launch_cmd",
            "launch_cwd",
        ):
            val = config_value(existing, "tts", field_name)
            if val:
                values[("tts", field_name)] = val
        return

    mode = ask_choice(
        "请选择语音回复的部署方式：",
        [
            ("api", "云端 API 模式（推荐新手：0 显存占用，填 API Key 即可直接用）"),
            ("local", "本地开源模型部署（0 费用，自动下载模型，建议本机有 NVIDIA 独立显卡）"),
        ],
        default_index=0,
    )

    if mode == "api":
        api_vendor = ask_choice(
            "选择云端语音 API 服务商：",
            [
                ("deepseek", "DeepSeek 官方 TTS（最快捷：直接复用 DeepSeek API Key，内置 stella 女声 / tide 男声）"),
                ("siliconflow", "硅基流动 SiliconFlow（支持 CosyVoice2-0.5B / IndexTTS-2 / Fish-Speech 1.5）"),
                ("fish_audio", "Fish Audio 官方 API（海量社区真人/角色音色，口语感极强）"),
                ("custom", "自定义 OpenAI 兼容 /v1/audio/speech 接口"),
            ],
            default_index=0,
        )
        if api_vendor == "deepseek":
            ds_voice = ask_choice(
                "选择 DeepSeek 官方音色：",
                [
                    ("stella", "stella（温柔自然女声，默认）"),
                    ("tide", "tide（沉稳清晰男声）"),
                ],
                default_index=0,
            )
            values[("tts", "provider")] = "deepseek"
            values[("tts", "base_url")] = "https://api.deepseek.com"
            values[("tts", "api_key")] = ""
            values[("tts", "voice")] = ds_voice
            values[("tts", "media_type")] = "wav"
            values[("tts", "launch_cmd")] = ""
            values[("tts", "launch_cwd")] = ""
        elif api_vendor == "siliconflow":
            sf_model = ask_choice(
                "选择硅基流动语音模型：",
                [
                    ("FunAudioLLM/CosyVoice2-0.5B", "FunAudioLLM/CosyVoice2-0.5B（中文极稳、延迟低）"),
                    ("IndexTeam/IndexTTS-2", "IndexTeam/IndexTTS-2（B站开源，中文日常口语与情感自然）"),
                    ("fishaudio/fish-speech-1.5", "fishaudio/fish-speech-1.5（口语停顿感极强）"),
                ],
                default_index=0,
            )
            tts_api_key = ask("硅基流动 API Key（在 cloud.siliconflow.cn 获取）")
            default_voice = f"{sf_model}:anna"
            tts_voice = ask("音色名称（回车使用默认预置音色，也可填自定义音色 URI）", default=default_voice)
            values[("tts", "provider")] = "openai"
            values[("tts", "base_url")] = "https://api.siliconflow.cn/v1"
            values[("tts", "api_key")] = tts_api_key
            values[("tts", "model")] = sf_model
            values[("tts", "voice")] = tts_voice
            values[("tts", "media_type")] = "mp3"
            values[("tts", "launch_cmd")] = ""
            values[("tts", "launch_cwd")] = ""
        elif api_vendor == "fish_audio":
            tts_api_key = ask("Fish Audio API Key（在 fish.audio 获取）")
            ref_id = ask("Fish Audio 音色 reference_id（在官网音色页 URL 中获取，可回车留空稍后填写）", allow_empty=True)
            values[("tts", "provider")] = "fish_speech"
            values[("tts", "base_url")] = "https://api.fish.audio"
            values[("tts", "api_key")] = tts_api_key
            values[("tts", "reference_id")] = ref_id
            values[("tts", "media_type")] = "mp3"
            values[("tts", "launch_cmd")] = ""
            values[("tts", "launch_cwd")] = ""
        else:
            tts_url = ask("API 接口地址（例如 https://api.example.com/v1）")
            tts_api_key = ask("API Key")
            tts_model = ask("模型名称", default="tts-1")
            tts_voice = ask("音色名称", default="alloy")
            values[("tts", "provider")] = "openai"
            values[("tts", "base_url")] = tts_url
            values[("tts", "api_key")] = tts_api_key
            values[("tts", "model")] = tts_model
            values[("tts", "voice")] = tts_voice
            values[("tts", "media_type")] = "mp3"
            values[("tts", "launch_cmd")] = ""
            values[("tts", "launch_cwd")] = ""
        return

    # 本地开源模型部署
    local_choice = ask_choice(
        "选择要部署的本地开源语音模型（均需约 6~10 GB 硬盘，建议 NVIDIA 独显）：",
        [
            ("fish_speech", "Fish-Speech 1.5（日常聊天真人感/呼吸停顿最强，约占 4~6 GB 显存）"),
            ("cosyvoice2", "CosyVoice2-0.5B（中文极稳、自然流畅，约占 4~6 GB 显存）"),
            ("gpt_sovits", "GPT-SoVITS（特定角色音色还原度最高，约占 2.5~4 GB 显存）"),
        ],
        default_index=0,
    )
    spec = LOCAL_TTS_SPECS[local_choice]

    if ask_yes_no(f"现在自动下载并部署 {spec['name']} 到 {TTS_MODELS_DIR / local_choice} 吗？", default=True):
        launch_cwd_path, launch_cmd = install_local_tts(local_choice)
        launch_cwd = str(launch_cwd_path)
    else:
        launch_cwd = ask("已有整合包/模型所在目录（回车留空则手动启动）", allow_empty=True)
        launch_cmd = ask("自动启动命令（回车留空则手动启动）", allow_empty=True) if launch_cwd else ""

    values[("tts", "provider")] = spec["provider"]
    values[("tts", "base_url")] = spec["base_url"]
    values[("tts", "api_key")] = ""
    values[("tts", "media_type")] = "wav"
    values[("tts", "launch_cwd")] = launch_cwd
    values[("tts", "launch_cmd")] = launch_cmd

    pack_voice = (applied_pack or {}).get("default_voice_path") or ""
    pack_prompt = (applied_pack or {}).get("default_prompt_text") or ""
    pack_emo_refs = (applied_pack or {}).get("emotion_refs") or {}
    if pack_emo_refs:
        values[("tts", "emotion_refs")] = pack_emo_refs

    if local_choice == "gpt_sovits":
        ref_audio = ask("参考音频路径（必填，5~8 秒自然日常语气 wav/mp3，供 GPT-SoVITS 读取）", default=pack_voice)
        prompt_text = ask("参考音频对应的原话文字（带标点效果更自然）", default=pack_prompt)
        values[("tts", "ref_audio_path")] = ref_audio
        values[("tts", "prompt_text")] = prompt_text
    elif local_choice == "fish_speech":
        ref_audio = ask(
            "本地参考音频路径（可选，5~8 秒自然人声 wav/mp3，回车留空则用默认音色）",
            default=pack_voice,
            allow_empty=True,
        )
        prompt_text = ask("参考音频对应的原话文字", default=pack_prompt, allow_empty=True) if ref_audio else ""
        values[("tts", "ref_audio_path")] = ref_audio
        values[("tts", "prompt_text")] = prompt_text
    else:
        values[("tts", "model")] = "cosyvoice2"
        values[("tts", "voice")] = "default"
        ref_audio = ask(
            "本地参考音频路径（可选，回车留空则使用默认自然聊天语气）",
            default=pack_voice,
            allow_empty=True,
        )
        if ref_audio and launch_cmd:
            prompt_text = ask("参考音频对应的原话文字", default=pack_prompt, allow_empty=True)
            values[("tts", "ref_audio_path")] = ref_audio
            values[("tts", "prompt_text")] = prompt_text
            values[("tts", "launch_cmd")] = f'{launch_cmd} --ref-audio "{ref_audio}" --prompt-text "{prompt_text}"'


def configure_features() -> None:
    """按功能注册表升级配置并启用/关闭功能（无需重跑完整 setup）。"""
    if not CONFIG_PATH.is_file():
        raise DeployError(f"缺少 {CONFIG_PATH}，请先运行 python deploy.py setup")
    from bot.features import FEATURES, bulk_features, describe_toggle

    section("功能开关")
    print("开关会写入带注释的完整配置，并保留你已有的设置；修改前会备份 config.yaml.bak。")
    existing = read_existing_config()
    values: dict[tuple[str, str], object] = {}
    core = [feature for feature in FEATURES if feature.id in {"life", "personality"}]
    for feature in core:
        values[(feature.section, feature.key)] = ask_yes_no(
            f"启用{feature.label}？{describe_toggle(feature)}",
            default=_bool_default(existing, feature.section, feature.key, feature.default),
        )
    core_ids = {feature.id for feature in core}
    others = [feature for feature in bulk_features() if feature.id not in core_ids]
    if others and ask_yes_no(
        "是否同时调整其他已有功能开关（主动问候/成长/情绪/表情包/知识库）？",
        default=False,
    ):
        for feature in others:
            values[(feature.section, feature.key)] = ask_yes_no(
                f"启用{feature.label}？{describe_toggle(feature)}",
                default=_bool_default(existing, feature.section, feature.key, feature.default),
            )
        print("识图/语音/语义向量涉及额外配置或重启，请用 setup 或直接编辑 config.yaml。")
    write_config_yaml(values)
    print("配置已更新。重启机器人，或在 QQ 里发送 /重载 后生效。")
    if not values.get(("life", "enabled")):
        print("提示：生活模拟关闭时，/生活、/日记、/愿望 不会工作。")
    if not values.get(("personality", "enabled")):
        print("提示：人格属性关闭时，/人格 不会工作，语气也不会受属性影响。")


def configure_tts_only() -> None:
    """单独配置或切换语音回复方案（无需重跑完整 setup）。"""
    if not CONFIG_PATH.is_file():
        raise DeployError(f"缺少 {CONFIG_PATH}，请先运行 python deploy.py setup")
    section("配置语音回复（TTS）")
    existing = read_existing_config()
    values: dict[tuple[str, str], object] = {}
    if ask_yes_no("启用拟人化主动语音回复？", default=True):
        values[("tts", "enabled")] = True
        _collect_tts_config(existing, values, force_reconfigure=True)
    else:
        values[("tts", "enabled")] = False
    write_config_yaml(values)
    print(f"  已更新 {CONFIG_PATH}。如果机器人正在运行，在 QQ 私聊发送 /重载 即可生效。")


# -------------------- 协议端与机器人 --------------------


def configure_llbot_onebot(status) -> None:
    """打印在协议端里添加反向 WebSocket 需要的参数。"""
    config = _load_runtime_config().onebot
    host = connect_host(status.host)
    if ":" in host:
        host = f"[{host}]"
    notice(f"  OneBot 11 反向 WebSocket：ws://{host}:{status.port}{config.path}")
    notice(f"  消息格式选 array；Token：{'填写 config.yaml 中的 onebot.access_token' if config.access_token else '留空'}")


def is_port_listening(port: int, host: str = "127.0.0.1") -> bool:
    if not port:
        return False
    try:
        with socket.create_connection((connect_host(host), port), timeout=0.25):
            return True
    except OSError:
        return False


def _check_bind(host: str, port: int) -> None:
    """Test the configured listener address; listening on a port isn't proof of identity."""
    for family, kind, proto, _, addr in socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE):
        try:
            with socket.socket(family, kind, proto) as sock:
                if family == socket.AF_INET6:
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                if os.name == "nt":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(addr)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) in (10013, 10048):
                raise DeployError(f"端口冲突：{host}:{port} 不可绑定（已被占用或保留）") from exc
            raise


def _llbot_webui_responds() -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", LLBOT_WEBUI_PORT, timeout=0.75)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        body = response.read(64 * 1024).lower()
        return response.status == 200 and (b"llbot" in body or b"luckylillia" in body)
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _spawn(args, *, cwd: Path, env: dict | None = None, executable: Path | None = None) -> subprocess.Popen:
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen(args, cwd=cwd, env=env, executable=executable, **options)


def _ensure_llbot_temp_dir() -> None:
    """确保 plugin-onebot11 转码 SILK 时使用的旧版临时目录存在，避免 Cannot open SILK output。"""
    llbot_data = LLBOT_DIR / "bin" / "llbot" / "data"
    if llbot_data.is_dir():
        (llbot_data / "plugin-data" / "@luckylillia-dev+plugin-nt-protocol" / "temp").mkdir(parents=True, exist_ok=True)


def start_llbot() -> subprocess.Popen | None:
    section("启动 QQ 协议端")
    _ensure_llbot_temp_dir()
    if is_port_listening(LLBOT_WEBUI_PORT):
        if not _llbot_webui_responds():
            raise DeployError(f"端口冲突：{LLBOT_WEBUI_PORT} 被占用，未识别为 LLBot WebUI")
        print(f"  已识别 LLBot WebUI，跳过启动。")
        print(f"  控制台地址：http://127.0.0.1:{LLBOT_WEBUI_PORT}")
        return None
    if not LLBOT_EXE.is_file():
        raise DeployError(f"协议端不存在：{LLBOT_EXE}，请先运行 python deploy.py setup")
    print("  首次启动可能下载 Node.js 与协议端本体，并打开网页控制台。")
    notice("  请依次完成：")
    notice("    1. 填写 Auth Token（在 https://auth.luckylillia.com 获取）")
    notice("    2. 在登录页用手机 QQ 扫描二维码，登录机器人用的 QQ 号")
    notice("    3. 在「插件」里安装 OneBot 11，按下文的地址添加一条反向 WebSocket")
    return _spawn(
        [str(LLBOT_EXE), "--plugin", "@luckylillia-dev/plugin-nt-protocol", "--ntqq-mode=direct"],
        cwd=LLBOT_DIR,
    )


def start_bot() -> subprocess.Popen | None:
    section("启动机器人")
    if not CONFIG_PATH.is_file():
        raise DeployError(f"缺少 {CONFIG_PATH}，请先运行 python deploy.py setup")
    config = _load_runtime_config().onebot
    status = read_status(RUN_STATUS_PATH, expected_host=config.host, expected_port=config.port)
    if status is not None:
        notice(f"  已确认机器人在运行（PID {status.pid}），不重复启动。")
        configure_llbot_onebot(status)
        notice("  OneBot 已连接。" if status.onebot_connected else "  机器人正在等待 OneBot 连接。")
        return None
    if config.port:
        _check_bind(config.host, config.port)
    python = venv_python()
    print(f"  使用 {python} 启动 main.py")
    launch_id = uuid4().hex
    process = _spawn(
        [str(python), "main.py"], cwd=ROOT,
        env={**_utf8_env(), STATUS_ENV: str(RUN_STATUS_PATH), STATUS_LAUNCH_ID_ENV: launch_id, SKIP_ENV: "1"},
    )
    process.deploy_launch_id = launch_id
    return process


def _parse_local_port(url: str) -> tuple[bool, int | None]:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return False, None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return True, port


def start_tts() -> subprocess.Popen | None:
    tts = _load_runtime_config().tts
    if not tts.enabled:
        return None
    is_local, port = _parse_local_port(tts.base_url)
    if not is_local or port is None:
        return None
    section("启动本地语音服务（TTS）")
    host = urlparse(tts.base_url).hostname
    if is_port_listening(port, host):
        notice(f"  本地 TTS 端口 {port} 已有服务监听（身份未验证），不重复启动。")
        return None
    if not tts.launch_cmd:
        notice("  本地 TTS 未监听且未设置 tts.launch_cmd；需要时请手动启动。")
        return None
    cwd = CONFIG_PATH.parent / tts.launch_cwd
    if not cwd.is_dir():
        raise DeployError(f"tts.launch_cwd 指定的目录不存在：{cwd}")
    cmd = tts.launch_cmd.strip()
    if not cmd:
        raise DeployError("tts.launch_cmd 不能为空白")
    print(f"  在 {cwd} 中启动本地 TTS（{tts.provider}）")
    if os.name == "nt":
        # Preserve argument quoting, but resolve cwd-relative executables explicitly:
        # CreateProcess searches the caller's cwd, not the cwd passed for the child.
        first = next(iter(shlex.shlex(cmd, posix=False))) if cmd.startswith('"') else cmd.split(maxsplit=1)[0]
        candidate = cwd / first.strip('"')
        executable = next((p for p in (candidate, candidate.with_suffix(".exe")) if p.is_file()), None)
        return _spawn(cmd, cwd=cwd, executable=executable)
    return _spawn(shlex.split(cmd), cwd=cwd)


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt" and isinstance(process.pid, int):
            # LLBot also launches Node subprocesses; terminate only this owned tree.
            result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, timeout=5)
            if result.returncode:
                process.terminate()
        elif isinstance(process.pid, int):
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except (OSError, subprocess.TimeoutExpired):
        if process.poll() is None:
            process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name != "nt" and isinstance(process.pid, int):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait(timeout=5)


def _sync_installed_defaults() -> None:
    """更新后用新版本和项目依赖同步配置，避免复用已导入的旧模块。"""
    if not CONFIG_PATH.is_file():
        return
    python = VENV_PYTHON if VENV_PYTHON.is_file() else sys.executable
    try:
        result = subprocess.run([str(python), "-m", "bot.config_migration"], cwd=ROOT)
        if result.returncode == 0:
            return
    except OSError:
        pass
    notice("  配置同步未完成，将在下次启动时重试。")


def maybe_update() -> str:
    """普通离线/更新失败可以启动旧版本，未完成恢复则不允许启动。"""
    section("检查更新")
    if read_status(RUN_STATUS_PATH) is not None:
        notice("  机器人正在运行，跳过更新；请先停止机器人。")
        return "skipped"
    result = check_and_update(ROOT)
    if result.status == "blocked":
        raise DeployError(result.detail)
    if result.status in {"up-to-date", "updated", "recovered"}:
        notice(f"  {result.detail}")
        if result.requirements_changed:
            ok, detail = install_requirements(ROOT, str(VENV_PYTHON))
            if ok:
                notice("  依赖清单有变化，已重新安装依赖。")
            else:
                notice(f"  依赖安装失败，请手动运行 pip install -r requirements.txt：{detail}")
    else:
        notice(f"  跳过自动更新：{result.detail}")
    return result.status


def run_both(*, no_llbot: bool = False) -> None:
    running: dict[str, subprocess.Popen] = {}
    # 机器人已在运行时不改代码；父进程检查过后会通过环境变量阻止子进程重复检查。
    if os.environ.get(SKIP_ENV) != "1" and read_status(RUN_STATUS_PATH) is None:
        if maybe_update() in {"updated", "recovered"}:
            flags = ["--no-llbot"] if no_llbot else []
            os.execv(sys.executable, [sys.executable, str(ROOT / "deploy.py"), "run", "--no-update", *flags])
    if CONFIG_PATH.is_file() and read_status(RUN_STATUS_PATH) is None:
        # 协议端、语音服务和机器人必须读取同一版配置。
        from bot.config_migration import sync_defaults

        sync_defaults(CONFIG_PATH.parent)
    ensure_desktop_shortcut()
    try:
        if not no_llbot and (llbot := start_llbot()) is not None:
            running["LLBot"] = llbot
        try:
            if (tts := start_tts()) is not None:
                running["TTS"] = tts
        except (DeployError, OSError, ValueError) as exc:
            notice(f"  可选 TTS 启动失败，继续启动机器人：{exc}")
        bot = start_bot()
        if bot is not None:
            running["机器人"] = bot
        if not running:
            notice("没有需要启动的进程。")
            return
        notice("按 Ctrl+C 一起停止本脚本启动的进程。")
        connection = None
        deadline = time.monotonic() + 60
        last_status_version = None
        while True:
            for name, process in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                if name == "TTS":
                    notice(f"  可选 TTS 已退出（退出码 {code}），机器人继续运行。")
                    del running[name]
                else:
                    raise DeployError(f"{name} 已退出（退出码 {code}），请看上面的日志")
            if bot is not None:
                try:
                    stat = RUN_STATUS_PATH.stat()
                    version = (stat.st_mtime_ns, stat.st_ino)
                except OSError:
                    version = None
                if version is not None and version != last_status_version:
                    launch_id = bot.deploy_launch_id
                    # Windows' venv python.exe starts a separate Python process; correlate by launch ID.
                    state = read_status(RUN_STATUS_PATH, expected_launch_id=launch_id)
                    if state is not None:
                        if connection is None:
                            configure_llbot_onebot(state)
                        if state.onebot_connected != connection:
                            notice("  OneBot 已连接。" if state.onebot_connected else "  机器人已监听，等待 OneBot 连接。")
                        connection = state.onebot_connected
                        last_status_version = version
                if connection is None and time.monotonic() >= deadline:
                    raise DeployError("机器人未在 60 秒内报告可用的监听地址，请查看启动日志")
            if not running:
                return
            time.sleep(0.5)
    except KeyboardInterrupt:
        notice("\n正在停止……")
    finally:
        for name, process in reversed(list(running.items())):
            try:
                _stop_process(process)
            except (OSError, subprocess.TimeoutExpired) as exc:
                notice(f"  无法清理 {name}，请检查进程：{exc}")


# -------------------- 检查 --------------------


def _probe_llm(config) -> tuple[bool, str]:
    from openai import OpenAI

    try:
        with OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=10.0, max_retries=0) as client:
            response = client.chat.completions.create(
                model=config.model, messages=[{"role": "user", "content": "Reply OK."}], max_tokens=8,
            )
        return (True, "模型接受了聊天请求") if response.choices else (False, "模型未返回任何选项")
    except Exception as exc:
        # API exception messages may contain URL credentials or provider response bodies.
        status = getattr(exc, "status_code", None)
        return False, f"{type(exc).__name__}" + (f"（HTTP {status}）" if isinstance(status, int) else "")


def doctor(*, probe_model: bool = False, no_llbot: bool = False) -> int:
    section("环境检查")
    checks: list[tuple[str, bool, str]] = []

    checks.append(("Python 版本 >= 3.11", sys.version_info >= (3, 11), sys.version.split()[0]))
    checks.append(("虚拟环境", VENV_PYTHON.is_file(), str(VENV_DIR)))
    checks.append(("依赖清单", REQUIREMENTS.is_file(), str(REQUIREMENTS)))
    checks.append(("配置文件", CONFIG_PATH.is_file(), str(CONFIG_PATH)))
    persona_path = ROOT / "persona.yaml"
    if not no_llbot:
        checks.append(("协议端", LLBOT_EXE.is_file() or _llbot_webui_responds(), str(LLBOT_EXE)))

    deps_ok = False
    c = None
    warnings = []
    persona_data_dir = ROOT / "data"
    if (ROOT / ".git").exists() and shutil.which("git"):
        try:
            tracked = subprocess.run(
                ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", "--", "persona.yaml"],
                capture_output=True, timeout=5,
            )
            if tracked.returncode == 0:
                warnings.append("旧检出仍跟踪根 persona.yaml，无需取消跟踪。仅在原稿为唯一未暂存修改、"
                                "且远端不碰该路径时允许快进。发行版请只更新 persona.example.yaml。")
        except (OSError, subprocess.TimeoutExpired):
            pass
    if VENV_PYTHON.is_file():
        try:
            result = subprocess.run(
                [str(VENV_PYTHON), "-c", "import bot.onebot"],
                cwd=ROOT, env=_utf8_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            )
            deps_ok = result.returncode == 0
            lines = (result.stderr or "").strip().splitlines()
            checks.append(("依赖可导入", deps_ok, lines[-1] if not deps_ok and lines else ""))
        except (OSError, subprocess.TimeoutExpired) as exc:
            checks.append(("依赖可导入", False, type(exc).__name__))

    if VENV_PYTHON.is_file() and CONFIG_PATH.is_file():
        try:
            c = _load_runtime_config()
            persona_data_dir = (CONFIG_PATH.parent / c.memory.db_path).resolve().parent
            problems = []
            if not any(x > 0 and x != 123456789 for x in c.onebot.owner_qq):
                problems.append("onebot.owner_qq 未填写真实 QQ 号")
            if c.llm.api_key.strip() in {"", "sk-your-api-key"}:
                problems.append("llm.api_key 未填写实际凭据")
            try:
                parsed = urlparse(c.llm.base_url)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.port == 0:
                    problems.append("llm.base_url 不是有效的 HTTP(S) 地址")
            except ValueError:
                problems.append("llm.base_url 不是有效的 HTTP(S) 地址")
            checks.append(("配置校验", not problems, "；".join(problems)))
            if problems:
                c = None
        except (DeployError, ImportError, OSError) as exc:
            checks.append(("配置校验", False, str(exc)))

    if deps_ok:
        try:
            from bot.persona_pack import LOCAL_ID, check_local_persona, read_active_pack, selected_persona_path

            active = read_active_pack(persona_data_dir)
            using_pack = active is not None and active["id"] != LOCAL_ID
            selected = selected_persona_path(persona_path, persona_data_dir, active)
            label = f"包 {active['id']}" if using_pack else "本地"
            if not using_pack and not selected.exists() and selected.with_name("persona.example.yaml").is_file():
                selected = selected.with_name("persona.example.yaml")
                label += "，首次启动将从模板创建 persona.yaml"
            ok, detail = check_local_persona(selected)
            checks.append(("活动人设", ok, f"{label}（{selected}）：{detail}"))
            if using_pack and selected != persona_path:
                valid_local, local_detail = check_local_persona(persona_path)
                if not valid_local:
                    warnings.append(f"切回本地前请修复 {persona_path.name}：{local_detail}")
        except (ImportError, OSError, ValueError) as exc:
            checks.append(("活动人设", False, str(exc)))

    if c is not None:
        if c.embedding.enabled and c.embedding.provider == "local":
            model_dir = CONFIG_PATH.parent / c.embedding.model_dir
            required = [model_dir / name for name in ("model_quantized.onnx", "tokenizer.json")]
            checks.append(("已启用的本地向量模型", all(p.is_file() and p.stat().st_size for p in required), str(model_dir)))
        if c.tts.enabled:
            try:
                is_local, tts_port = _parse_local_port(c.tts.base_url)
                if is_local and tts_port and not is_port_listening(tts_port, urlparse(c.tts.base_url).hostname):
                    warnings.append("可选 TTS 尚未监听；如配置自动启动，请在 run 后复查")
            except ValueError:
                warnings.append("可选 TTS 地址无效")
        status = read_status(RUN_STATUS_PATH, expected_host=c.onebot.host, expected_port=c.onebot.port)
        if status is not None:
            notice(f"  机器人 PID {status.pid}，监听 {status.host}:{status.port}；OneBot {'已连接' if status.onebot_connected else '未连接'}")
        else:
            warnings.append("未确认机器人已监听，OneBot 连接未验证；启动后先在 QQ 发送 /使用菜单")
            if c.onebot.port:
                try:
                    _check_bind(c.onebot.host, c.onebot.port)
                except (OSError, DeployError) as exc:
                    checks.append(("机器人监听地址", False, str(exc)))
    if probe_model:
        ok, detail = _probe_llm(c.llm) if c is not None and deps_ok else (False, "请先修复环境和配置")
        checks.append(("对话模型请求", ok, detail))

    for name, ok, detail in checks:
        mark = "OK" if ok else "失败"
        print(f"  [{mark}] {name}：{detail}")
    for warning in warnings:
        print(f"  [提示] {warning}")

    failed = [name for name, ok, _ in checks if not ok]
    if failed:
        print(f"\n还有 {len(failed)} 项没准备好：{'、'.join(failed)}")
        return 1
    print("\n本地启动条件已满足。" if not probe_model else "\n本地启动条件及对话模型探测通过。")
    if not probe_model:
        print("未请求模型 API；需要时运行 python deploy.py doctor --probe-model。")
    return 0


# -------------------- 入口 --------------------


def _in_project_venv() -> bool:
    return Path(sys.prefix).resolve() == VENV_DIR.resolve()


def _run_in_venv(*args: str) -> int:
    process = subprocess.Popen([str(venv_python()), str(Path(__file__)), *args], cwd=ROOT, env=_utf8_env())
    try:
        return process.wait()
    except KeyboardInterrupt:
        # Both consoles receive Ctrl+C. Unlike subprocess.run's exception path,
        # let the child supervisor finish cleaning up the services it owns.
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            notice("  虚拟环境进程未及时退出，正在停止。")
            process.terminate()
            process.wait(timeout=5)
        return 130


SHORTCUT_NAME = "启动 Penguin-Bot.bat"
SHORTCUT_MARKER_NAME = ".desktop_shortcut.json"


def desktop_dir() -> Path | None:
    """返回当前用户的桌面目录；非 Windows 或找不到时返回 None。"""
    if os.name != "nt":
        return None
    script = "[Environment]::GetFolderPath('Desktop')"
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
        )
        candidate = Path(completed.stdout.strip())
        if completed.returncode == 0 and candidate.is_dir():
            return candidate
    except (OSError, subprocess.SubprocessError):
        pass
    fallback = Path.home() / "Desktop"
    return fallback if fallback.is_dir() else None


def _shortcut_content() -> bytes:
    """双击启动脚本：路径在生成时写入，venv 或项目目录缺失时给出可见提示。"""
    text = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "title Penguin-Bot\r\n"
        f'cd /d "{ROOT}" 2>nul\r\n'
        'if not exist "deploy.py" goto :missing\r\n'
        'if not exist ".venv\\Scripts\\python.exe" goto :novenv\r\n'
        '".venv\\Scripts\\python.exe" deploy.py run\r\n'
        "if errorlevel 1 pause\r\n"
        "exit /b\r\n"
        ":novenv\r\n"
        "echo 未找到虚拟环境，请先在项目目录运行 python deploy.py setup\r\n"
        "pause\r\n"
        "exit /b 1\r\n"
        ":missing\r\n"
        "echo 找不到项目目录，请重新运行 python deploy.py setup 生成快捷方式\r\n"
        "pause\r\n"
        "exit /b 1\r\n"
    )
    return text.encode("utf-8")


def _shortcut_marker() -> Path:
    return ROOT / SHORTCUT_MARKER_NAME


def _write_shortcut_marker(target: Path) -> None:
    try:
        _shortcut_marker().write_text(
            json.dumps({"shortcut": str(target), "root": str(ROOT)}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def create_desktop_shortcut(desktop: Path | None = None) -> Path | None:
    """在桌面生成双击启动脚本（等同 python deploy.py run）；失败返回 None。"""
    target_dir = desktop if desktop is not None else desktop_dir()
    if target_dir is None:
        return None
    target = target_dir / SHORTCUT_NAME
    try:
        target.write_bytes(_shortcut_content())
        _write_shortcut_marker(target)
    except OSError:
        return None
    return target


def ensure_desktop_shortcut() -> Path | None:
    """项目被移动后自动修复旧的桌面快捷方式；用户删掉时尊重删除、不再重建。"""
    marker = _shortcut_marker()
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or not info.get("shortcut"):
        return None
    target = Path(str(info["shortcut"]))
    if not target.is_file():
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    try:
        if target.read_bytes() == _shortcut_content():
            return target
        target.write_bytes(_shortcut_content())
        _write_shortcut_marker(target)
    except OSError:
        return None
    return target


def _finish_setup(*, no_llbot: bool = False, force: bool = False) -> int:
    from bot.config_migration import sync_defaults

    fresh = not CONFIG_PATH.exists()
    configure()
    sync_defaults(CONFIG_PATH.parent, fresh=fresh)
    if not no_llbot:
        install_llbot(force=True) if force else install_llbot()
    code = doctor(no_llbot=True) if no_llbot else doctor()
    if code == 0:
        command = "python deploy.py run" + (" --no-llbot" if no_llbot else "")
        print(f"\n部署完成。第一次启动请运行：{command}")
        if ask_yes_no("是否在桌面创建快捷启动脚本（双击即可运行 deploy.py run）？", default=True):
            shortcut = create_desktop_shortcut()
            if shortcut is not None:
                notice(f"  已创建桌面快捷方式：{shortcut}")
            else:
                notice("  未创建：找不到桌面目录（仅支持 Windows）。")
    return code


def setup(*, no_llbot: bool = False, force: bool = False) -> int:
    if sys.version_info < (3, 11):
        raise DeployError("需要 Python 3.11 或更高版本")
    setup_venv()
    if not _in_project_venv():
        flags = (["--no-llbot"] if no_llbot else []) + (["--force"] if force else [])
        return _run_in_venv("_finish_setup", *flags)
    return _finish_setup(no_llbot=no_llbot, force=force)


def interactive_menu() -> int:
    choice = ask_choice(
        "请选择要执行的操作：",
        [
            ("setup", "最小部署（准备环境、填写基础配置、安装 QQ 协议端）"),
            ("features", "启用/关闭生活模拟与人格属性（更新后补全新字段）"),
            ("run", "启动机器人与协议端"),
            ("persona", "管理或导入人设包（切换角色 / 导入 .zip / 校验模板）"),
            ("tts", "配置或部署语音回复（云端 API / 本地开源模型）"),
            ("doctor", "只检查环境"),
            ("model", "只下载本地向量模型"),
            ("update", "检查并更新到 GitHub 最新版本"),
        ],
    )
    return _dispatch(choice)


def _dispatch(command: str, *, extra=(), no_llbot=False, force=False, force_model=False, probe_model=False) -> int:
    if command in {"_finish_setup", "run", "doctor", "tts", "persona", "features"} and not _in_project_venv():
        if VENV_PYTHON.is_file():
            flags = (["--no-llbot"] if no_llbot else []) + (["--force"] if force else []) + (["--probe-model"] if probe_model else [])
            return _run_in_venv(command, *extra, *flags)
        if command != "doctor":
            venv_python()  # raises the actionable missing-venv error
    if command == "setup":
        return setup(no_llbot=no_llbot, force=force)
    if command == "_finish_setup":
        return _finish_setup(no_llbot=no_llbot, force=force)
    if command == "update":
        status = maybe_update()
        if status in {"updated", "recovered", "up-to-date"}:
            _sync_installed_defaults()
        return int(status in {"error", "unavailable"})
    if command == "run":
        run_both(no_llbot=no_llbot)
    elif command == "doctor":
        return doctor(probe_model=probe_model, no_llbot=no_llbot)
    elif command == "model":
        download_embedding_model(force=force or force_model)
    elif command == "tts":
        configure_tts_only()
    elif command == "features":
        configure_features()
    elif command == "persona":
        manage_persona(extra)
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="大肥鱼机器人的一键部署脚本")
    parser.add_argument(
        "command",
        nargs="?",
        choices=["setup", "run", "doctor", "model", "tts", "persona", "features", "update", "_finish_setup"],
        help="要执行的操作，省略时显示菜单",
    )
    parser.add_argument("extra", nargs="*", help="子命令附加参数（例如 persona validate <路径>）")
    parser.add_argument("--force", action="store_true", help="重新下载已经存在的模型与协议端")
    parser.add_argument("--force-model", action="store_true", help="只重新下载本地向量模型")
    parser.add_argument("--probe-model", "--probe-llm", action="store_true", help="doctor 时发出一次对话模型请求")
    parser.add_argument("--no-llbot", "--skip-llbot", action="store_true", help="使用自行管理的 OneBot 协议端")
    parser.add_argument("--no-update", action="store_true", help="启动时跳过自动更新检查")
    args = parser.parse_args()
    if args.probe_model and args.command != "doctor":
        parser.error("--probe-model 只能用于 doctor")
    if args.force_model and args.command != "model":
        parser.error("--force-model 只能用于 model")
    if args.no_update:
        os.environ[SKIP_ENV] = "1"

    try:
        if args.command is None:
            return interactive_menu()
        return _dispatch(
            args.command, extra=args.extra, force=args.force, force_model=args.force_model,
            probe_model=args.probe_model, no_llbot=args.no_llbot,
        )
    except (DeployError, OSError, ImportError) as exc:
        print()
        print(f"部署失败：{exc}")
        return 1
    except KeyboardInterrupt:
        print("\n已取消。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
