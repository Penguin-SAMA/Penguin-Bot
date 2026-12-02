"""一键部署脚本：准备 Python 环境、下载本地向量模型、引导填写配置、启动协议端与机器人。

只使用标准库，可以在没有装任何第三方包的情况下运行：

    python deploy.py            # 按菜单选择
    python deploy.py setup      # 完整部署
    python deploy.py run        # 启动机器人与协议端
    python deploy.py doctor     # 检查环境

脚本不会覆盖已有的 config.yaml 里已填好的值；某项已经配置好时会跳过并说明。
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import venv
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CONFIG_PATH = ROOT / "config.yaml"
LLBOT_DIR = ROOT / "llbot"
LLBOT_EXE = LLBOT_DIR / ("LuckyLillia.exe" if os.name == "nt" else "LuckyLillia")
LLBOT_WEBUI_PORT = 3080
MODEL_DIR = ROOT / "models" / "bge-m3-onnx"
TTS_MODELS_DIR = ROOT / "tts_models"
DATA_DIR = ROOT / "data"
REQUIREMENTS = ROOT / "requirements.txt"

LLBOT_RELEASE_URL = (
    "https://github.com/LuckyLilliaDev/LuckyLilliaBot/releases/latest/download/LuckyLillia-CLI-win-x64.zip"
)
# 默认使用国内 hf-mirror 镜像站，如需切换可在环境变量中覆盖 HF_ENDPOINT
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
EMBEDDING_MODEL_REPO = "onnx-community/bge-m3-ONNX"
TTS_DEFAULT_URLS = {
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
    """流式下载到目标文件；失败时删掉半成品再抛出。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "dafeiyu-deploy/1.0"})
    total = 0
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as handle:
        while chunk := response.read(DOWNLOAD_CHUNK):
            handle.write(chunk)
            total += len(chunk)
            print(f"\r  已下载 {total / 1024 / 1024:6.1f} MB", end="", flush=True)
    print()
    if total == 0:
        destination.unlink()
        raise DeployError(f"下载内容为空：{url}")


def download_embedding_model(force: bool = False) -> None:
    """下载 bge-m3 的量化 ONNX 模型与分词器文件（约 560 MB）。"""
    section("下载本地向量模型（bge-m3 量化 ONNX，约 560 MB）")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for remote in EMBEDDING_MODEL_FILES:
        target = MODEL_DIR / Path(remote).name
        if target.is_file() and not force:
            print(f"  已存在，跳过：{target.name}")
            continue
        print(f"  从 {HF_ENDPOINT} 下载 {remote}")
        download(f"{HF_ENDPOINT}/{EMBEDDING_MODEL_REPO}/resolve/main/{remote}", target)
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
    archive = LLBOT_DIR.with_suffix(".zip")
    download(LLBOT_RELEASE_URL, archive)
    shutil.unpack_archive(str(archive), str(LLBOT_DIR))
    archive.unlink()
    if not LLBOT_EXE.is_file():
        raise DeployError(f"解压后没有找到 {LLBOT_EXE.name}，请检查压缩包内容")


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
    if target_dir.is_dir() and (target_dir / ".git").exists() and not force:
        print(f"  源码目录已存在，跳过克隆：{target_dir}")
    else:
        if target_dir.exists() and force:
            shutil.rmtree(target_dir)
        clone_cmd = ["git", "clone", "--depth", "1"]
        if choice == "cosyvoice2":
            clone_cmd.append("--recursive")
        clone_cmd.extend([spec["git_url"], str(target_dir)])
        print(f"  克隆官方仓库：{spec['git_url']}")
        if subprocess.run(clone_cmd, cwd=TTS_MODELS_DIR).returncode != 0:
            raise DeployError(f"克隆 {spec['name']} 仓库失败，请检查网络连接")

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
    weights_dir.mkdir(parents=True, exist_ok=True)
    if any(weights_dir.iterdir()) and not force:
        print(f"  模型权重目录非空，跳过下载：{weights_dir}")
    else:
        print(f"  从镜像站（{HF_ENDPOINT}）下载模型权重：{spec['hf_repo']} -> {weights_dir}")
        dl_code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={spec['hf_repo']!r}, local_dir={str(weights_dir)!r}, endpoint={HF_ENDPOINT!r})"
        )
        dl_env = {**os.environ, "HF_ENDPOINT": HF_ENDPOINT}
        if subprocess.run([str(tts_python), "-c", dl_code], cwd=target_dir, env=dl_env).returncode != 0:
            raise DeployError(f"下载 {spec['hf_repo']} 模型权重失败，请检查网络或代理设置")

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


def read_existing_config() -> dict:
    """读取已有的 config.yaml；没有装 PyYAML 时用一个够用的简易解析器。"""
    if not CONFIG_PATH.is_file():
        return {}
    text = CONFIG_PATH.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise DeployError(f"{CONFIG_PATH} 顶层不是键值对")
    return data


def _parse_simple_yaml(text: str) -> dict:
    """只支持本项目配置用到的两层结构与标量列表，用于在装依赖前读取已填的值。"""
    data: dict = {}
    current: dict | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0:
            key = stripped.rstrip(":")
            current = {}
            data[key] = current
            continue
        if current is None:
            continue
        if stripped.startswith("- "):
            # 列表项挂到上一个键下，例如 owner_qq 的 QQ 号
            for existing_key in reversed(list(current)):
                if isinstance(current[existing_key], list):
                    current[existing_key].append(stripped[2:].strip().strip('"').strip("'"))
                    break
            continue
        key, _, value = stripped.partition(":")
        value = value.strip().strip('"').strip("'")
        current[key] = [] if not value else value
    return data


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


def write_config_yaml(values: dict[tuple[str, str], object]) -> None:
    """按 config.example.yaml 的结构写入 config.yaml，只替换需要用户填写的字段。

    values 的键是 (配置段, 字段名)。模板里自带的示例值（例如示例 QQ 号）会被替换或删除。
    """
    template = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    output: list[str] = []
    section_name = ""
    skip_template_list_items = False

    for line in template.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if indent == 0 and stripped.endswith(":") and not stripped.startswith("#"):
            section_name = stripped[:-1]
            skip_template_list_items = False

        key = next(
            (k for k in values if k[0] == section_name and stripped.startswith(f"{k[1]}:")),
            None,
        )
        if key is not None:
            prefix = line[:indent]
            value = values[key]
            if isinstance(value, list):
                output.append(f"{prefix}{key[1]}:")
                output.extend(f"{prefix}  - {json.dumps(item, ensure_ascii=False)}" for item in value)
                skip_template_list_items = True
            else:
                output.append(f"{prefix}{key[1]}: {json.dumps(value, ensure_ascii=False)}")
            continue

        if stripped.startswith("- "):
            if skip_template_list_items:
                # 模板里该列表自带的示例项已被替换
                continue
            output.append(line)
            continue
        skip_template_list_items = False
        output.append(line)

    CONFIG_PATH.write_text("\n".join(output) + "\n", encoding="utf-8")


def configure() -> None:
    section("选择机器人人设包")
    applied_pack = _configure_persona_in_setup()

    section("填写配置")
    print("配置文件里已经填好的项会保留，只询问还空着的项。")
    existing = read_existing_config()

    owner_qq = config_value(existing, "onebot", "owner_qq")
    if not owner_qq.isdigit() or owner_qq == "123456789":
        owner_qq = ask("你自己的 QQ 号（只有这个号能私聊机器人）")
        if not owner_qq.isdigit() or owner_qq == "123456789":
            raise DeployError("请填写真实的纯数字 QQ 号")
    else:
        print(f"  已配置的 QQ 号：{owner_qq}")

    api_key = config_value(existing, "llm", "api_key")
    if needs(api_key, ("sk-your-api-key",)):
        api_key = ask("DeepSeek API Key（在 platform.deepseek.com 创建）")
        if not api_key.startswith("sk-"):
            print("  提示：DeepSeek 的 Key 通常以 sk- 开头，请确认没有复制错。")

    base_url = config_value(existing, "llm", "base_url")
    model = config_value(existing, "llm", "model")
    if base_url and model:
        print(f"  已配置的模型：{model}（接口 {base_url}）")
    else:
        base_url = base_url or "https://api.deepseek.com"
        model = model or "deepseek-flash"
        if not ask_yes_no(f"对话模型使用 {model}（接口 {base_url}）吗？", default=True):
            base_url = ask("模型接口地址")
            model = ask("模型名称")

    json_mode = config_value(existing, "llm", "json_mode")
    if json_mode not in ("json_object", "json_schema"):
        json_mode = ask_choice(
            "后台记忆整理要求模型输出 JSON 的方式（按接口支持选择）：",
            [
                ("json_object", "json_object：只保证输出是合法 JSON，DeepSeek 用这个"),
                ("json_schema", "json_schema：按字段强制约束输出，OpenAI / Ollama / 本地模型用这个"),
            ],
            default_index=0,
        )
    else:
        print(f"  已配置的 JSON 输出方式：{json_mode}")

    embedding_value = config_value(existing, "embedding", "enabled")
    if embedding_value:
        embedding_enabled = embedding_value.lower() == "true"
        print(f"  已配置的语义向量开关：{'启用' if embedding_enabled else '关闭'}")
    else:
        embedding_enabled = ask_yes_no(
            f"启用本地语义向量检索吗？（模型已在 {MODEL_DIR.name}，运行占用约 900 MB 内存）",
            default=True,
        )

    vision_value = config_value(existing, "vision", "enabled")
    if vision_value:
        vision_enabled = vision_value.lower() == "true"
        print(f"  已配置的识图开关：{'启用' if vision_enabled else '关闭'}")
    else:
        vision_enabled = ask_yes_no("允许机器人看你发的图片吗？（DeepSeek 可直接识图）", default=True)

    tts_value = config_value(existing, "tts", "enabled")
    if tts_value:
        tts_enabled = tts_value.lower() == "true"
        print(f"  已配置的语音回复开关：{'启用' if tts_enabled else '关闭'}")
    else:
        print()
        print("  [语音功能说明] 开启后，大肥鱼会在合适气氛（安慰、晚安、吐槽、主动问候/提醒）")
        print("  或你要求时发送自然语音；支持「云端 API（0 显存）」与「本地开源模型」两种方式。")
        tts_enabled = ask_yes_no("是否启用拟人化主动语音回复？", default=False)

    values: dict[tuple[str, str], object] = {
        ("onebot", "owner_qq"): [int(owner_qq)],
        ("llm", "api_key"): api_key,
        ("llm", "base_url"): base_url,
        ("llm", "model"): model,
        ("llm", "json_mode"): json_mode,
        ("embedding", "enabled"): embedding_enabled,
        ("embedding", "provider"): "local",
        ("vision", "enabled"): vision_enabled,
        ("vision", "mode"): "direct",
        ("tts", "enabled"): tts_enabled,
    }
    if embedding_enabled:
        values[("embedding", "model_dir")] = MODEL_DIR.relative_to(ROOT).as_posix()

    if tts_enabled:
        _collect_tts_config(existing, values, applied_pack=applied_pack)

    write_config_yaml(values)
    print(f"  已写入 {CONFIG_PATH}")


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


def _select_and_import_pack(*, allow_keep: bool) -> dict[str, Any] | None:
    packs: list[dict[str, Any]] = _run_persona_pack_cli("list")
    options: list[tuple[str, str]] = [
        (p["id"], f"{p['title']}（设定知识库 {p['knowledge_count']} 篇）— {p['summary']}")
        for p in packs
    ]
    options.append(("__external__", "从外部目录或 .zip 压缩包导入自定义人设包"))
    if allow_keep:
        options.append(("__keep__", "保留当前已有的 persona.yaml 不改动"))

    choice = ask_choice(
        "请选择要使用的机器人人设包（也可参考 personas/AGENT_PROMPT_人设卡制作规范.md 让你的 Agent 定制）：",
        options,
        default_index=0,
    )
    if choice == "__keep__":
        return None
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


def _configure_persona_in_setup() -> dict[str, Any] | None:
    active_file = DATA_DIR / "active_persona_pack.json"
    if active_file.is_file():
        active = json.loads(active_file.read_text(encoding="utf-8"))
        print(f"  当前已激活人设包：{active.get('title')}（角色：{active.get('persona_name')}，称呼：{active.get('owner_call')}）")
        if not ask_yes_no("是否更换或重新导入其他人设包？", default=False):
            return None
    return _select_and_import_pack(allow_keep=True)


def manage_persona(extra_args: list[str] | None = None) -> None:
    """独立的人设包管理入口：支持列表、校验与导入切换。"""
    if extra_args:
        sub = extra_args[0].lower()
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
        if sub in ("import", "apply") and len(extra_args) >= 2:
            source = extra_args[1]
            call_arg = extra_args[2] if len(extra_args) >= 3 else ""
            cmd_args = ["apply", source] + (["--owner-call", call_arg] if call_arg else [])
            applied = _run_persona_pack_cli(*cmd_args)
            print(
                f"已导入人设包「{applied['title']}」：角色={applied['persona_name']}，称呼={applied['owner_call']}，"
                f"知识库 {applied['knowledge_count']} 篇，表情包 {applied['sticker_count']} 张。"
            )
            return
        raise DeployError("用法：python deploy.py persona [list | validate <路径或ID> | import <路径或ID> [称呼]]")

    section("管理机器人人设包")
    action = ask_choice(
        "请选择人设包操作：",
        [
            ("import", "选择或导入人设包（支持 personas/ 内置包、外部目录或 .zip 压缩包）"),
            ("validate", "校验自定义人设包格式是否合法"),
            ("list", "查看 personas/ 下已发现的人设包列表"),
        ],
        default_index=0,
    )
    if action == "list":
        manage_persona(["list"])
    elif action == "validate":
        target = ask("请输入要校验的人设包 ID、目录路径或 .zip 文件路径")
        manage_persona(["validate", target])
    else:
        _select_and_import_pack(allow_keep=False)
        print("  如果机器人正在运行，在 QQ 私聊发送 /重载（或直接用 /人设包 切换）即可生效。")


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
                ("siliconflow", "硅基流动 SiliconFlow（支持 CosyVoice2-0.5B / IndexTTS-2 / Fish-Speech 1.5）"),
                ("fish_audio", "Fish Audio 官方 API（海量社区真人/角色音色，口语感极强）"),
                ("custom", "自定义 OpenAI 兼容 /v1/audio/speech 接口"),
            ],
            default_index=0,
        )
        if api_vendor == "siliconflow":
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


def configure_tts_only() -> None:
    """单独配置或切换语音回复方案（无需重跑完整 setup）。"""
    if not CONFIG_PATH.is_file():
        raise DeployError(f"缺少 {CONFIG_PATH}，请先运行 python deploy.py setup")
    section("配置语音回复（TTS）")
    existing = read_existing_config()
    values: dict[tuple[str, str], object] = {}
    for sec in ("onebot", "llm", "embedding", "vision"):
        sec_data = existing.get(sec)
        if isinstance(sec_data, dict):
            for k, v in sec_data.items():
                values[(sec, k)] = v
    if ask_yes_no("启用拟人化主动语音回复？", default=True):
        values[("tts", "enabled")] = True
        _collect_tts_config(existing, values, force_reconfigure=True)
    else:
        values[("tts", "enabled")] = False
    write_config_yaml(values)
    print(f"  已更新 {CONFIG_PATH}。如果机器人正在运行，在 QQ 私聊发送 /重载 即可生效。")


# -------------------- 协议端与机器人 --------------------


def configure_llbot_onebot() -> None:
    """打印在协议端里添加反向 WebSocket 需要的参数。"""
    config = read_existing_config()
    port = config_value(config, "onebot", "port") or "8080"
    path = config_value(config, "onebot", "path") or "/onebot/v11/ws"
    token = config_value(config, "onebot", "access_token")
    print(f"  需要在协议端 WebUI 里为 OneBot 11 添加一条反向 WebSocket：ws://127.0.0.1:{port}{path}")
    notice(f"  消息格式选 array，Token：{token or '留空'}")


def is_port_listening(port: int) -> bool:
    """检查本机端口是否已被占用，用来识别已经在运行的协议端或机器人。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start_llbot() -> subprocess.Popen | None:
    section("启动 QQ 协议端")
    if is_port_listening(LLBOT_WEBUI_PORT):
        print(f"  {LLBOT_WEBUI_PORT} 端口已有服务在监听，认为协议端已在运行，跳过启动。")
        print(f"  控制台地址：http://127.0.0.1:{LLBOT_WEBUI_PORT}")
        configure_llbot_onebot()
        return None
    if not LLBOT_EXE.is_file():
        raise DeployError(f"协议端不存在：{LLBOT_EXE}，请先运行 python deploy.py setup")
    process = subprocess.Popen(
        [str(LLBOT_EXE), "--plugin", "@luckylillia-dev/plugin-nt-protocol", "--ntqq-mode=direct"],
        cwd=LLBOT_DIR,
    )
    print("  首次启动会自动下载 Node.js 与协议端本体，并打开网页控制台。")
    notice("  请依次完成：")
    notice("    1. 填写 Auth Token（在 https://auth.luckylillia.com 获取）")
    notice("    2. 在登录页用手机 QQ 扫描二维码，登录机器人用的 QQ 号")
    notice("    3. 在「插件」里安装 OneBot 11，按下文的地址添加一条反向 WebSocket")
    configure_llbot_onebot()
    return process


def start_bot() -> subprocess.Popen | None:
    section("启动机器人")
    config = read_existing_config()
    port = int(config_value(config, "onebot", "port") or 8080)
    if is_port_listening(port):
        print(f"  {port} 端口已有服务在监听，认为机器人已在运行，跳过启动。")
        return None
    python = venv_python()
    if not CONFIG_PATH.is_file():
        raise DeployError(f"缺少 {CONFIG_PATH}，请先运行 python deploy.py setup")
    print(f"  使用 {python} 启动 main.py")
    return subprocess.Popen([str(python), "main.py"], cwd=ROOT)


def _parse_local_port(url: str) -> tuple[bool, int | None]:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return False, None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return True, port


def start_tts() -> subprocess.Popen | None:
    config = read_existing_config()
    if config_value(config, "tts", "enabled").lower() != "true":
        return None
    section("启动本地语音服务（TTS）")
    provider = config_value(config, "tts", "provider") or "gpt_sovits"
    base_url = config_value(config, "tts", "base_url") or TTS_DEFAULT_URLS.get(provider, "http://127.0.0.1:9880")
    is_local, port = _parse_local_port(base_url)
    if is_local and port is not None and is_port_listening(port):
        print(f"  {port} 端口已有服务在监听，认为本地 TTS 服务（{provider}）已在运行，跳过启动。")
        return None
    launch_cmd = config_value(config, "tts", "launch_cmd")
    launch_cwd = config_value(config, "tts", "launch_cwd")
    if not launch_cmd:
        notice(f"  未检测到本地 TTS 服务在监听（{base_url}）。")
        notice("  请手动启动你的本地 TTS 服务，或在 config.yaml 填写 tts.launch_cmd 让本脚本自动拉起。")
        return None
    cwd = Path(launch_cwd) if launch_cwd else ROOT
    if not cwd.is_dir():
        raise DeployError(f"tts.launch_cwd 指定的目录不存在：{cwd}")
    cmd_args = shlex.split(launch_cmd, posix=(os.name != "nt"))
    print(f"  在 {cwd} 中启动本地 TTS（{provider}）：{launch_cmd}")
    return subprocess.Popen(cmd_args, cwd=cwd)


def run_both() -> None:
    llbot = start_llbot()
    tts = start_tts()
    time.sleep(3)
    bot = start_bot()
    running = [p for p in (bot, tts, llbot) if p is not None]
    if not running:
        notice()
        notice("协议端和机器人都在运行中，没有需要启动的进程。")
        return
    notice()
    notice("按 Ctrl+C 一起停止本脚本启动的进程。")
    try:
        while True:
            for process in running:
                if process.poll() is not None:
                    raise DeployError(f"进程已退出（退出码 {process.returncode}），请看上面的日志")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在停止……")
    finally:
        for process in running:
            if process.poll() is None:
                process.terminate()
        for process in running:
            if process.poll() is None:
                process.wait(timeout=15)


# -------------------- 检查 --------------------


def doctor() -> None:
    section("环境检查")
    checks: list[tuple[str, bool, str]] = []

    checks.append(("Python 版本 >= 3.11", sys.version_info >= (3, 11), sys.version.split()[0]))
    checks.append(("虚拟环境", VENV_PYTHON.is_file(), str(VENV_DIR)))
    checks.append(("依赖清单", REQUIREMENTS.is_file(), str(REQUIREMENTS)))
    checks.append(("配置文件", CONFIG_PATH.is_file(), str(CONFIG_PATH)))
    checks.append(("人设文件", (ROOT / "persona.yaml").is_file(), str(ROOT / "persona.yaml")))
    checks.append(
        (
            "本地向量模型",
            (MODEL_DIR / "model_quantized.onnx").is_file() and (MODEL_DIR / "tokenizer.json").is_file(),
            str(MODEL_DIR),
        )
    )
    checks.append(("协议端", LLBOT_EXE.is_file(), str(LLBOT_EXE)))

    if VENV_PYTHON.is_file():
        result = subprocess.run(
            [str(VENV_PYTHON), "-c", "import websockets, openai, yaml, pydantic, numpy, PIL"],
            cwd=ROOT,
            env=_utf8_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        checks.append(
            (
                "依赖可导入",
                result.returncode == 0,
                (result.stderr or "").strip().splitlines()[-1] if result.returncode and (result.stderr or "").strip() else "",
            )
        )

    if CONFIG_PATH.is_file() and VENV_PYTHON.is_file():
        probe_code = (
            "import json; from bot.config import load_config; "
            f"c = load_config({str(CONFIG_PATH)!r}); "
            "print(json.dumps({'model': c.llm.model, 'owner_qq': c.onebot.owner_qq, 'api_key': c.llm.api_key, "
            "'tts_enabled': c.tts.enabled, 'tts_provider': c.tts.provider, 'tts_base_url': c.tts.base_url}, ensure_ascii=False))"
        )
        cfg_res = subprocess.run(
            [str(VENV_PYTHON), "-c", probe_code],
            cwd=ROOT,
            env=_utf8_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if cfg_res.returncode == 0:
            c_info = json.loads(cfg_res.stdout)
            placeholders: list[str] = []
            if c_info["owner_qq"] == [123456789]:
                placeholders.append("onebot.owner_qq 仍是示例值 123456789")
            if c_info["api_key"] == "sk-your-api-key":
                placeholders.append("llm.api_key 仍是示例占位符")
            if placeholders:
                checks.append(("配置已填写真实凭据", False, "；".join(placeholders) + "（请运行 python deploy.py setup 或编辑 config.yaml）"))
            else:
                checks.append(("配置校验通过", True, f"模型 {c_info['model']}，白名单 {c_info['owner_qq']}"))
            if c_info["tts_enabled"]:
                is_local, tts_port = _parse_local_port(c_info["tts_base_url"])
                if is_local and tts_port is not None:
                    online = is_port_listening(tts_port)
                    detail = (
                        f"{c_info['tts_provider']} 已在线（{c_info['tts_base_url']}）"
                        if online
                        else f"{c_info['tts_provider']} 未监听（{c_info['tts_base_url']}，请先启动或配置 tts.launch_cmd）"
                    )
                    checks.append(("本地语音服务", online, detail))
                else:
                    checks.append(("语音服务地址", True, f"{c_info['tts_provider']}（{c_info['tts_base_url']}）"))
        else:
            err_msg = (cfg_res.stderr or cfg_res.stdout or "").strip().splitlines()[-1]
            checks.append(("配置校验通过", False, err_msg))

    for name, ok, detail in checks:
        mark = "OK  " if ok else "缺失"
        print(f"  [{mark}] {name}：{detail}")

    failed = [name for name, ok, _ in checks if not ok]
    if failed:
        print()
        print(f"还有 {len(failed)} 项没准备好：{'、'.join(failed)}")
    else:
        print()
        print("全部就绪，可以运行 python deploy.py run 启动。")


# -------------------- 入口 --------------------


def setup() -> None:
    setup_venv()
    download_embedding_model()
    install_llbot()
    configure()
    doctor()
    print()
    print("部署完成。第一次启动请运行：python deploy.py run")


def interactive_menu() -> None:
    choice = ask_choice(
        "请选择要执行的操作：",
        [
            ("setup", "完整部署（准备环境、选择人设包、下载模型、填写配置）"),
            ("run", "启动机器人与协议端"),
            ("persona", "管理或导入人设包（切换角色 / 导入 .zip / 校验模板）"),
            ("tts", "配置或部署语音回复（云端 API / 本地开源模型）"),
            ("doctor", "只检查环境"),
            ("model", "只下载本地向量模型"),
        ],
    )
    {
        "setup": setup,
        "run": run_both,
        "persona": manage_persona,
        "tts": configure_tts_only,
        "doctor": doctor,
        "model": download_embedding_model,
    }[choice]()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="大肥鱼机器人的一键部署脚本")
    parser.add_argument(
        "command",
        nargs="?",
        choices=["setup", "run", "doctor", "model", "tts", "persona"],
        help="要执行的操作，省略时显示菜单",
    )
    parser.add_argument("extra", nargs="*", help="子命令附加参数（例如 persona validate <路径>）")
    parser.add_argument("--force", action="store_true", help="重新下载已经存在的模型与协议端")
    parser.add_argument("--force-model", action="store_true", help="只重新下载本地向量模型")
    args = parser.parse_args()

    try:
        if args.command == "setup":
            setup()
        elif args.command == "run":
            run_both()
        elif args.command == "doctor":
            doctor()
        elif args.command == "model":
            download_embedding_model(force=args.force or args.force_model)
        elif args.command == "tts":
            configure_tts_only()
        elif args.command == "persona":
            manage_persona(args.extra)
        else:
            interactive_menu()
    except DeployError as exc:
        print()
        print(f"部署失败：{exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n已取消。")
        sys.exit(130)


if __name__ == "__main__":
    main()
