"""从 GitHub 自动检查并更新本地代码。

两种安装方式都支持，任何失败都只返回结果、不抛异常，保证机器人仍能启动：

- **git 克隆安装**：`git fetch` + `git pull --ff-only`，保留提交历史；
- **压缩包安装（没有 git、没有 GitHub 账号也行）**：匿名下载 GitHub 上最新的 zip 包，
  与本地逐文件对比后替换代码/文档；个人配置与数据目录（config.yaml、data/、personas/ 等）永不覆盖。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GITHUB_REPO = "Penguin-SAMA/Penguin-Bot"
BRANCH = "main"
REMOTE = "origin"
# 设为 "1" 时跳过自动更新；deploy.py 也用它避免父进程与子进程重复检查
SKIP_ENV = "PENGUIN_BOT_SKIP_UPDATE"
FETCH_TIMEOUT = 30.0
PULL_TIMEOUT = 120.0
INSTALL_TIMEOUT = 600.0
MARKER_NAME = ".update_state.json"

ZIP_URL = f"https://codeload.github.com/{GITHUB_REPO}/zip/refs/heads/{BRANCH}"
API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/commits/{BRANCH}"

# 禁止任何交互式凭据输入，避免启动时卡住
_GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_ASKPASS": "echo"}

# 压缩包更新时永不覆盖的个人配置与数据目录
_ARCHIVE_SKIP_PREFIXES = (
    ".git/",
    ".venv/",
    "data/",
    "models/",
    "llbot/",
    "tts_models/",
    "knowledge/",
    "stickers/",
    "personas/",
    ".test_work/",
    "__pycache__/",
)
_ARCHIVE_SKIP_NAMES = {"config.yaml", "config.yaml.bak", "persona.yaml"}

Runner = Callable[[Path, list[str], float], subprocess.CompletedProcess]
Fetcher = Callable[[float], "tuple[str | None, bytes]"]


@dataclass(frozen=True)
class UpdateResult:
    status: str  # updated | up-to-date | skipped | unavailable | error
    detail: str = ""
    old_commit: str = ""
    new_commit: str = ""
    requirements_changed: bool = False


def _git_env() -> dict[str, str]:
    return {**os.environ, **_GIT_ENV}


def _git(root: Path, args: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=_git_env(),
    )


def requirements_digest(root: Path) -> str:
    try:
        return hashlib.sha256(_normalize_newlines((root / "requirements.txt").read_bytes())).hexdigest()
    except OSError:
        return ""


def _normalize_newlines(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _short(commit: str) -> str:
    return commit[:8] if commit else "?"


def _last_line(text: str) -> str:
    lines = (text or "").strip().splitlines()
    return lines[-1].strip() if lines else ""


def _is_official(remote: str) -> bool:
    url = remote.strip().lower().rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    return "github.com" in url and GITHUB_REPO.lower() in url


def _failure(prefix: str, completed: subprocess.CompletedProcess) -> UpdateResult:
    detail = _last_line(completed.stderr) or _last_line(completed.stdout) or f"退出码 {completed.returncode}"
    return UpdateResult("error", f"{prefix}：{detail}")


# -------------------- git 安装 --------------------


def _update_from_git(
    root: Path,
    *,
    timeout: float,
    runner: Runner | None,
    which: Callable[[str], str | None],
) -> UpdateResult:
    run = runner or _git
    if which("git") is None:
        return UpdateResult("error", "已安装 git 版本，但找不到 git 命令，无法自动更新")
    try:
        remote = run(root, ["remote", "get-url", REMOTE], timeout).stdout.strip()
        if not _is_official(remote):
            return UpdateResult("unavailable", f"更新源不是 {GITHUB_REPO}，已跳过自动更新")
        branch = run(root, ["rev-parse", "--abbrev-ref", "HEAD"], timeout).stdout.strip()
        if branch != BRANCH:
            return UpdateResult("skipped", f"当前不在 {BRANCH} 分支，跳过自动更新")
        dirty = run(root, ["status", "--porcelain", "--untracked-files=no"], timeout).stdout.strip()
        if dirty:
            return UpdateResult("skipped", "工作区有未提交改动，跳过自动更新")
        before = run(root, ["rev-parse", "HEAD"], timeout).stdout.strip()
        requirements_before = requirements_digest(root)
        fetched = run(root, ["fetch", "--quiet", REMOTE, BRANCH], timeout)
        if fetched.returncode != 0:
            return _failure("无法读取远端（可能离线或需要登录 GitHub）", fetched)
        behind = int(run(root, ["rev-list", "--count", f"HEAD..{REMOTE}/{BRANCH}"], timeout).stdout.strip() or "0")
        if behind <= 0:
            return UpdateResult("up-to-date", f"已是最新版本（{_short(before)}）", old_commit=before, new_commit=before)
        pulled = run(root, ["pull", "--ff-only", "--quiet", REMOTE, BRANCH], PULL_TIMEOUT)
        if pulled.returncode != 0:
            return UpdateResult(
                "error",
                f"拉取更新失败：{_last_line(pulled.stderr) or '本地与远端可能已分叉'}",
                old_commit=before,
            )
        after = run(root, ["rev-parse", "HEAD"], timeout).stdout.strip()
        return UpdateResult(
            "updated",
            f"已更新 {_short(before)} → {_short(after)}",
            old_commit=before,
            new_commit=after,
            requirements_changed=requirements_digest(root) != requirements_before,
        )
    except subprocess.TimeoutExpired:
        return UpdateResult("error", "检查更新超时（离线或网络较慢），已跳过")
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
        return UpdateResult("error", f"检查更新失败：{type(exc).__name__}: {exc}")


# -------------------- 压缩包安装（无需 git / GitHub 账号） --------------------


def _http_get(url: str, timeout: float) -> bytes:
    headers = {"User-Agent": "penguin-bot-updater/1.0", "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _default_fetcher(timeout: float) -> tuple[str | None, bytes]:
    commit: str | None = None
    try:
        payload = json.loads(_http_get(API_URL, timeout))
        if isinstance(payload, dict) and isinstance(payload.get("sha"), str):
            commit = payload["sha"]
    except (OSError, ValueError, urllib.error.HTTPError):
        commit = None
    return commit, _http_get(ZIP_URL, timeout)


def _should_update(rel: str) -> bool:
    normalized = rel.replace("\\", "/")
    if normalized in _ARCHIVE_SKIP_NAMES:
        return False
    if normalized.endswith(".pyc"):
        return False
    if "/__pycache__/" in normalized:
        return False
    return not any(normalized.startswith(prefix) for prefix in _ARCHIVE_SKIP_PREFIXES)


def _archive_members(archive: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        names = bundle.namelist()
        if not names:
            return {}
        top = names[0].split("/", 1)[0] + "/"
        members: dict[str, bytes] = {}
        for name in names:
            if not name.startswith(top) or name.endswith("/"):
                continue
            rel = name[len(top):]
            if rel and _should_update(rel):
                members[rel] = bundle.read(name)
    return members


def _same_bytes(path: Path, expected: bytes) -> bool:
    try:
        # 忽略 CRLF/LF 差异：Windows 上写出的文件可能是 CRLF，避免每次启动都误判为有更新。
        return _normalize_newlines(path.read_bytes()) == _normalize_newlines(expected)
    except OSError:
        return False


def _write_marker(root: Path, commit: str | None) -> None:
    try:
        (root / MARKER_NAME).write_text(
            json.dumps({"commit": commit or "", "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def _read_marker(root: Path) -> dict:
    try:
        data = json.loads((root / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _backup_and_replace(root: Path, members: dict[str, bytes], changed: list[str]) -> None:
    backup_dir = root / "data" / "update_backup" / time.strftime("%Y%m%d-%H%M%S")
    for rel in changed:
        target = root / rel
        if target.is_file():
            backup = backup_dir / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copy2(target, backup)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.update")
        temp.write_bytes(members[rel])
        os.replace(temp, target)


def _update_from_archive(root: Path, fetcher: Fetcher, timeout: float) -> UpdateResult:
    try:
        commit, archive = fetcher(timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403, 404}:
            return UpdateResult(
                "unavailable",
                "仓库需要登录或不存在，当前无法匿名更新；请重新运行 install.ps1，或设置 GITHUB_TOKEN 后重试",
            )
        return UpdateResult("error", f"下载更新包失败：HTTP {exc.code}")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return UpdateResult("error", f"下载更新包失败：{type(exc).__name__}: {exc}")
    try:
        members = _archive_members(archive)
    except zipfile.BadZipFile:
        return UpdateResult("error", "更新包损坏，已跳过")
    if not members:
        return UpdateResult("error", "更新包里没有可更新的文件，已跳过")

    changed = [rel for rel, data in members.items() if not _same_bytes(root / rel, data)]
    if not changed:
        _write_marker(root, commit)
        marker_commit = commit or _read_marker(root).get("commit") or ""
        return UpdateResult(
            "up-to-date",
            f"已是最新版本（{_short(marker_commit)}）" if marker_commit else "已是最新版本（无需下载）",
            old_commit=marker_commit,
            new_commit=marker_commit,
        )

    old_commit = str(_read_marker(root).get("commit", ""))
    requirements_before = requirements_digest(root)
    try:
        _backup_and_replace(root, members, changed)
    except OSError as exc:
        return UpdateResult("error", f"写入新版本失败（已更新的文件下次启动会继续）：{exc}")
    _write_marker(root, commit)
    requirements_changed = requirements_digest(root) != requirements_before
    suffix = "（已备份旧文件到 data/update_backup）"
    detail = f"已更新 {len(changed)} 个文件（无需 git 安装）{suffix}"
    return UpdateResult(
        "updated",
        detail,
        old_commit=old_commit,
        new_commit=commit or "",
        requirements_changed=requirements_changed,
    )


# -------------------- 对外入口 --------------------


def check_and_update(
    root: Path,
    *,
    timeout: float = FETCH_TIMEOUT,
    runner: Runner | None = None,
    which: Callable[[str], str | None] = shutil.which,
    zip_fetcher: Fetcher | None = None,
) -> UpdateResult:
    """检查 GitHub 上的 main 是否有更新；失败一律返回结果，不抛异常。

    `.git` 存在时走 git fast-forward；否则匿名下载 GitHub 压缩包并按文件对比更新。
    """
    root = Path(root)
    if (root / ".git").exists():
        return _update_from_git(root, timeout=timeout, runner=runner, which=which)
    return _update_from_archive(root, zip_fetcher or _default_fetcher, timeout)


def install_requirements(root: Path, python_exe: str, *, timeout: float = INSTALL_TIMEOUT) -> tuple[bool, str]:
    """更新后依赖清单有变化时补装依赖；失败只返回原因，不抛异常。"""
    try:
        completed = subprocess.run(
            [python_exe, "-m", "pip", "install", "--disable-pip-version-check", "-r", str(Path(root) / "requirements.txt")],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(root),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if completed.returncode == 0:
        return True, ""
    detail = _last_line(completed.stderr) or _last_line(completed.stdout) or f"退出码 {completed.returncode}"
    return False, detail
