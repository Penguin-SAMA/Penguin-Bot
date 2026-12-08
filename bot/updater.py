"""从 GitHub 自动检查并更新本地代码。

Git 和 ZIP 都安装已检查的提交。ZIP 先备份再替换；未完成的事务必须恢复后才能启动。
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import ntpath
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Callable
from uuid import uuid4

GITHUB_REPO = "Penguin-SAMA/Penguin-Bot"
BRANCH = "main"
REMOTE = "origin"
# 设为 "1" 时跳过自动更新；deploy.py 也用它避免父进程与子进程重复检查
SKIP_ENV = "PENGUIN_BOT_SKIP_UPDATE"
FETCH_TIMEOUT = 30.0
PULL_TIMEOUT = 120.0
INSTALL_TIMEOUT = 600.0
MARKER_NAME = ".update_state.json"

ZIP_URL = f"https://codeload.github.com/{GITHUB_REPO}/zip/{{commit}}"
API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/commits/{BRANCH}"

# 禁止任何交互式凭据输入，避免启动时卡住
_GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_ASKPASS": "echo",
            "GIT_OPTIONAL_LOCKS": "0", "GIT_LITERAL_PATHSPECS": "1"}

_ROOT_FILES = {"main.py", "deploy.py", "install.ps1", "requirements.txt", "README.md",
               "config.example.yaml", "persona.example.yaml"}
_MANAGED_SUFFIXES = {"bot": {".py"}, "tests": {".py", ".txt", ".json", ".yaml"}, "docs": {".md"}}
_SHA = re.compile(r"[0-9a-f]{40}\Z")
_BACKUPS = "data/update_backup"
_PENDING = f"{_BACKUPS}/pending.json"
# During a *first* upgrade the installed entrypoints may predate journals.
# Install the compatible stdlib recovery module and both startup gates first,
# and keep those gates until last when rolling back to the legacy application.
_BOOT_ORDER = {"bot/updater.py": 0, "main.py": 1, "deploy.py": 2}


def _install_order(path: str) -> tuple[int, str]:
    return _BOOT_ORDER.get(path, 3), path

Runner = Callable[[Path, list[str], float], subprocess.CompletedProcess]
Fetcher = Callable[[float], "tuple[str | None, bytes]"]


@dataclass(frozen=True)
class UpdateResult:
    status: str  # updated | up-to-date | skipped | unavailable | error | recovered | blocked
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
    repo = GITHUB_REPO.lower()
    return url in {f"https://github.com/{repo}", f"git@github.com:{repo}", f"ssh://git@github.com/{repo}"}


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
    expected_target: str | None = None,
) -> UpdateResult:
    run = runner or _git
    def output(args):
        proc = run(root, args, timeout)
        if proc.returncode:
            raise OSError(_last_line(proc.stderr) or f"git {args[0]} 失败")
        return proc.stdout

    if which("git") is None:
        return UpdateResult("error", "已安装 git 版本，但找不到 git 命令，无法自动更新")
    try:
        remote = output(["remote", "get-url", REMOTE]).strip()
        if not _is_official(remote):
            return UpdateResult("unavailable", f"更新源不是 {GITHUB_REPO}，已跳过自动更新")
        branch = output(["rev-parse", "--abbrev-ref", "HEAD"]).strip()
        if branch != BRANCH:
            return UpdateResult("skipped", f"当前不在 {BRANCH} 分支，跳过自动更新")
        dirty = output(["status", "--porcelain", "--untracked-files=no"]).splitlines()
        # Freeze the legacy tracked blob in the release tree. Git leaves an unrelated
        # unstaged edit alone in a fast-forward; never stash, untrack or clear staging.
        if dirty and dirty != [" M persona.yaml"]:
            return UpdateResult("skipped", "工作区有未提交改动，跳过自动更新")
        before = output(["rev-parse", "HEAD"]).strip()
        requirements_before = requirements_digest(root)
        fetched = run(root, ["fetch", "--quiet", REMOTE, BRANCH], timeout)
        if fetched.returncode != 0:
            return _failure("无法读取远端（可能离线或需要登录 GitHub）", fetched)
        target = output(["rev-parse", "--verify", "FETCH_HEAD^{commit}"]).strip()
        if not (_SHA.fullmatch(target) and _SHA.fullmatch(before)):
            return UpdateResult("error", "无法确认本地与远端提交，未更新")
        if expected_target and target != expected_target:
            return UpdateResult("skipped", "远端提交与安装器的快照不同；请重跑安装器")
        behind = int(output(["rev-list", "--count", f"HEAD..{target}"]).strip())
        if behind <= 0:
            if expected_target and before != target:
                return UpdateResult("skipped", "本地 HEAD 不是安装器检查的提交；保留本地提交，未运行安装")
            return UpdateResult("up-to-date", f"已是最新版本（{_short(before)}）", old_commit=before, new_commit=before)
        paths = [p for p in output(["diff", "--no-renames", "--name-only", "-z", before, target]).split("\0") if p]
        if any(p.casefold() == "persona.yaml" or p.casefold().startswith("persona.yaml/") for p in paths):
            return UpdateResult("skipped", "远端会更改或删除根 persona.yaml，未合并；请使用独立新目录安装，保留原检出。")
        if any(p != ".gitignore" and not _should_update(p) for p in paths):
            return UpdateResult("skipped", "远端提交也改动了非受管文件；请先备份并手动检查，本次未更新")
        if paths and output(["ls-files", "--others", "-z", "--", *paths]):
            return UpdateResult("skipped", "更新路径与未跟踪的本地文件重叠；已保留本地文件，未合并")
        _atomic_json(_local(root, _PENDING), {"kind": "git", "before": before, "target": target,
                                             "paths": paths})
        pulled = run(root, ["merge", "--ff-only", "--no-autostash", "--no-overwrite-ignore", "--quiet", target], PULL_TIMEOUT)
        if pulled.returncode != 0:
            return UpdateResult(
                "error",
                f"拉取更新失败：{_last_line(pulled.stderr) or '本地与远端可能已分叉'}",
                old_commit=before,
            )
        after = output(["rev-parse", "HEAD"]).strip()
        if after != target:
            return UpdateResult("blocked", "Git 未安装到已检查的提交；请检查 git status")
        _local(root, _PENDING).unlink()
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
    try:
        payload = json.loads(_http_get(API_URL, timeout))
    except ValueError:
        return None, b""
    commit = payload.get("sha") if isinstance(payload, dict) else None
    if not isinstance(commit, str) or not _SHA.fullmatch(commit):
        return None, b""
    return commit, _http_get(ZIP_URL.format(commit=commit), timeout)


def _plain_name(part: str) -> bool:
    return bool(part and not part.startswith(".") and not part.endswith((".", " "))
                and not any(ord(c) < 32 or c in '\\:<>|"?*' for c in part)
                and not (ntpath.isreserved(part) if hasattr(ntpath, "isreserved") else PureWindowsPath(part).is_reserved()))


def _should_update(rel: str) -> bool:
    if rel in _ROOT_FILES:
        return True
    parts = rel.split("/")
    return (len(parts) > 1 and parts[0] in _MANAGED_SUFFIXES
            and Path(parts[-1]).suffix in _MANAGED_SUFFIXES[parts[0]]
            and "__pycache__" not in parts and all(_plain_name(p) for p in parts))


def _archive_members(archive: bytes, commit: str) -> dict[str, bytes]:
    top = GITHUB_REPO.split("/")[1] + "-" + commit + "/"
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        members: dict[str, bytes] = {}
        seen: set[str] = set()
        for info in bundle.infolist():
            name = info.orig_filename
            if not name.startswith(top):
                raise ValueError("ZIP 快照与已检查的提交不一致")
            rel = name[len(top):]
            if info.is_dir() or not _should_update(rel):
                continue
            mode = stat.S_IFMT(info.external_attr >> 16)
            if mode not in {0, stat.S_IFREG} or rel.casefold() in seen:
                raise ValueError(f"非普通或重复的发布文件：{rel}")
            seen.add(rel.casefold())
            members[rel] = bundle.read(info)
    return members


def _local(base: Path, rel: str) -> Path:
    """Only descend through ordinary directories/files, including on Windows (junctions)."""
    path = base
    for part in rel.split("/"):
        path /= part
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError(f"不更新链接路径：{path}")
        if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
            raise OSError(f"不是普通文件或目录：{path}")
    return path


def _bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _atomic_json(path: Path, obj: dict) -> None:
    _atomic_bytes(path, json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def _marker(root: Path) -> dict:
    try:
        value = json.loads(_bytes(_local(root, MARKER_NAME)) or b"{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


@contextmanager
def _update_lock(root: Path):
    lock = _local(root, f"{_BACKUPS}/update.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError("另一个进程正在检查或恢复更新，请稍后重试") from exc
        yield


def _recover(root: Path, runner: Runner) -> UpdateResult | None:
    pending = _local(root, _PENDING)
    data = _bytes(pending)
    if data is None:
        return None
    # Never retire an unreadable journal or silently skip a missing/corrupt backup.
    state = json.loads(data)
    if not isinstance(state, dict):
        raise ValueError("无效的更新日志")
    installed = ""
    requirements_changed = False
    if state.get("kind") == "git":
        head = runner(root, ["rev-parse", "HEAD"], FETCH_TIMEOUT)
        paths = state["paths"]
        if not isinstance(paths, list) or not all(isinstance(p, str) and (_should_update(p) or p == ".gitignore") for p in paths):
            raise ValueError("Git 更新清单无效")
        status = runner(root, ["status", "--porcelain", "--untracked-files=all", "--", *paths], FETCH_TIMEOUT) if paths else None
        if (head.returncode or (status and (status.returncode or status.stdout))
                or head.stdout.strip() not in (state["before"], state["target"])):
            raise ValueError("Git 工作区未恢复。请先备份手改，检查 git status 并恢复到一致的 HEAD 后重试")
        if head.stdout.strip() == state["target"]:
            installed = state["target"]
            requirements_changed = "requirements.txt" in paths
    elif state.get("kind") == "zip":
        tx = state["backup"]
        files = state["files"]
        if not isinstance(tx, str) or not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{32}", tx) or not isinstance(files, dict):
            raise ValueError("无效的 ZIP 备份记录")
        marker = _marker(root)
        if marker.get("transaction") == tx:
            installed = marker["commit"]
            requirements_changed = "requirements.txt" in files
        else:
            # Backups remain intact throughout recovery, including retries after interruption.
            for rel in sorted(files, key=_install_order, reverse=True):
                digest = files[rel]
                if not _should_update(rel):
                    raise ValueError("无效的 ZIP 备份路径")
                target = _local(root, rel)
                if digest is None:
                    target.unlink(missing_ok=True)
                else:
                    old = _local(root, f"{_BACKUPS}/{tx}/{rel}").read_bytes()
                    if hashlib.sha256(old).hexdigest() != digest:
                        raise ValueError(f"备份不完整：{rel}")
                    if _bytes(target) != old:
                        _atomic_bytes(target, old)
    else:
        raise ValueError("无法识别的更新事务")
    pending.unlink()
    return UpdateResult("recovered", "已确认上次更新已安装" if installed else "已恢复上次中断的更新",
                        new_commit=installed, requirements_changed=requirements_changed)


def _blocked(exc: Exception) -> UpdateResult:
    return UpdateResult("blocked", f"更新未恢复，不能启动；请保留 {_BACKUPS}/ 并在解除文件占用后重试：{exc}")


def recover_pending_update(root: Path) -> UpdateResult | None:
    """Offline startup gate; --no-update skips the network, never a pending transaction."""
    try:
        root = Path(root).resolve()
        if not _local(root, f"{_BACKUPS}/update.lock").exists() and not _local(root, _PENDING).exists():
            return None
        with _update_lock(root):
            return _recover(root, _git)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        return _blocked(exc)


def _update_from_archive(root: Path, fetcher: Fetcher, timeout: float) -> UpdateResult:
    try:
        commit, archive = fetcher(timeout)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code in {401, 403, 404}:
            return UpdateResult(
                "unavailable",
                "仓库需要登录或不存在，当前无法匿名更新；请重新运行 install.ps1，或设置 GITHUB_TOKEN 后重试",
            )
        return UpdateResult("error", f"下载更新包失败：HTTP {exc.code}")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return UpdateResult("error", f"下载更新包失败：{type(exc).__name__}: {exc}")
    if not isinstance(commit, str) or not _SHA.fullmatch(commit):
        return UpdateResult("unavailable", "无法确定远端提交，未安装 ZIP")
    members = _archive_members(archive, commit)
    return _install_members(root, commit, members)


def _install_members(root: Path, commit: str, members: dict[str, bytes]) -> UpdateResult:
    if not members:
        return UpdateResult("error", "更新包里没有可更新的文件，已跳过")

    marker = _marker(root)
    old_commit = str(marker.get("commit", ""))
    # Only retire obsolete files previously recorded by this updater; do not infer
    # ownership by scanning a legacy installation (it may contain local modules).
    prior = marker.get("files", [])
    if not isinstance(prior, list) or not all(isinstance(p, str) and _should_update(p) for p in prior):
        raise ValueError("本地受管文件清单无效")
    retired = set(prior) - members.keys()
    if retired.intersection(_BOOT_ORDER):
        raise ValueError("发行快照缺少启动或恢复入口，未更新")
    if os.name == "nt" and {p.casefold() for p in retired} & {p.casefold() for p in members}:
        raise ValueError("发行快照仅变更了受管路径大小写，无法安全原地替换")
    changed = {}
    for rel in sorted(set(members) | retired, key=_install_order):
        old = _bytes(_local(root, rel))
        new = members.get(rel)
        if old is None or new is None:
            same = old == new
        else:
            same = _normalize_newlines(old) == _normalize_newlines(new)
        if not same:
            changed[rel] = old
    next_marker = {"commit": commit, "files": sorted(members), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not changed:
        if old_commit != commit or prior != next_marker["files"]:
            _atomic_json(_local(root, MARKER_NAME), next_marker)
        return UpdateResult("up-to-date", f"已是最新版本（{_short(commit)}）", old_commit, commit)

    tx = time.strftime("%Y%m%d-%H%M%S-") + uuid4().hex
    backup = _local(root, f"{_BACKUPS}/{tx}")
    backup.mkdir()
    files = {}
    for rel, old in changed.items():
        files[rel] = None if old is None else hashlib.sha256(old).hexdigest()
        if old is not None:
            _atomic_bytes(backup / rel, old)
        if rel in members:
            _atomic_bytes(backup / ".stage" / rel, members[rel])
    _atomic_bytes(backup / "CHANGES.txt", ("\n".join(changed) + "\n").encode())
    # No live file is touched before the complete backup + journal exist.
    pending = _local(root, _PENDING)
    _atomic_json(pending, {"kind": "zip", "backup": tx, "files": files})
    for rel in changed:
        target = _local(root, rel)
        if rel in retired:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(backup / ".stage" / rel, target)
    _atomic_json(_local(root, MARKER_NAME), {**next_marker, "transaction": tx})
    pending.unlink()
    return UpdateResult("updated", f"已更新 {len(changed)} 个文件，旧文件已备份到 {_BACKUPS}/{tx}",
                        old_commit, commit, "requirements.txt" in changed)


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
    root = Path(root).resolve()

    def install():
        if (root / ".git").exists():
            return _update_from_git(root, timeout=timeout, runner=runner, which=which)
        return _update_from_archive(root, zip_fetcher or _default_fetcher, timeout)

    return _update_transaction(root, runner or _git, install)


def _update_transaction(root: Path, run: Runner, install: Callable[[], UpdateResult]) -> UpdateResult:
    try:
        with _update_lock(root):
            recovered = _recover(root, run)
            if recovered:
                return recovered
            try:
                result = install()
            except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
                result = UpdateResult("error", f"更新失败：{exc}")
            if result.status == "error":
                recovered = _recover(root, run)
                if recovered and recovered.new_commit:
                    return recovered
            return result
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        return _blocked(exc)


def bootstrap_install(root: Path, snapshot: Path, commit: str) -> int:
    """Run from the *new* release, not the potentially old/half-written installation.

    install.ps1 stages an isolated clone or pinned archive before invoking this
    entry. ZIP installs share the normal allowlist, backups, transaction and marker.
    """
    from .run_status import STATUS_RELATIVE_PATH, read_status

    root, snapshot = Path(root).resolve(), Path(snapshot).resolve()
    if root == snapshot or snapshot.is_relative_to(root) or not _SHA.fullmatch(commit):
        raise ValueError("需要独立的、固定提交的发行快照")
    if read_status(root / STATUS_RELATIVE_PATH) is not None:
        print("请停止正在运行的机器人，再重新运行安装器。")
        return 1

    def install() -> UpdateResult:
        if (root / ".git").exists():
            return _update_from_git(root, runner=None, which=shutil.which, timeout=FETCH_TIMEOUT, expected_target=commit)
        members = {rel: _local(snapshot, rel).read_bytes() for rel in _ROOT_FILES if (snapshot / rel).is_file()}
        for directory in _MANAGED_SUFFIXES:
            for entry in _local(snapshot, directory).rglob("*"):
                rel = entry.relative_to(snapshot).as_posix()
                if _should_update(rel) and _local(snapshot, rel).is_file():
                    members[rel] = entry.read_bytes()
        if not {"deploy.py", "main.py", "bot/updater.py", "requirements.txt", "persona.example.yaml"} <= members.keys():
            return UpdateResult("error", "发行快照不完整；旧安装未修改")
        return _install_members(root, commit, members)

    result = _update_transaction(root, _git, install)
    if result.status == "recovered":
        print(result.detail)
        result = _update_transaction(root, _git, install)
    print(result.detail)
    return int(result.status not in {"updated", "up-to-date"})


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
