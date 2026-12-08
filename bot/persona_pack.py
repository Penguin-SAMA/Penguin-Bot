from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import PersonaConfig, load_config, load_persona
from .knowledge import IGNORED_FILENAMES, SUPPORTED_EXTENSIONS, split_text_chunks
from .stickers import STICKER_EXTENSIONS, detect_image_extension

VOICE_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
PERSONA_SUBDIR = "_persona"
ACTIVE_PACK_FILE = "active_persona.json"
_LEGACY_PACK_FILE = "active_persona_pack.json"
LOCAL_ID = "@local"
_ACTIVATION_JOURNAL = ".persona_pack_activation"
_ACTIVATION_LOCK = ".persona_pack_activation.lock"


class VoiceAssetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    file: str = Field(min_length=1)
    prompt_text: str = ""
    prompt_lang: str = "zh"


class PersonaPackManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,48}$")
    title: str = Field(min_length=1, max_length=60)
    summary: str = Field(min_length=1, max_length=200)
    author: str = ""
    version: str = "1.0"
    tags: list[str] = Field(default_factory=list)
    recommended_owner_call: str = ""
    default_voice: VoiceAssetSpec | None = None
    emotion_voices: dict[str, VoiceAssetSpec] = Field(default_factory=dict)


@dataclass
class ValidatedPack:
    manifest: PersonaPackManifest
    persona: PersonaConfig
    pack_dir: Path
    knowledge_files: list[Path]
    sticker_files: list[Path]
    voice_files: list[Path]


@dataclass
class AppliedPackResult:
    pack_id: str
    title: str
    persona_name: str
    owner_call: str
    knowledge_count: int
    sticker_count: int
    default_voice_path: str
    default_prompt_text: str
    default_prompt_lang: str
    emotion_refs: dict[str, dict[str, str]]


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须是键值对: {path}")
    return data


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """安全解压 .zip 人设包，防御路径穿越（Zip Slip），并自动剥离单层外层目录。"""
    resolved_root = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"压缩包含有非法路径条目: {member.filename}")
            dest = (resolved_root / member_path).resolve()
            if not dest.is_relative_to(resolved_root):
                raise ValueError(f"压缩包条目越界: {member.filename}")
        zf.extractall(resolved_root)

    if (resolved_root / "pack.yaml").is_file():
        return resolved_root
    subdirs = [p for p in resolved_root.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))]
    if len(subdirs) == 1 and (subdirs[0] / "pack.yaml").is_file():
        return subdirs[0]
    raise ValueError(f"压缩包根目录或唯一顶层目录中未找到 pack.yaml: {zip_path}")


@contextmanager
def open_pack_source(source: str | Path, personas_dir: Path | None = None) -> Iterator[Path]:
    """将包 ID、本地目录或 .zip 压缩包统一解析为可读目录路径。"""
    raw = str(source).strip()
    candidate = Path(raw)
    if not candidate.exists() and personas_dir is not None:
        by_id = personas_dir / raw
        if by_id.exists():
            candidate = by_id

    if not candidate.exists():
        raise FileNotFoundError(f"找不到人设包路径或 ID: {source}")

    if candidate.is_dir():
        yield candidate.resolve()
        return

    if candidate.is_file() and candidate.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="persona_pack_") as tmp:
            yield _safe_extract_zip(candidate, Path(tmp))
        return

    raise ValueError(f"人设包来源必须是目录或 .zip 文件: {candidate}")


def _verify_voice_spec(voices_dir: Path, spec: VoiceAssetSpec, label: str) -> Path:
    resolved_voices = voices_dir.resolve()
    audio_path = (resolved_voices / spec.file).resolve()
    if not audio_path.is_relative_to(resolved_voices):
        raise ValueError(f"{label} 音频路径越界: {spec.file}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"{label} 指定的参考音频不存在: {audio_path}")
    if audio_path.suffix.lower() not in VOICE_EXTENSIONS:
        raise ValueError(f"{label} 不支持的音频格式 {audio_path.suffix}: {spec.file}")
    return audio_path


def validate_pack_dir(pack_dir: Path) -> ValidatedPack:
    """严格校验标准人设包目录结构、Schema、UTF-8 知识库与多媒体资源。"""
    pack_yaml = pack_dir / "pack.yaml"
    persona_yaml = pack_dir / "persona.yaml"
    if not pack_yaml.is_file():
        raise FileNotFoundError(f"人设包缺少 pack.yaml: {pack_dir}")
    if not persona_yaml.is_file():
        raise FileNotFoundError(f"人设包缺少 persona.yaml: {pack_dir}")

    manifest = PersonaPackManifest.model_validate(_read_yaml_dict(pack_yaml))
    persona = load_persona(persona_yaml)

    kb_files: list[Path] = []
    kb_dir = pack_dir / "knowledge"
    if kb_dir.is_dir():
        for path in sorted(kb_dir.rglob("*")):
            if not path.is_file() or path.name.lower() in IGNORED_FILENAMES:
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"knowledge/ 目录存在不支持的文件格式（仅允许 .md / .txt）: {path.name}")
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"知识库文档必须是 UTF-8 编码: {path.relative_to(kb_dir)}") from exc
            if not split_text_chunks(content, 500, 80):
                raise ValueError(f"知识库文档内容为空: {path.relative_to(kb_dir)}")
            kb_files.append(path)

    stk_files: list[Path] = []
    stk_dir = pack_dir / "stickers"
    if stk_dir.is_dir():
        for path in sorted(stk_dir.iterdir()):
            if not path.is_file() or path.name.lower() in IGNORED_FILENAMES:
                continue
            if path.suffix.lower() not in STICKER_EXTENSIONS:
                raise ValueError(f"stickers/ 目录存在不支持的图片后缀: {path.name}")
            detect_image_extension(path.read_bytes())
            stk_files.append(path)

    voice_files: list[Path] = []
    voices_dir = pack_dir / "voices"
    if manifest.default_voice is not None:
        voice_files.append(_verify_voice_spec(voices_dir, manifest.default_voice, "default_voice"))
    for emo_key, spec in manifest.emotion_voices.items():
        audio = _verify_voice_spec(voices_dir, spec, f"emotion_voices.{emo_key}")
        if audio not in voice_files:
            voice_files.append(audio)

    return ValidatedPack(
        manifest=manifest,
        persona=persona,
        pack_dir=pack_dir,
        knowledge_files=kb_files,
        sticker_files=stk_files,
        voice_files=voice_files,
    )


def validate_pack(source: str | Path, personas_dir: Path | None = None) -> ValidatedPack:
    with open_pack_source(source, personas_dir=personas_dir) as pack_dir:
        return validate_pack_dir(pack_dir)


def discover_packs(personas_dir: Path) -> list[tuple[PersonaPackManifest, Path, int]]:
    """扫描 personas/ 目录下的可用人设包，返回 (manifest, 目录, 知识库文档数)。"""
    if not personas_dir.is_dir():
        return []
    found: list[tuple[PersonaPackManifest, Path, int]] = []
    for entry in sorted(personas_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        if not (entry / "pack.yaml").is_file():
            continue
        validated = validate_pack_dir(entry)
        found.append((validated.manifest, entry, len(validated.knowledge_files)))

    priority = {"dafeiyu": 0, "takanashi_rikka": 1}
    found.sort(key=lambda item: (priority.get(item[0].id, 99), item[0].id))
    return found


def dump_persona_yaml(persona: PersonaConfig) -> str:
    """将 PersonaConfig 序列化为结构清晰、带注释头的 persona.yaml 文本。"""
    payload: dict[str, Any] = {
        "name": persona.name,
        "owner_call": persona.owner_call,
        "identity": persona.identity,
        "personality": persona.personality,
        "speaking_style": persona.speaking_style,
        "taboos": persona.taboos,
        "examples": [{"user": ex.user, "assistant": ex.assistant} for ex in persona.examples],
        "temperament": persona.temperament.model_dump(),
        "routine": persona.routine.model_dump(),
        "disposition": persona.disposition.model_dump(),
    }
    header = "# 机器人人设设定（修改后在 QQ 里发送 /重载 即可热重载，或用 /人设包 切换）\n\n"
    return header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=100)


def read_active_pack(data_dir: Path) -> dict[str, Any] | None:
    meta_file = data_dir / ACTIVE_PACK_FILE
    legacy = not meta_file.exists()
    if legacy:
        meta_file = data_dir / _LEGACY_PACK_FILE
        if not meta_file.exists():
            return None
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or not isinstance(meta.get("id"), str) or not meta["id"]:
        raise ValueError(f"活动人设记录缺少有效 id：{meta_file}")
    if not legacy and meta.get("source") != ("local" if meta["id"] == LOCAL_ID else "pack"):
        raise ValueError(f"活动人设记录的 source 和 id 不匹配：{meta_file}")
    return meta


def managed_persona_path(data_dir: Path) -> Path:
    return data_dir / "active_persona" / "persona.yaml"


def selected_persona_path(local: Path, data_dir: Path, active: dict | None) -> Path:
    # A legacy pointer uses the installed local file until migration publishes the new pointer.
    return managed_persona_path(data_dir) if active and active.get("source") == "pack" else local


def check_local_persona(path: Path) -> tuple[bool, str]:
    try:
        persona = load_persona(path)
    except ValidationError as exc:
        return False, "；".join(f"{'.'.join(map(str, e['loc'])) or '顶层'}：{e['msg']}" for e in exc.errors())
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return False, str(exc)
    return True, f"校验通过：{persona.name}（称呼：{persona.owner_call}）"


@contextmanager
def _lock_activation(data_dir: Path, filename: str = _ACTIVATION_LOCK) -> Iterator[None]:
    """Serialize CLI and runtime writers; process exit also releases this lock."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / filename).open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if filename != _ACTIVATION_LOCK:
                raise RuntimeError("机器人或人设导入正在运行。在线切换请用 QQ 中的 /人设包 切换。") from exc
            raise RuntimeError("另一个进程正在切换人设包") from exc
        yield


def pack_runtime_session(data_dir: Path):
    """Keep offline imports from replacing live resources behind the runtime."""
    return _lock_activation(data_dir, ".persona-runtime.lock")


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _copy_durable(source: Path | str, target: Path | str) -> None:
    with open(source, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())


def _reject_link(path: Path) -> None:
    # Check Windows junctions as well as symlinks, without following them.
    if path.is_symlink() or getattr(path.lstat(), "st_reparse_tag", 0):
        raise ValueError(f"受管理的人设资源不能是链接: {path}")


def _backup_target(target: Path, backup: Path) -> str:
    if not target.exists() and not target.is_symlink():
        return "absent"
    _reject_link(target)
    if target.is_file():
        _copy_durable(target, backup)
        return "file"
    if not target.is_dir():
        raise ValueError(f"不是普通的人设资源: {target}")
    # Keep snapshots opaque even if data_dir lives under the recursive knowledge scanner.
    with backup.open("wb") as handle:
        with zipfile.ZipFile(handle, "w", strict_timestamps=False) as archive:
            for entry in target.rglob("*"):
                _reject_link(entry)
                if not entry.is_dir() and not entry.is_file():
                    raise ValueError(f"不是普通的人设资源: {entry}")
                archive.write(entry, entry.relative_to(target).as_posix())
        handle.flush()
        os.fsync(handle.fileno())
    return "directory"


def _remove_target(target: Path) -> None:
    if target.is_symlink() or not target.is_dir():
        target.unlink(missing_ok=True)
    else:
        shutil.rmtree(target)


def _install_target(target: Path, staged: Path) -> None:
    _remove_target(target)
    if staged.is_dir():
        shutil.copytree(staged, target, copy_function=_copy_durable)
        for directory, _, _ in os.walk(target, topdown=False):
            _sync_directory(Path(directory))
    elif staged.is_file():
        _copy_durable(staged, target)
    _sync_directory(target.parent)


def _restore_target(target: Path, backup: Path, kind: str) -> None:
    if kind == "file":
        if not backup.is_file():
            raise FileNotFoundError(f"缺少人设资源回滚备份: {backup}")
        _install_target(target, backup)
    elif kind == "directory":
        with tempfile.TemporaryDirectory(prefix="persona_restore_") as tmp:
            snapshot = Path(tmp)
            with zipfile.ZipFile(backup) as archive:
                archive.extractall(snapshot)
            _install_target(target, snapshot)
    elif kind == "absent":
        _remove_target(target)
        _sync_directory(target.parent)
    else:
        raise ValueError(f"无法识别的人设资源备份类型: {kind}")


def _retire_journal(journal: Path, activation_id: str) -> None:
    # Never delete backups from a live journal: a second interruption must remain recoverable.
    retired = journal.with_name(f"{journal.name}.done-{activation_id}")
    os.replace(journal, retired)
    _sync_directory(journal.parent)
    shutil.rmtree(retired, ignore_errors=True)


def _recover_locked(data_dir: Path, *, rollback: bool = False, local: Path | None = None) -> bool:
    journal = data_dir / _ACTIVATION_JOURNAL
    if not journal.exists():
        return False
    state = json.loads((journal / "journal.json").read_text(encoding="utf-8"))
    activation_id = state["activation_id"]
    targets = state["targets"]
    pointer = Path(targets[-1][0])
    if (not isinstance(activation_id, str) or len(activation_id) != 32
            or any(c not in "0123456789abcdef" for c in activation_id)
            or pointer not in {data_dir / ACTIVE_PACK_FILE, data_dir / _LEGACY_PACK_FILE}):
        raise ValueError(f"人设事务不属于当前目录，请保留日志并在原安装目录恢复：{journal}")
    try:
        active = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else None
    except (UnicodeError, json.JSONDecodeError):
        # A damaged legacy pointer cannot be this transaction's atomic publication.
        active = None
    undo = rollback or not isinstance(active, dict) or active.get("activation_id") != activation_id
    legacy = pointer.name == _LEGACY_PACK_FILE
    if legacy:
        # Old releases put the user's root manuscript FIRST in a five-target journal.
        # It may have been hand-edited since the crash. Never replay a write/delete
        # against it, even when the previous journal says it was absent.
        manuscript = Path(targets[0][0])
        if len(targets) != 5 or not manuscript.is_absolute() or manuscript.name != "persona.yaml":
            raise ValueError(f"无法识别的旧人设事务，请保留备份：{journal}")
        old_kind = targets[0][1]
        if old_kind not in {"file", "absent"}:
            raise ValueError(f"旧人设原稿不是普通文件：{journal}")
        previous = _backup_manuscript(journal / "backup-0", data_dir) if old_kind == "file" else None
    protected = {p.resolve() for p in (local, manuscript if legacy else None) if p is not None}
    if "local" in state:
        protected.add(Path(state["local"]).resolve())
    for path, _ in targets[1 if legacy else 0:]:
        target = Path(path).resolve()
        if any(target.is_relative_to(p) or p.is_relative_to(target) for p in protected):
            raise ValueError(f"恢复路径与本地人设重叠；已保留事务日志：{path}")
    if undo:
        # Restore the old pointer first, so an interruption during rollback is
        # recovered as a rollback rather than as an already committed switch.
        for index, (path, kind) in reversed(list(enumerate(targets))):
            if legacy and index == 0:
                continue
            _restore_target(Path(path), journal / f"backup-{index}", kind)
    if legacy:
        # Complete migration inside the still-live legacy journal. A second crash
        # repeats this operation against the same immutable backups.
        meta = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {"id": LOCAL_ID}
        if meta["id"] == LOCAL_ID:
            new_meta = {"id": LOCAL_ID, "source": "local"}
        else:
            source = previous if undo else manuscript
            if source is None:
                raise ValueError(f"旧人设包缺少已安装副本；请保留事务日志：{journal}")
            backup, managed, new_meta = _legacy_pack_copy(source, data_dir, meta)
            if managed.resolve() in protected:
                raise ValueError("受管副本不能覆盖本地人设")
            managed.parent.mkdir(parents=True, exist_ok=True)
            _install_target(managed, backup)
        candidate = journal / "migrated.json.new"
        _write_json(candidate, {**new_meta, "activation_id": activation_id})
        os.replace(candidate, data_dir / ACTIVE_PACK_FILE)
        _sync_directory(data_dir)
    _retire_journal(journal, activation_id)
    return True


def recover_pack_activation(data_dir: Path) -> bool:
    """Settle an interrupted activation before startup reads or indexes persona assets.

    Returns True when a pending journal was recovered. Pre-commit activations
    are rolled back; committed activations keep their installed assets.
    """
    data_dir = data_dir.resolve()
    if not data_dir.exists():
        return False
    with _lock_activation(data_dir):
        return _recover_locked(data_dir)


@contextmanager
def _publish_targets(
    data_dir: Path, installs: list[tuple[Path, Path]], meta: dict[str, Any],
    *, local: Path, commit_indexes: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Journal only managed targets; publish the pointer after the caller has indexed them."""
    activation_id = meta["activation_id"] = uuid4().hex
    pointer = data_dir / ACTIVE_PACK_FILE
    targets = [target for target, _ in installs] + [pointer]
    for index, target in enumerate(targets):
        resolved = target.resolve()
        if any(resolved.is_relative_to(other) or other.is_relative_to(resolved)
               for other in (local.resolve(), *(p.resolve() for p in targets[:index]))):
            raise ValueError(f"受管理的人设资源目录不能重叠或覆盖本地人设: {target}")
        if data_dir.is_relative_to(resolved):
            raise ValueError(f"人设状态目录不能位于被替换的资源内: {target}")
    journal = data_dir / _ACTIVATION_JOURNAL
    with tempfile.TemporaryDirectory(prefix=f"{journal.name}.prep-", dir=data_dir) as prep:
        prepared = Path(prep)
        entries = []
        for index, target in enumerate(targets):
            target.parent.mkdir(parents=True, exist_ok=True)
            entries.append((str(target), _backup_target(target, prepared / f"backup-{index}")))
        _write_json(prepared / "journal.json", {"activation_id": activation_id, "targets": entries, "local": str(local.resolve())})
        _write_json(prepared / "active.json.new", meta)
        _sync_directory(prepared)
        os.replace(prepared, journal)

    try:
        _sync_directory(data_dir)
        for target, staged in installs:
            _install_target(target, staged)
        yield
        os.replace(journal / "active.json.new", pointer)
        if commit_indexes is not None:
            commit_indexes()
    except BaseException:
        _recover_locked(data_dir, rollback=True)
        raise
    try:
        _sync_directory(data_dir)
        _retire_journal(journal, activation_id)
    except OSError:
        pass  # The committed pointer is authoritative. Startup will retire the journal.


def _write_if_missing(content: bytes, dest: Path) -> None:
    """Publish a complete file exclusively, never truncating an existing user file."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(dir=dest.parent)
    temp = Path(tempname)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Windows rename fails if dest exists; POSIX rename would overwrite it.
            if os.name == "nt":
                temp.rename(dest)
            else:
                os.link(temp, dest)
        except FileExistsError:
            return
        _sync_directory(dest.parent)
    finally:
        temp.unlink(missing_ok=True)


def _backup_manuscript(source: Path, data_dir: Path) -> Path:
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    backup = data_dir / "backups" / f"persona.yaml.{digest}"
    if backup.parent.exists():
        _reject_link(backup.parent)
    if backup.exists():
        _reject_link(backup)
    _write_if_missing(content, backup)
    if backup.read_bytes() != content:
        raise ValueError(f"人设备份与原稿不一致，已停止迁移：{backup}")
    return backup


def _legacy_pack_copy(source: Path, data_dir: Path, legacy: dict) -> tuple[Path, Path, dict]:
    # ZIP source may no longer exist. Keep installed bytes, owner overrides and voice paths.
    managed = managed_persona_path(data_dir)
    if managed.parent.exists():
        _reject_link(managed.parent)
    backup = _backup_manuscript(source, data_dir)
    persona = load_persona(backup)
    return backup, managed, {**legacy, "source": "pack", "persona_name": persona.name, "owner_call": persona.owner_call}


def _migrate_locked(local: Path, data_dir: Path) -> None:
    if (data_dir / ACTIVE_PACK_FILE).exists() or not (data_dir / _LEGACY_PACK_FILE).exists():
        return
    legacy = read_active_pack(data_dir)
    assert legacy is not None
    installs = []
    if legacy["id"] == LOCAL_ID:
        meta = {"source": "local", "id": LOCAL_ID}
    else:
        backup, managed, meta = _legacy_pack_copy(local, data_dir, legacy)
        installs.append((managed, backup))
        logging.getLogger(__name__).info("已备份旧版已安装人设：%s；原本地人设文件保持不变", backup)
    with _publish_targets(data_dir, installs, meta, local=local):
        pass


def _seed_local_if_missing(local: Path) -> None:
    example = local.with_name("persona.example.yaml")
    if local.name == "persona.yaml" and not local.exists() and example.is_file():
        _write_if_missing(example.read_bytes(), local)


def load_selected_persona(local: Path, data_dir: Path) -> tuple[PersonaConfig, dict[str, Any] | None]:
    """Resolve the installed persona after crash recovery and one-time legacy migration."""
    data_dir = data_dir.resolve()
    with _lock_activation(data_dir):
        _recover_locked(data_dir, local=local)
        _migrate_locked(local, data_dir)
        active = read_active_pack(data_dir)
        _seed_local_if_missing(local)
        return load_persona(selected_persona_path(local, data_dir, active)), active


@contextmanager
def activate_pack(
    source: str | Path,
    root_dir: Path,
    *,
    personas_dir: Path | None = None,
    owner_call: str | None = None,
    local_persona_path: Path | None = None,
    knowledge_dir: Path | None = None,
    stickers_dir: Path | None = None,
    data_dir: Path | None = None,
    commit_indexes: Callable[[], None] | None = None,
) -> Iterator[AppliedPackResult]:
    """Install validated candidate files, then yield for caller-owned indexing.

    Hold the bot's reader/index lock around this context. An exception in the
    body or while publishing metadata restores the previous files before it
    propagates. On normal exit the active metadata is replaced and the optional
    SQLite commit is invoked before the rollback journal is retired.
    """
    root_dir = root_dir.resolve()
    effective_personas = personas_dir or (root_dir / "personas")
    effective_kb = (knowledge_dir or (root_dir / "knowledge")).resolve()
    effective_stk = (stickers_dir or (root_dir / "stickers")).resolve()
    effective_data = (data_dir or (root_dir / "data")).resolve()
    local = local_persona_path or root_dir / "persona.yaml"

    with _lock_activation(effective_data):
        _recover_locked(effective_data, local=local)
        _migrate_locked(local, effective_data)
        with tempfile.TemporaryDirectory(prefix="persona_candidate_") as tmp:
            staged = Path(tmp).resolve()
            installs = [(effective_kb / PERSONA_SUBDIR, staged / "knowledge"),
                        (effective_stk / PERSONA_SUBDIR, staged / "stickers")]
            if str(source).strip() in {"本地", LOCAL_ID}:
                # Validate before unmounting pack resources. Keep the last managed persona copy.
                _seed_local_if_missing(local)
                persona = load_persona(local)
                result = AppliedPackResult(LOCAL_ID, "本地", persona.name, persona.owner_call, 0, 0, "", "", "zh", {})
                with _publish_targets(effective_data, installs, {"source": "local", "id": LOCAL_ID},
                                      local=local, commit_indexes=commit_indexes):
                    yield result
                return
            with open_pack_source(source, personas_dir=effective_personas) as pack_dir:
                validated = _stage_pack(pack_dir, staged, owner_call)
            manifest = validated.manifest
            voices_dir = effective_data / "persona_voices"
            managed = managed_persona_path(effective_data)
            for directory in (voices_dir, managed.parent):
                if directory.exists() or directory.is_symlink():
                    _reject_link(directory)
            voices_target = voices_dir / manifest.id
            installs.extend([(managed, staged / "persona.yaml"), (voices_target, staged / "voices")])
            result = _applied_result(validated, voices_target)
            active_meta = {
                "source": "pack",
                "id": manifest.id,
                "title": manifest.title,
                "summary": manifest.summary,
                "version": manifest.version,
                "persona_name": result.persona_name,
                "owner_call": result.owner_call,
                "knowledge_count": result.knowledge_count,
                "sticker_count": result.sticker_count,
                "applied_at": datetime.now().isoformat(timespec="seconds"),
                "default_voice_path": result.default_voice_path,
                "default_prompt_text": result.default_prompt_text,
                "default_prompt_lang": result.default_prompt_lang,
                "emotion_refs": result.emotion_refs,
            }
            with _publish_targets(effective_data, installs, active_meta, local=local, commit_indexes=commit_indexes):
                yield result


def _stage_pack(pack_dir: Path, staged: Path, owner_call: str | None) -> ValidatedPack:
    validated = validate_pack_dir(pack_dir)
    manifest = validated.manifest
    persona_dict = validated.persona.model_dump()
    if owner_call and owner_call.strip():
        persona_dict["owner_call"] = owner_call.strip()
    elif manifest.recommended_owner_call and not persona_dict.get("owner_call"):
        persona_dict["owner_call"] = manifest.recommended_owner_call
    final_persona = PersonaConfig.model_validate(persona_dict)
    (staged / "persona.yaml").write_text(dump_persona_yaml(final_persona), encoding="utf-8")
    (staged / "pack.yaml").write_text(
        yaml.safe_dump(manifest.model_dump(), allow_unicode=True), encoding="utf-8"
    )
    for name, sources in (("knowledge", validated.knowledge_files), ("stickers", validated.sticker_files)):
        for path in sources:
            dest = staged / name / path.relative_to(pack_dir / name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    voice_specs = [*manifest.emotion_voices.values()]
    if manifest.default_voice is not None:
        voice_specs.append(manifest.default_voice)
    for spec in voice_specs:
        source = _verify_voice_spec(pack_dir / "voices", spec, "voices")
        dest = (staged / "voices" / spec.file).resolve()
        if not dest.is_relative_to(staged / "voices"):
            raise ValueError(f"参考音频路径必须相对于 voices/: {spec.file}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    return validate_pack_dir(staged)


def _applied_result(validated: ValidatedPack, voices_target: Path) -> AppliedPackResult:
    manifest = validated.manifest
    default = manifest.default_voice

    def voice_path(spec: VoiceAssetSpec) -> str:
        path = (validated.pack_dir / "voices" / spec.file).resolve()
        return (voices_target / path.relative_to(validated.pack_dir / "voices")).as_posix()

    return AppliedPackResult(
        pack_id=manifest.id,
        title=manifest.title,
        persona_name=validated.persona.name,
        owner_call=validated.persona.owner_call,
        knowledge_count=len(validated.knowledge_files),
        sticker_count=len(validated.sticker_files),
        default_voice_path=voice_path(default) if default else "",
        default_prompt_text=default.prompt_text if default else "",
        default_prompt_lang=default.prompt_lang if default else "zh",
        emotion_refs={
            name: {
                "ref_audio_path": voice_path(spec),
                "prompt_text": spec.prompt_text,
                "prompt_lang": spec.prompt_lang,
            }
            for name, spec in manifest.emotion_voices.items()
        },
    )


def apply_pack(
    source: str | Path,
    root_dir: Path,
    *,
    personas_dir: Path | None = None,
    owner_call: str | None = None,
    knowledge_dir: Path | None = None,
    stickers_dir: Path | None = None,
    data_dir: Path | None = None,
) -> AppliedPackResult:
    """Activate a pack without runtime indexing (for CLI and legacy callers)."""
    with activate_pack(
        source, root_dir, personas_dir=personas_dir, owner_call=owner_call,
        knowledge_dir=knowledge_dir, stickers_dir=stickers_dir, data_dir=data_dir,
    ) as result:
        return result


def _cli_main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="标准人设包（Persona Pack）管理与校验工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="列出 personas/ 下所有可用人设包")
    p_list.add_argument("--root", type=Path, default=Path.cwd())
    p_list.add_argument("--json", action="store_true")

    p_check = sub.add_parser("check", help="只校验本地 persona.yaml，不切换活动人设")
    p_check.add_argument("--root", type=Path, default=Path.cwd())
    p_check.add_argument("--json", action="store_true")

    p_val = sub.add_parser("validate", help="严格校验指定目录或 .zip 人设包")
    p_val.add_argument("source", help="人设包 ID、目录路径或 .zip 文件路径")
    p_val.add_argument("--root", type=Path, default=Path.cwd())
    p_val.add_argument("--json", action="store_true")

    p_app = sub.add_parser("apply", help="校验并导入指定人设包")
    p_app.add_argument("source", help="人设包 ID、目录、.zip 文件，或 本地 / @local")
    p_app.add_argument("--root", type=Path, default=Path.cwd())
    p_app.add_argument("--owner-call", default="")
    p_app.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    root = args.root.resolve()
    personas_dir = root / "personas"

    if args.cmd == "check":
        ok, detail = check_local_persona(root / "persona.yaml")
        print(json.dumps({"ok": ok, "detail": detail}, ensure_ascii=False) if args.json else detail)
        return 0 if ok else 1

    if args.cmd == "list":
        packs = discover_packs(personas_dir)
        if args.json:
            out = [
                {
                    "id": m.id,
                    "title": m.title,
                    "summary": m.summary,
                    "recommended_owner_call": m.recommended_owner_call,
                    "knowledge_count": kb_cnt,
                    "path": str(path),
                }
                for m, path, kb_cnt in packs
            ]
            print(json.dumps(out, ensure_ascii=False))
        else:
            if not packs:
                print(f"未在 {personas_dir} 下找到人设包。")
            for m, _, kb_cnt in packs:
                print(f"- {m.id}: {m.title}（知识库 {kb_cnt} 篇）— {m.summary}")
        return 0

    if args.cmd == "validate":
        with open_pack_source(args.source, personas_dir=personas_dir) as pack_dir:
            v = validate_pack_dir(pack_dir)
            info = {
                "id": v.manifest.id,
                "title": v.manifest.title,
                "persona_name": v.persona.name,
                "owner_call": v.persona.owner_call,
                "recommended_owner_call": v.manifest.recommended_owner_call,
                "knowledge_count": len(v.knowledge_files),
                "sticker_count": len(v.sticker_files),
                "voice_count": len(v.voice_files),
            }
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
        else:
            print(
                f"校验通过：{info['title']} (id={info['id']}, 角色名={info['persona_name']}, "
                f"知识库={info['knowledge_count']} 篇, 表情包={info['sticker_count']} 张, 音频={info['voice_count']} 个)"
            )
        return 0

    if args.cmd == "apply":
        config_path = root / "config.yaml"
        config = load_config(config_path) if config_path.is_file() else None
        data_dir = config.memory.db_path.parent if config else root / "data"
        with pack_runtime_session(root / "data"):
            res = apply_pack(
                args.source, root, personas_dir=personas_dir, owner_call=args.owner_call or None,
                knowledge_dir=config.knowledge.dir if config else None,
                stickers_dir=config.stickers.dir if config else None,
                data_dir=data_dir,
            )
        if args.json:
            print(json.dumps(asdict(res), ensure_ascii=False))
        else:
            print(
                f"已导入人设包「{res.title}」：角色={res.persona_name}，称呼={res.owner_call}，"
                f"同步知识库 {res.knowledge_count} 篇，表情包 {res.sticker_count} 张。"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(_cli_main())
