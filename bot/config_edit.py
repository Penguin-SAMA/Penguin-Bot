"""在不破坏注释的前提下，安全地修改 config.yaml 里的顶层开关。"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .config import AppConfig


class ConfigEditError(RuntimeError):
    """配置无法安全写入时抛出。"""


_SECTION_RE = re.compile(r"^([A-Za-z_]\w*):\s*(?:#.*)?$")


def _flag_value(enabled: bool) -> str:
    return "true" if enabled else "false"


def _replace_or_insert(text: str, section: str, key: str, enabled: bool) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    section_index: int | None = None
    for index, line in enumerate(lines):
        match = _SECTION_RE.match(line)
        if match and match.group(1) == section:
            section_index = index
            break

    if section_index is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend([f"{section}:", f"  {key}: {_flag_value(enabled)}"])
        return "\n".join(lines) + "\n"

    # 找到该顶层 section 的结束位置，避免误改其他 section 的同名 key。
    end = len(lines)
    for index in range(section_index + 1, len(lines)):
        if lines[index].strip() and not lines[index][0].isspace() and not lines[index].lstrip().startswith("#"):
            end = index
            break

    key_re = re.compile(rf"^(\s+){re.escape(key)}\s*:\s*(.*?)(\s+#.*)?$")
    for index in range(section_index + 1, end):
        match = key_re.match(lines[index])
        if match:
            indent, _old, comment = match.group(1), match.group(2), match.group(3)
            lines[index] = f"{indent}{key}: {_flag_value(enabled)}" + (comment or "")
            return "\n".join(lines) + "\n"

    lines.insert(section_index + 1, f"  {key}: {_flag_value(enabled)}")
    return "\n".join(lines) + "\n"


def set_section_flag(path: str | Path, section: str, key: str, enabled: bool) -> None:
    """把 `section.key` 设为布尔值；保留注释、先备份、校验后再替换。"""
    target = Path(path)
    if not target.is_file():
        raise ConfigEditError(f"找不到配置文件：{target}")
    original = target.read_text(encoding="utf-8")
    candidate = _replace_or_insert(original, section, key, enabled)
    try:
        data: Any = yaml.safe_load(candidate)
        if not isinstance(data, dict):
            raise ConfigEditError("配置顶层必须是键值对")
        AppConfig.model_validate(data)
    except ConfigEditError:
        raise
    except Exception as exc:
        raise ConfigEditError(f"修改后的配置校验失败：{type(exc).__name__}") from exc

    if candidate == original:
        return
    backup = target.with_suffix(".yaml.bak")
    try:
        backup.write_text(original, encoding="utf-8")
    except OSError as exc:
        raise ConfigEditError("无法写入配置备份") from exc
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, prefix=f".{target.name}.", delete=False,
            encoding="utf-8", newline="\n",
        ) as handle:
            temp = Path(handle.name)
            handle.write(candidate)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(target)
    except OSError as exc:
        raise ConfigEditError("无法写入配置文件") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
