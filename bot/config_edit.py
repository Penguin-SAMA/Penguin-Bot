"""在不破坏注释的前提下，安全地修改 config.yaml 里的顶层开关。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode

from .config import AppConfig
from .config_file import commit_config_bytes


class ConfigEditError(RuntimeError):
    """配置无法安全写入时抛出。"""


def _child(mapping: MappingNode, key: str) -> Node | None:
    return next((v for k, v in mapping.value if k.value == key), None)


def _replace_or_insert(text: str, section: str, key: str, enabled: bool) -> str:
    # YAML source marks also work for quoted keys, custom indentation and flow mappings.
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    if not isinstance(root, MappingNode):
        raise ConfigEditError("配置顶层必须是键值对")
    group = _child(root, section)
    flag = "true" if enabled else "false"
    newline = "\r\n" if "\r\n" in text else "\n"
    if group is None:
        if root.flow_style:
            pos = root.end_mark.index - 1
            insert = (", " if root.value else "") + f"{section}: {{{key}: {flag}}}"
        else:
            pos = root.end_mark.index
            indent = " " * root.start_mark.column
            insert = ("" if text[:pos].endswith("\n") else newline) + f"{indent}{section}:{newline}{indent}  {key}: {flag}{newline}"
        return text[:pos] + insert + text[pos:]
    if not isinstance(group, MappingNode):
        raise ConfigEditError(f"{section} 必须是键值对")
    node = _child(group, key)
    if node is not None:
        if not isinstance(node, ScalarNode):
            raise ConfigEditError(f"{section}.{key} 不是标量")
        return text[:node.start_mark.index] + flag + text[node.end_mark.index:]
    if group.flow_style:
        pos = group.end_mark.index - 1
        insert = (", " if group.value else "") + f"{key}: {flag}"
    else:
        pos = group.start_mark.index
        insert = f"{key}: {flag}{newline}" + " " * group.start_mark.column
    return text[:pos] + insert + text[pos:]


@dataclass(frozen=True)
class FlagEdit:
    target: Path
    original: bytes
    candidate: bytes

    def commit(self, *, commit_indexes: Callable[[], None] | None = None) -> None:
        try:
            # Index preparation may have awaited I/O since this edit was prepared.
            if self.target.read_bytes() != self.original:
                raise ConfigEditError("准备期间配置已被修改，请重试")
            if self.original == self.candidate:
                if commit_indexes is not None:
                    commit_indexes()
                return
            backup = self.target.with_suffix(".yaml.bak")
            previous = backup.read_bytes() if backup.exists() else None
            try:
                commit_config_bytes(self.target, self.original, self.candidate)
                if commit_indexes is not None:
                    commit_indexes()
            except BaseException:
                # The backup is replaced before the YAML. Restore both on a late
                # replace or SQLite commit failure, without overwriting an outside edit.
                if self.target.read_bytes() == self.candidate:
                    commit_config_bytes(self.target, None, self.original)
                if backup.is_file() and backup.read_bytes() == self.original and previous != self.original:
                    if previous is None:
                        backup.unlink()
                    else:
                        commit_config_bytes(backup, None, previous)
                raise
        except OSError as exc:
            raise ConfigEditError("无法写入配置文件或备份") from exc


def prepare_section_flags(path: str | Path, edits: Mapping[tuple[str, str], bool]) -> FlagEdit:
    target = Path(path)
    try:
        original = target.read_bytes()
        candidate = original.decode("utf-8")
        expected = yaml.safe_load(candidate)
        if not isinstance(expected, dict):
            raise ConfigEditError("配置顶层必须是键值对")
        for (section, key), enabled in edits.items():
            group = expected.get(section, {})
            if not isinstance(group, dict) or type(enabled) is not bool:
                raise ConfigEditError(f"不能安全修改 {section}.{key}")
            if group.get(key) is not enabled:
                candidate = _replace_or_insert(candidate, section, key, enabled)
                expected[section] = {**group, key: enabled}
        # Refuse edits to shared YAML anchors that would change other fields.
        if yaml.safe_load(candidate) != expected:
            raise ConfigEditError("修改会影响其他配置项，未写入")
        AppConfig.model_validate(expected)
        return FlagEdit(target, original, candidate.encode("utf-8"))
    except OSError as exc:
        raise ConfigEditError(f"无法读取配置文件：{target}") from exc
    except ConfigEditError:
        raise
    except Exception as exc:
        raise ConfigEditError(f"修改后的配置校验失败：{type(exc).__name__}") from exc


def set_section_flags(path: str | Path, edits: Mapping[tuple[str, str], bool]) -> None:
    prepare_section_flags(path, edits).commit()


def set_section_flag(path: str | Path, section: str, key: str, enabled: bool) -> None:
    set_section_flags(path, {(section, key): enabled})
