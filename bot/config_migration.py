"""按发行版默认值更新本地配置，保留用户设置和 YAML 注释。"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, Node

from .config import AppConfig
from .config_edit import ConfigEditError, FlagEdit
from .updater import _atomic_json, _local


# 首次引入快照之前，只能确认这两个仍生效的旧默认值（ae30716）。
_LEGACY = {
    "proactive.min_idle_hours": 6.0,
    "proactive.skip_cooldown_minutes": 120,
}
_STATE = "data/config_defaults.json"


def _defaults(mapping: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in mapping.items():
        if key in {"api_key", "access_token", "owner_qq", "primary_owner", "launch_cmd"} or "." in key:
            continue
        name = prefix + key
        if isinstance(value, dict):
            result.update(_defaults(value, name + "."))
        else:
            result[name] = value
    return result


def _nodes(node: Node, prefix: str = "") -> dict[str, Node]:
    result = {}
    if isinstance(node, MappingNode):
        seen = set()
        for key, value in node.value:
            if key.value in seen:
                raise ConfigEditError("配置含重复字段")
            seen.add(key.value)
            if "." in key.value or key.value == "<<":
                continue
            name = prefix + key.value
            if isinstance(value, MappingNode):
                result.update(_nodes(value, name + "."))
            else:
                result[name] = value
    return result


def _same(left, right) -> bool:
    # 6 和 6.0 等价，但 true 和 1 不等价。
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def migrate_defaults(root: Path, *, fresh: bool = False) -> list[str]:
    target = _local(root, "config.yaml")
    if not target.is_file():
        return []
    state = _local(root, _STATE)
    template = yaml.safe_load(_local(root, "config.example.yaml").read_bytes())
    AppConfig.model_validate(template)
    defaults = _defaults(template)
    previous = {} if fresh else _LEGACY
    pinned = set()
    has_snapshot = state.exists() and not fresh
    if has_snapshot:
        saved = json.loads(state.read_bytes())
        if saved["version"] != 1 or not isinstance(saved["defaults"], dict):
            raise ConfigEditError("无法识别默认值快照")
        previous = saved["defaults"]
        pinned = set(saved["pinned"])
        if previous == defaults:
            return []

    original = target.read_bytes()
    text = original.decode("utf-8")
    expected = yaml.safe_load(text)
    AppConfig.model_validate(expected)
    nodes = _nodes(yaml.compose(text, Loader=yaml.SafeLoader))
    edits = []
    changed = []
    for name, new in defaults.items():
        if name not in previous or name not in nodes or name in pinned:
            continue
        old = previous[name]
        if _same(old, new):
            continue
        *parents, key = name.split(".")
        group = expected
        for parent in parents:
            group = group[parent]
        if not _same(group[key], old):
            # 自定义值恰巧成为下一版默认值时，后续版本仍需保留它。
            if has_snapshot and _same(group[key], new):
                pinned.add(name)
            continue
        node = nodes[name]
        start, end = node.start_mark.index, node.end_mark.index
        if node.start_mark.line != node.end_mark.line or text[start:end].startswith(("&", "!")):
            raise ConfigEditError("无法安全替换多行或锚点配置")
        edits.append((start, end, json.dumps(new, ensure_ascii=False)))
        group[key] = new
        changed.append(name)

    snapshot = {"version": 1, "defaults": defaults, "pinned": sorted(pinned)}
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    if edits:
        candidate = yaml.safe_load(text)
        if candidate != expected:
            raise ConfigEditError("修改会影响其他设置")
        AppConfig.model_validate(candidate)
        _local(root, "config.yaml.bak")
        edit = FlagEdit(target, original, text.encode("utf-8"))
        edit.commit(commit_indexes=lambda: _atomic_json(state, snapshot))
    else:
        _atomic_json(state, snapshot)
    return changed


def sync_defaults(root: Path, *, fresh: bool = False) -> bool:
    try:
        changed = migrate_defaults(root, fresh=fresh)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError, ConfigEditError) as exc:
        # YAML 和校验错误可能包含用户的密钥，不能打印异常正文。
        print(f"默认配置同步失败（{type(exc).__name__}），保留原配置，下次启动重试。")
        return False
    if changed:
        print("已更新默认配置：" + "、".join(changed) + "。原配置已备份到 config.yaml.bak。")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if sync_defaults(Path.cwd()) else 1)
