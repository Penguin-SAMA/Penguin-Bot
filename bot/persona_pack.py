from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import PersonaConfig, load_persona
from .knowledge import IGNORED_FILENAMES, SUPPORTED_EXTENSIONS, split_text_chunks
from .stickers import STICKER_EXTENSIONS, detect_image_extension

VOICE_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
PERSONA_SUBDIR = "_persona"
ACTIVE_PACK_FILE = "active_persona_pack.json"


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
    }
    header = "# 机器人人设设定（修改后在 QQ 里发送 /重载 即可热重载，或用 /人设包 切换）\n\n"
    return header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=100)


def read_active_pack(data_dir: Path) -> dict[str, Any] | None:
    meta_file = data_dir / ACTIVE_PACK_FILE
    if not meta_file.is_file():
        return None
    return json.loads(meta_file.read_text(encoding="utf-8"))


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
    """先完整校验人设包，通过后隔离式导入 persona.yaml、knowledge/_persona/、stickers/_persona/ 与参考音频。"""
    root_dir = root_dir.resolve()
    effective_personas = personas_dir or (root_dir / "personas")
    effective_kb = (knowledge_dir or (root_dir / "knowledge")).resolve()
    effective_stk = (stickers_dir or (root_dir / "stickers")).resolve()
    effective_data = (data_dir or (root_dir / "data")).resolve()

    with open_pack_source(source, personas_dir=effective_personas) as pack_dir:
        validated = validate_pack_dir(pack_dir)
        manifest = validated.manifest
        persona_dict = validated.persona.model_dump()
        if owner_call and owner_call.strip():
            persona_dict["owner_call"] = owner_call.strip()
        elif manifest.recommended_owner_call and not persona_dict.get("owner_call"):
            persona_dict["owner_call"] = manifest.recommended_owner_call
        final_persona = PersonaConfig.model_validate(persona_dict)

        # 1. 写入根 persona.yaml
        (root_dir / "persona.yaml").write_text(dump_persona_yaml(final_persona), encoding="utf-8")

        # 2. 隔离同步 knowledge/_persona/（绝不触碰用户在 knowledge/ 下的个人文档）
        effective_kb.mkdir(parents=True, exist_ok=True)
        kb_persona_dir = effective_kb / PERSONA_SUBDIR
        if kb_persona_dir.exists():
            shutil.rmtree(kb_persona_dir)
        if validated.knowledge_files:
            src_kb_root = pack_dir / "knowledge"
            for src_file in validated.knowledge_files:
                rel = src_file.relative_to(src_kb_root)
                dest_file = kb_persona_dir / rel
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest_file)

        # 3. 隔离同步 stickers/_persona/（绝不触碰用户收藏在 stickers/ 根目录的表情包）
        effective_stk.mkdir(parents=True, exist_ok=True)
        stk_persona_dir = effective_stk / PERSONA_SUBDIR
        if stk_persona_dir.exists():
            shutil.rmtree(stk_persona_dir)
        if validated.sticker_files:
            stk_persona_dir.mkdir(parents=True, exist_ok=True)
            for src_stk in validated.sticker_files:
                shutil.copy2(src_stk, stk_persona_dir / src_stk.name)

        # 4. 同步可选语音参考音频到 data/persona_voices/<id>/
        default_voice_path = ""
        default_prompt_text = ""
        default_prompt_lang = "zh"
        emotion_refs: dict[str, dict[str, str]] = {}

        voices_target = effective_data / "persona_voices" / manifest.id
        if voices_target.exists():
            shutil.rmtree(voices_target)
        if validated.voice_files:
            src_voices_root = pack_dir / "voices"
            for src_voice in validated.voice_files:
                rel_voice = src_voice.relative_to(src_voices_root)
                dest_voice = voices_target / rel_voice
                dest_voice.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_voice, dest_voice)

            if manifest.default_voice is not None:
                default_voice_path = (voices_target / manifest.default_voice.file).resolve().as_posix()
                default_prompt_text = manifest.default_voice.prompt_text
                default_prompt_lang = manifest.default_voice.prompt_lang

            for emo_name, spec in manifest.emotion_voices.items():
                emotion_refs[emo_name] = {
                    "ref_audio_path": (voices_target / spec.file).resolve().as_posix(),
                    "prompt_text": spec.prompt_text,
                    "prompt_lang": spec.prompt_lang,
                }

        # 5. 记录当前激活的人设包元信息
        effective_data.mkdir(parents=True, exist_ok=True)
        active_meta = {
            "id": manifest.id,
            "title": manifest.title,
            "summary": manifest.summary,
            "version": manifest.version,
            "persona_name": final_persona.name,
            "owner_call": final_persona.owner_call,
            "knowledge_count": len(validated.knowledge_files),
            "sticker_count": len(validated.sticker_files),
            "applied_at": datetime.now().isoformat(timespec="seconds"),
        }
        (effective_data / ACTIVE_PACK_FILE).write_text(
            json.dumps(active_meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        return AppliedPackResult(
            pack_id=manifest.id,
            title=manifest.title,
            persona_name=final_persona.name,
            owner_call=final_persona.owner_call,
            knowledge_count=len(validated.knowledge_files),
            sticker_count=len(validated.sticker_files),
            default_voice_path=default_voice_path,
            default_prompt_text=default_prompt_text,
            default_prompt_lang=default_prompt_lang,
            emotion_refs=emotion_refs,
        )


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

    p_val = sub.add_parser("validate", help="严格校验指定目录或 .zip 人设包")
    p_val.add_argument("source", help="人设包 ID、目录路径或 .zip 文件路径")
    p_val.add_argument("--root", type=Path, default=Path.cwd())
    p_val.add_argument("--json", action="store_true")

    p_app = sub.add_parser("apply", help="校验并导入指定人设包")
    p_app.add_argument("source", help="人设包 ID、目录路径或 .zip 文件路径")
    p_app.add_argument("--root", type=Path, default=Path.cwd())
    p_app.add_argument("--owner-call", default="")
    p_app.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    root = args.root.resolve()
    personas_dir = root / "personas"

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
        res = apply_pack(args.source, root, personas_dir=personas_dir, owner_call=args.owner_call or None)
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
