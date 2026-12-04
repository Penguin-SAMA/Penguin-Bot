from __future__ import annotations

from contextlib import nullcontext

import base64
import hashlib
import io
import random
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from PIL import Image

from .config import StickerConfig

STICKER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
FORMAT_EXTENSIONS = {"PNG": ".png", "JPEG": ".jpg", "GIF": ".gif", "WEBP": ".webp"}
STICKER_TAG_RE = re.compile(r"\[sticker\s*[:：]\s*([^\]]+)\]", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class StickerItem:
    id: int
    filename: str
    tags: list[str]


def tags_from_filename(stem: str) -> list[str]:
    """从文件名提取标签，例如 '开心_摸鱼-01' -> ['开心', '摸鱼']。"""
    parts = [p.strip() for p in re.split(r"[_\-\s,，]+", stem) if p.strip()]
    tags = [p for p in parts if not p.isdigit() and len(p) <= 12]
    return tags or ["日常"]


def parse_sticker_tags_text(raw: str) -> list[str]:
    """将模型输出的表情包标签文本解析为 1~3 个干净的中文/短词标签。"""
    cleaned = re.sub(r"[#\[\]()（）【】「」\"'。！？!?:：;；]+", " ", raw)
    parts = [p.strip() for p in re.split(r"[\s,，、/|]+", cleaned) if p.strip()]
    tags: list[str] = []
    for part in parts:
        if part.isdigit() or len(part) > 8:
            continue
        if part not in tags:
            tags.append(part)
        if len(tags) >= 3:
            break
    return tags or ["日常"]


def detect_image_extension(data: bytes) -> str:
    """用 Pillow 识别真实图片格式；不是受支持的图片格式时抛出异常。"""
    with Image.open(io.BytesIO(data)) as img:
        fmt = img.format
    if fmt not in FORMAT_EXTENSIONS:
        raise ValueError(f"不支持的表情包图片格式: {fmt}")
    return FORMAT_EXTENSIONS[fmt]


def extract_and_strip_sticker_tag(reply: str) -> tuple[str, str | None]:
    """提取第一个 [sticker:标签] 并剥离回复中所有表情包标记。"""
    match = STICKER_TAG_RE.search(reply)
    tag = match.group(1).strip() if match else None
    return STICKER_TAG_RE.sub("", reply).strip(), tag


class StickerManager:
    """本地表情包管理：目录扫描、按标签挑选与收藏用户发来的图片。"""

    def __init__(self, conn: sqlite3.Connection, config: StickerConfig) -> None:
        self._conn = conn
        self.config = config
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stickers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    tags TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def update_config(self, config: StickerConfig) -> None:
        self.config = config

    def scan_directory(self, *, commit: bool = True) -> dict[str, int]:
        """扫描表情包目录并同步到数据库。"""
        stk_dir = self.config.dir
        stk_dir.mkdir(parents=True, exist_ok=True)
        existing = {r["filename"] for r in self._conn.execute("SELECT filename FROM stickers")}
        current = {
            path.name: path
            for path in stk_dir.iterdir()
            if path.is_file() and path.suffix.lower() in STICKER_EXTENSIONS
        }
        persona_stk_dir = stk_dir / "_persona"
        if persona_stk_dir.is_dir():
            for path in persona_stk_dir.iterdir():
                if path.is_file() and path.suffix.lower() in STICKER_EXTENSIONS:
                    current[f"_persona/{path.name}"] = path
        added = current.keys() - existing
        removed = existing - current.keys()
        with self._conn if commit else nullcontext():
            self._conn.executemany(
                "INSERT INTO stickers (filename, tags, created_at) VALUES (?, ?, ?)",
                [(name, ",".join(tags_from_filename(current[name].stem)), _now_iso()) for name in sorted(added)],
            )
            self._conn.executemany("DELETE FROM stickers WHERE filename = ?", [(name,) for name in removed])
        return {"added": len(added), "removed": len(removed), "total": len(current)}

    def save_sticker_from_bytes(self, data: bytes, tags: list[str]) -> StickerItem:
        ext = detect_image_extension(data)
        clean_tags = [t.strip() for t in tags if t.strip()]
        if not clean_tags:
            raise ValueError("收藏表情包至少需要一个标签")
        stk_dir = self.config.dir
        stk_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(data).hexdigest()[:10]
        safe_prefix = re.sub(r"[^\w\u4e00-\u9fff]+", "", clean_tags[0])[:10] or "sticker"
        filename = f"{safe_prefix}_{digest}{ext}"
        full_path = stk_dir / filename
        if not full_path.exists():
            full_path.write_bytes(data)

        with self._conn:
            self._conn.execute(
                "INSERT INTO stickers (filename, tags, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT(filename) DO UPDATE SET tags = excluded.tags",
                (filename, ",".join(clean_tags), _now_iso()),
            )
        row = self._conn.execute(
            "SELECT id, filename, tags FROM stickers WHERE filename = ?", (filename,)
        ).fetchone()
        return StickerItem(id=int(row["id"]), filename=str(row["filename"]), tags=str(row["tags"]).split(","))

    def list_stickers(self) -> list[StickerItem]:
        rows = self._conn.execute("SELECT id, filename, tags FROM stickers ORDER BY id ASC").fetchall()
        return [
            StickerItem(id=int(r["id"]), filename=str(r["filename"]), tags=[t for t in str(r["tags"]).split(",") if t])
            for r in rows
        ]

    def get_available_tags(self) -> list[str]:
        tags: set[str] = set()
        for item in self.list_stickers():
            tags.update(item.tags)
        return sorted(tags)

    def pick_by_tag(self, tag: str) -> tuple[StickerItem, str] | None:
        """按标签挑选表情包，返回 (表情包, base64 数据)；没有匹配标签时返回 None。"""
        tag = tag.strip().lower()
        items = self.list_stickers()
        exact = [it for it in items if any(t.lower() == tag for t in it.tags)]
        candidates = exact or [it for it in items if any(tag in t.lower() or t.lower() in tag for t in it.tags)]
        if not tag or not candidates:
            return None
        chosen = random.choice(candidates)
        data = (self.config.dir / chosen.filename).read_bytes()
        return chosen, base64.b64encode(data).decode("ascii")
