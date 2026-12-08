from __future__ import annotations

import hashlib
import heapq
import logging
import os
import sqlite3
import stat
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np

from .config import KnowledgeConfig
from .embedding import EmbeddingClient, pack_index_vectors
from .retrieval import retrieval_scores

SUPPORTED_EXTENSIONS = {".md", ".txt"}
IGNORED_FILENAMES = {"readme.txt"}
logger = logging.getLogger(__name__)


class SyncStats(TypedDict):
    indexed: int
    skipped: int
    removed: int
    chunks: int
    errors: NotRequired[dict[str, str]]


@dataclass
class KnowledgeChunk:
    id: int
    file_path: str
    chunk_index: int
    content: str
    score: float


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def split_text_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """按段落优先切分文本，过长段落按滑窗重叠切分。"""
    paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    step = chunk_size - overlap

    for para in paragraphs:
        if len(para) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            for start in range(0, len(para), step):
                chunks.append(para[start : start + chunk_size].strip())
                if start + chunk_size >= len(para):
                    break
            continue
        candidate = f"{buf}\n\n{para}" if buf else para
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            chunks.append(buf)
            buf = para

    if buf:
        chunks.append(buf)
    return chunks


class KnowledgeBase:
    """本地目录 + SQLite 的知识库（RAG），按文件哈希增量索引。"""

    def __init__(self, conn: sqlite3.Connection, config: KnowledgeConfig) -> None:
        self._conn = conn
        self.config = config
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kb_files (
                    file_path TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    chunking TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL REFERENCES kb_files(file_path),
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_kb_chunks_file
                    ON kb_chunks(file_path);
                """
            )

    def update_config(self, config: KnowledgeConfig) -> None:
        self.config = config

    def _chunking_key(self) -> str:
        return f"{self.config.chunk_size}/{self.config.chunk_overlap}"

    async def sync(
        self, embedding: EmbeddingClient | None, *, commit: bool = True, strict: bool = True,
        refresh_vectors: bool = False,
    ) -> SyncStats:
        """候选人设默认全有或全无。普通同步可隔离坏文件，向量失败时仍索引文字。"""
        kb_dir = self.config.dir
        kb_dir.mkdir(parents=True, exist_ok=True)
        chunking = self._chunking_key()
        stats: SyncStats = {"indexed": 0, "skipped": 0, "removed": 0, "chunks": 0}
        errors: dict[str, str] = {}

        async def vectors_for(rel: str, chunks: list[str]) -> list[bytes] | None:
            if embedding is None or not chunks:
                return None
            try:
                vectors = await embedding.embed_texts(chunks)
                return pack_index_vectors(vectors, len(chunks))
            except sqlite3.Error:
                raise
            except Exception as exc:
                if strict:
                    raise
                errors[rel] = f"仅关键词索引（{type(exc).__name__}）"
                return None

        existing = {
            r["file_path"]: (r["sha256"], r["chunking"])
            for r in self._conn.execute("SELECT file_path, sha256, chunking FROM kb_files")
        }
        def scan_error(exc: OSError) -> None:
            path = Path(exc.filename) if exc.filename else kb_dir
            if strict or path == kb_dir:
                raise exc
            errors[path.relative_to(kb_dir).as_posix()] = f"目录扫描失败（{type(exc).__name__}）"

        changed: dict[str, tuple[str, list[str], list[bytes | None]]] = {}
        readable: set[str] = set()
        # rglob suppresses directory errors, which could silently commit an
        # incomplete candidate or mistake an unreadable root for an empty KB.
        paths = (Path(root) / name for root, _, names in os.walk(kb_dir, onerror=scan_error) for name in names)
        for path in sorted(paths):
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS or path.name.lower() in IGNORED_FILENAMES:
                continue
            rel = path.relative_to(kb_dir).as_posix()
            try:
                if not stat.S_ISREG(path.stat().st_mode):
                    continue
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                if strict:
                    raise
                errors[rel] = f"读取失败（{type(exc).__name__}）"
                continue
            readable.add(rel)
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if not refresh_vectors and existing.get(rel) == (digest, chunking):
                stats["skipped"] += 1
                continue
            chunks = split_text_chunks(content, self.config.chunk_size, self.config.chunk_overlap)
            blobs = await vectors_for(rel, chunks) or [None] * len(chunks)
            changed[rel] = (digest, chunks, blobs)
            stats["indexed"] += 1
            stats["chunks"] += len(chunks)

        updates: list[tuple[bytes, int]] = []
        if embedding is not None:
            missing: dict[str, list[sqlite3.Row]] = {}
            for row in self._conn.execute(
                "SELECT id, content, file_path FROM kb_chunks WHERE embedding IS NULL ORDER BY id ASC"
            ):
                rel = row["file_path"]
                if rel in readable and rel not in changed:
                    missing.setdefault(rel, []).append(row)
            for rel, rows in missing.items():
                blobs = await vectors_for(rel, [r["content"] for r in rows])
                if blobs is not None:
                    updates.extend((blob, r["id"]) for blob, r in zip(blobs, rows))

        # No writes or awaits until all candidate files and embeddings are ready.
        with self._conn if commit else nullcontext():
            for rel in existing.keys() - readable:
                self._conn.execute("DELETE FROM kb_chunks WHERE file_path = ?", (rel,))
                self._conn.execute("DELETE FROM kb_files WHERE file_path = ?", (rel,))
                stats["removed"] += 1
            for rel, (digest, chunks, blobs) in changed.items():
                self._conn.execute("DELETE FROM kb_chunks WHERE file_path = ?", (rel,))
                self._conn.execute(
                    "INSERT OR REPLACE INTO kb_files (file_path, sha256, chunking, updated_at) VALUES (?, ?, ?, ?)",
                    (rel, digest, chunking, _now_iso()),
                )
                self._conn.executemany(
                    "INSERT INTO kb_chunks (file_path, chunk_index, content, embedding) VALUES (?, ?, ?, ?)",
                    [(rel, idx, chunk, blob) for idx, (chunk, blob) in enumerate(zip(chunks, blobs))],
                )
            self._conn.executemany("UPDATE kb_chunks SET embedding = ? WHERE id = ?", updates)
        if errors:
            stats["errors"] = errors
            for rel, reason in errors.items():
                logger.warning("知识库降级 %s：%s", rel, reason)
        return stats

    def list_files(self) -> list[tuple[str, int]]:
        rows = self._conn.execute(
            """
            SELECT f.file_path, COUNT(c.id) AS chunk_count
            FROM kb_files f
            LEFT JOIN kb_chunks c ON f.file_path = c.file_path
            GROUP BY f.file_path
            ORDER BY f.file_path ASC
            """
        ).fetchall()
        return [(str(r["file_path"]), int(r["chunk_count"])) for r in rows]

    def search(
        self,
        query: str,
        query_embedding: np.ndarray | None,
        top_k: int,
        min_score: float,
    ) -> list[KnowledgeChunk]:
        if top_k <= 0:
            return []
        started = time.perf_counter()
        column = "embedding" if query_embedding is not None else "NULL AS embedding"
        rows = self._conn.execute(
            f"SELECT id, file_path, chunk_index, content, {column} FROM kb_chunks ORDER BY id"
        ).fetchall()
        if not rows:
            return []

        scores = retrieval_scores(query, query_embedding, [(r["content"], r["embedding"]) for r in rows])

        hits = (
            KnowledgeChunk(
                id=int(r["id"]),
                file_path=str(r["file_path"]),
                chunk_index=int(r["chunk_index"]),
                content=str(r["content"]),
                score=float(score),
            )
            for r, score in zip(rows, scores)
            if score >= min_score
        )
        result = heapq.nlargest(top_k, hits, key=lambda item: item.score)
        logger.debug("知识检索候选 %d 条，命中 %d 条，耗时 %.1f ms", len(rows), len(result), (time.perf_counter() - started) * 1000)
        return result
