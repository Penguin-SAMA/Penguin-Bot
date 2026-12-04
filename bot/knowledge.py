from __future__ import annotations

import hashlib
import heapq
import logging
import sqlite3
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .config import KnowledgeConfig
from .embedding import EmbeddingClient, cosine_scores, pack_embedding, unpack_embedding
from .memory import extract_tokens, keyword_relevance

SUPPORTED_EXTENSIONS = {".md", ".txt"}
IGNORED_FILENAMES = {"readme.txt"}
logger = logging.getLogger(__name__)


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

    async def sync(self, embedding: EmbeddingClient | None, *, commit: bool = True) -> dict[str, int]:
        """扫描知识库目录：新增或变更的文件重新切分，已删除的文件移除索引，缺失的向量补算。"""
        kb_dir = self.config.dir
        kb_dir.mkdir(parents=True, exist_ok=True)
        chunking = self._chunking_key()
        stats = {"indexed": 0, "skipped": 0, "removed": 0, "chunks": 0}

        existing = {
            r["file_path"]: (r["sha256"], r["chunking"])
            for r in self._conn.execute("SELECT file_path, sha256, chunking FROM kb_files")
        }
        current = {
            path.relative_to(kb_dir).as_posix(): path
            for path in sorted(kb_dir.rglob("*"))
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and path.name.lower() not in IGNORED_FILENAMES
        }

        changed: dict[str, tuple[str, list[str], list[bytes | None]]] = {}
        for rel, path in current.items():
            content = path.read_text(encoding="utf-8")
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if existing.get(rel) == (digest, chunking):
                stats["skipped"] += 1
                continue
            chunks = split_text_chunks(content, self.config.chunk_size, self.config.chunk_overlap)
            blobs: list[bytes | None] = [None] * len(chunks)
            if embedding is not None and chunks:
                blobs = [pack_embedding(v) for v in await embedding.embed_texts(chunks)]
                if len(blobs) != len(chunks):
                    raise ValueError("向量服务返回的知识文本块数量不匹配")
            changed[rel] = (digest, chunks, blobs)
            stats["indexed"] += 1
            stats["chunks"] += len(chunks)

        updates: list[tuple[bytes, int]] = []
        if embedding is not None:
            missing = [
                r for r in self._conn.execute(
                    "SELECT id, content, file_path FROM kb_chunks WHERE embedding IS NULL ORDER BY id ASC"
                )
                if r["file_path"] in current and r["file_path"] not in changed
            ]
            if missing:
                vectors = await embedding.embed_texts([r["content"] for r in missing])
                if len(vectors) != len(missing):
                    raise ValueError("向量服务返回的知识文本块数量不匹配")
                updates = [(pack_embedding(v), r["id"]) for r, v in zip(missing, vectors)]

        # No writes or awaits until all candidate files and embeddings are ready.
        with self._conn if commit else nullcontext():
            for rel in existing.keys() - current.keys():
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
        columns = ", embedding" if query_embedding is not None else ""
        rows = self._conn.execute(
            f"SELECT id, file_path, chunk_index, content{columns} FROM kb_chunks ORDER BY id"
        ).fetchall()
        if not rows:
            return []

        if query_embedding is not None:
            missing = [r["id"] for r in rows if r["embedding"] is None]
            if missing:
                raise RuntimeError(f"知识库文本块 {missing[:10]} 缺少向量，语义检索前必须先同步知识库")
            matrix = np.stack([unpack_embedding(r["embedding"]) for r in rows])
            scores = cosine_scores(query_embedding, matrix).tolist()
        else:
            query_tokens = extract_tokens(query)
            scores = [keyword_relevance(query_tokens, r["content"]) for r in rows]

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
