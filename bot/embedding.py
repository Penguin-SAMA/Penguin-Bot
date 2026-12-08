from __future__ import annotations

import asyncio
from typing import Protocol

import numpy as np
from openai import AsyncOpenAI

from .config import EmbeddingConfig, LLMConfig
from .local_embedding import LocalEmbedder
from .model_usage import measured_request


def pack_embedding(vec: np.ndarray) -> bytes:
    """将向量序列化为 float32 二进制 BLOB 存入 SQLite。"""
    return np.asarray(vec, dtype=np.float32).tobytes()


def pack_index_vectors(vectors: np.ndarray, count: int) -> list[bytes]:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
        raise ValueError("向量服务返回的数量或维度不匹配")
    if not np.isfinite(matrix).all() or not matrix.any(axis=1).all():
        raise ValueError("向量服务返回了不可用于余弦检索的向量")
    return [pack_embedding(v) for v in matrix]


def unpack_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """计算 query 与 matrix 每一行的余弦相似度。"""
    query_norm = np.linalg.norm(query)
    row_norms = np.linalg.norm(matrix, axis=1)
    return (matrix @ query) / (row_norms * query_norm)


def embedding_signature(config: EmbeddingConfig, llm: LLMConfig) -> str:
    """向量来源标识；为空表示未启用语义向量。换了来源就要重新计算所有已存向量。"""
    if not config.enabled:
        return ""
    if config.provider == "local":
        return f"local|{config.model_dir}|{config.max_length}"
    return f"{config.base_url or llm.base_url}|{config.model}"


class EmbeddingClient(Protocol):
    """语义向量客户端。两种实现都按 batch_size 分批，返回 float32 矩阵。"""

    async def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    async def embed_text(self, text: str) -> np.ndarray: ...

    async def close(self) -> None: ...


class OpenAIEmbeddingClient:
    """OpenAI 兼容的 /embeddings 接口；调用失败直接抛出异常。"""

    def __init__(self, config: EmbeddingConfig, llm: LLMConfig) -> None:
        self.config = config
        self._base_url = config.base_url or llm.base_url
        self._client = AsyncOpenAI(
            api_key=config.api_key or llm.api_key,
            base_url=self._base_url,
            timeout=llm.timeout_seconds,
            max_retries=llm.max_retries,
        )

    async def close(self) -> None:
        await self._client.close()

    async def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("embed_texts 需要至少一条文本")
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            resp = await measured_request(
                "embedding_remote", self._client.embeddings.create, self._base_url,
                usage_item_count=len(batch), model=self.config.model, input=batch,
            )
            ordered = sorted(resp.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise RuntimeError(f"Embedding 接口返回 {len(ordered)} 条向量，期望 {len(batch)} 条")
            rows.extend(item.embedding for item in ordered)
        return np.asarray(rows, dtype=np.float32)

    async def embed_text(self, text: str) -> np.ndarray:
        return (await self.embed_texts([text]))[0]


class LocalEmbeddingClient:
    """进程内 ONNX 推理；耗时计算放到线程池，避免阻塞事件循环。"""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self._embedder = LocalEmbedder(config.model_dir, config.max_length)

    async def close(self) -> None:
        return

    async def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("embed_texts 需要至少一条文本")
        batches = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            batches.append(await measured_request(
                "embedding_local", lambda: asyncio.to_thread(self._embedder.embed, batch), None,
                usage_item_count=len(batch),
            ))
        return np.concatenate(batches, axis=0)

    async def embed_text(self, text: str) -> np.ndarray:
        return (await self.embed_texts([text]))[0]


def build_embedding_client(config: EmbeddingConfig, llm: LLMConfig) -> EmbeddingClient | None:
    if not config.enabled:
        return None
    if config.provider == "local":
        return LocalEmbeddingClient(config)
    return OpenAIEmbeddingClient(config, llm)
