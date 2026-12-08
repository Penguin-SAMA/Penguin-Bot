"""Relevance scoring shared by knowledge chunks and long-term memories."""

import re

import numpy as np

from .embedding import cosine_scores, unpack_embedding


def extract_tokens(text: str) -> set[str]:
    """轻量中英文分词（英文按词，中文按相邻两个字），用于关键词检索。"""
    text = text.lower()
    tokens = set(re.findall(r"[a-z0-9_]{2,}", text))
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.update(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def keyword_relevance(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    overlap = len(query_tokens & extract_tokens(text))
    return min(overlap, 4) / min(len(query_tokens), 4)


def retrieval_scores(
    query: str, vector: np.ndarray | None, entries: list[tuple[str, bytes | None]],
) -> list[float]:
    """可比较的向量走余弦；只为缺失、维度不匹配或无效的行计算关键词分。"""
    tokens = extract_tokens(query)
    scores = [0.0] * len(entries)
    semantic = []
    size = vector.size * np.dtype(np.float32).itemsize if vector is not None and vector.ndim == 1 else 0
    for i, (content, blob) in enumerate(entries):
        if size and isinstance(blob, bytes) and len(blob) == size:
            semantic.append((i, unpack_embedding(blob)))
        else:
            scores[i] = keyword_relevance(tokens, content)
    if semantic and vector is not None:
        matrix = np.stack([row for _, row in semantic])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            similarities = cosine_scores(vector, matrix)
        for (i, _), score in zip(semantic, similarities):
            scores[i] = float(score) if np.isfinite(score) else keyword_relevance(tokens, entries[i][0])
    return scores
