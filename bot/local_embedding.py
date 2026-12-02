from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_FILENAME = "model_quantized.onnx"
TOKENIZER_FILENAME = "tokenizer.json"


class LocalEmbedder:
    """在进程内用 ONNX Runtime 运行 bge-m3，输出 CLS 池化并归一化的句向量。

    输入文本超过 max_length 个 token 时会被截断；模型文件缺失或格式不对时直接抛出异常。
    """

    def __init__(self, model_dir: Path, max_length: int) -> None:
        model_path = model_dir / MODEL_FILENAME
        tokenizer_path = model_dir / TOKENIZER_FILENAME
        missing = [str(p) for p in (model_path, tokenizer_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"本地向量模型缺少文件：{'、'.join(missing)}")

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding()

    def embed(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        hidden = self._session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        pooled = hidden[:, 0]
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32)
