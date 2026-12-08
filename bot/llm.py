from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel

from .config import LLMConfig, VisionConfig
from .model_usage import current_chat_purpose, measured_request
from .schemas import LifePlan, LifeSummary, MemoryOps, ReflectionResult
from .stickers import parse_sticker_tags_text


class LLMClient:
    """OpenAI 兼容接口封装：对话生成、识图描述、后台记忆提取与深度反思。"""

    def __init__(self, config: LLMConfig, vision: VisionConfig) -> None:
        self.config = config
        self.vision = vision
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )
        self._vision_client = AsyncOpenAI(
            api_key=vision.api_key or config.api_key,
            base_url=vision.base_url or config.base_url,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )

    async def close(self) -> None:
        await self._client.close()
        await self._vision_client.close()

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        resp = await measured_request(
            current_chat_purpose(), self._client.chat.completions.create, self.config.base_url,
            model=self.config.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        content = resp.choices[0].message.content
        if content is None:
            raise RuntimeError(f"模型返回空内容，finish_reason={resp.choices[0].finish_reason}")
        return content.strip()

    async def describe_images(self, image_data_urls: list[str], user_text: str) -> str:
        """caption 模式：调用视觉模型把图片转为简洁文字描述。"""
        prompt = "请用简洁自然的中文描述图片里的核心内容、文字或情绪（1~3句话），不要编造看不清的细节。"
        if user_text:
            prompt += f"\n用户附带的话：{user_text}"
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        parts.extend({"type": "image_url", "image_url": {"url": url}} for url in image_data_urls)
        resp = await measured_request(
            "image_caption", self._vision_client.chat.completions.create, self.vision.base_url or self.config.base_url,
            usage_item_count=len(image_data_urls),
            model=self.vision.model,
            messages=[{"role": "user", "content": parts}],  # type: ignore[arg-type]
            temperature=0.3,
            max_tokens=300,
        )
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"视觉模型返回空内容，finish_reason={resp.choices[0].finish_reason}")
        return content.strip()

    async def tag_sticker(self, image_data_url: str, context_text: str = "") -> list[str]:
        """调用视觉模型识别表情包的情绪与语义，返回 1~3 个简短标签。"""
        prompt = (
            "请看这张聊天表情包，给出 1~3 个最适合聊天配图的简短中文情绪或场景标签"
            "（每个 2~4 个字，例如：开心、笑死、无语、委屈、震惊、摸鱼、贴贴、晚安、生气）。"
            "只输出用空格分隔的标签，不要输出任何解释或标点。"
        )
        if context_text:
            prompt += f"\n对方发这张图时顺带说的话：{context_text[:120]}"
        model = self.vision.model or self.config.model
        resp = await measured_request(
            "sticker_label", self._vision_client.chat.completions.create, self.vision.base_url or self.config.base_url,
            usage_item_count=1,
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],  # type: ignore[arg-type]
            temperature=0.2,
            max_tokens=40,
        )
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"视觉模型识别表情包标签返回空内容，finish_reason={resp.choices[0].finish_reason}")
        return parse_sticker_tags_text(content)

    async def _complete_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        schema: type[BaseModel],
        purpose: str,
    ) -> str:
        if self.config.json_mode == "json_schema":
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
            }
        else:
            response_format = {"type": "json_object"}
        resp = await measured_request(
            purpose, self._client.chat.completions.create, self.config.base_url,
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=2048,
            response_format=response_format,  # type: ignore[arg-type]
        )
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"模型返回空内容，finish_reason={resp.choices[0].finish_reason}")
        return content

    async def extract_memories(self, messages: list[dict[str, str]]) -> MemoryOps:
        content = await self._complete_json(self.config.effective_memory_model, messages, 0.2, MemoryOps, "memory")
        return MemoryOps.model_validate_json(content)

    async def run_reflection(self, messages: list[dict[str, str]], model_override: str) -> ReflectionResult:
        content = await self._complete_json(
            model_override or self.config.model, messages, 0.4, ReflectionResult, "reflection",
        )
        return ReflectionResult.model_validate_json(content)

    async def plan_day(self, messages: list[dict[str, str]], model_override: str = "") -> LifePlan:
        content = await self._complete_json(
            model_override or self.config.effective_memory_model, messages, 0.8, LifePlan, "life_plan",
        )
        return LifePlan.model_validate_json(content)

    async def summarize_day(self, messages: list[dict[str, str]], model_override: str = "") -> LifeSummary:
        content = await self._complete_json(
            model_override or self.config.effective_memory_model, messages, 0.6, LifeSummary, "life_summary",
        )
        return LifeSummary.model_validate_json(content)
