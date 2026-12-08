"""Prepare a chat request and deliver its result without depending on the QQ server."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol

import numpy as np

from .config import AppConfig
from .context_budget import estimate_text_tokens, plan_context
from .knowledge import KnowledgeBase
from .memory import MemoryStore
from .prompt import build_chat_messages, build_dynamic_turn_context, reply_style_instruction
from .state import EmotionState
from .tts import user_requested_voice

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnPresentation:
    system: str
    emotion: EmotionState | None
    life: str | None
    personality: str | None
    style: str


@dataclass(frozen=True)
class PreparedTurn:
    messages: list[dict[str, Any]]
    style: str


@dataclass
class ChatContextBuilder:
    memory: MemoryStore
    knowledge: KnowledgeBase
    prepare_images: Callable[[str, list[str]], Awaitable[tuple[str, list[str]]]]
    query_vector: Callable[[str], Awaitable[np.ndarray | None]]
    presentation: Callable[[str, str, datetime], TurnPresentation]

    async def prepare(
        self, uid: str, user_text: str, image_urls: list[str], skip_rag: bool, config: AppConfig, now: datetime,
    ) -> PreparedTurn:
        last_time = self.memory.get_last_message_time(uid)
        try:
            stored_text, image_data_urls = await self.prepare_images(user_text, image_urls)
        except Exception as exc:
            logger.warning("图片处理失败：%s", type(exc).__name__)
            stored_text, image_data_urls = f"{user_text}\n[图片暂时无法读取]".strip(), []
        message_id = self.memory.add_message(uid, "user", stored_text)

        opt, kb = config.optimization, config.knowledge
        use_vector = not skip_rag and (
            (kb.enabled and kb.top_k > 0) or
            (opt.recalled_memory_limit > 0 if opt.enable_prompt_cache_layout else config.memory.prompt_memory_limit > 0)
        )
        query_vec = await self.query_vector(stored_text) if use_vector else None
        start = time.perf_counter()
        if opt.enable_prompt_cache_layout:
            memories = self.memory.get_tiered_memories(
                uid, stored_text, opt.core_memory_limit, 0 if skip_rag else opt.recalled_memory_limit, query_vec
            )
        else:
            memories = self.memory.get_relevant_memories(uid, stored_text, config.memory.prompt_memory_limit, query_vec)
        kb_chunks = (
            self.knowledge.search(stored_text, query_vec, top_k=kb.top_k, min_score=kb.min_score)
            if kb.enabled and not skip_rag else []
        )
        logger.debug("本轮召回：记忆=%d 知识片段=%d 耗时 %.1f ms", len(memories), len(kb_chunks), (time.perf_counter() - start) * 1000)
        history = self.memory.get_recent_session_messages(
            uid, limit=config.memory.short_term_limit, session_gap_hours=opt.session_gap_hours,
        )
        # Storage may cap unusually long debounced batches. Preserve the actual
        # incoming turn in this request, without changing DB retention behavior.
        if history and history[-1].id == message_id and history[-1].content != stored_text:
            history[-1] = replace(history[-1], content=stored_text)
        turn = self.presentation(uid, user_text, now)
        if opt.enable_context_budget:
            overhead = build_dynamic_turn_context(
                [], [], turn.emotion, last_time, now,
                life_context=turn.life, personality_context=turn.personality,
            )
            protected_memories = 0
            if opt.enable_prompt_cache_layout:
                for item in memories[:opt.core_memory_limit]:
                    if item.importance < 4 and item.category not in ("profile", "relationship"):
                        break
                    protected_memories += 1
            plan = plan_context(
                static_system=turn.system, history=history, memories=memories, kb_chunks=kb_chunks,
                budget=opt.context_budget_tokens, extended_budget=opt.context_extended_budget_tokens,
                protected_turns=opt.context_protected_turns, protected_memories=protected_memories,
                overhead_tokens=estimate_text_tokens(overhead),
            )
            logger.debug(
                "对话文本估算：预算=%d 分段=%s 历史=%d/%d 记忆=%d/%d 知识=%d/%d 图片=%d",
                plan.budget, plan.estimated_tokens, len(plan.history), len(history), len(plan.memories), len(memories),
                len(plan.kb_chunks), len(kb_chunks), len(image_data_urls),
            )
            history, memories, kb_chunks = plan.history, plan.memories, plan.kb_chunks
        dynamic = build_dynamic_turn_context(
            memories, kb_chunks, turn.emotion, last_time, now,
            life_context=turn.life, personality_context=turn.personality,
        )
        messages = build_chat_messages(
            static_system=turn.system, dynamic_ctx=dynamic, history=history,
            image_data_urls=image_data_urls, cache_layout=opt.enable_prompt_cache_layout,
            turn_instruction=reply_style_instruction(turn.style),
        )
        return PreparedTurn(messages, turn.style)


class ReplyDelivery(Protocol):
    async def __call__(self, user_id: int, raw_reply: str, *, force_voice: bool, reply_style: str) -> str: ...


@dataclass
class ChatService:
    context: ChatContextBuilder
    generate: Callable[[list[dict[str, Any]]], Awaitable[str]]
    deliver: ReplyDelivery
    on_delivered: Callable[[str, int], None]

    async def reply(
        self, user_id: int, uid: str, text: str, images: list[str], skip_rag: bool, config: AppConfig, now: datetime,
    ) -> None:
        turn = await self.context.prepare(uid, text, images, skip_rag, config, now)
        raw = await self.generate(turn.messages)
        await self.deliver(user_id, raw, force_voice=user_requested_voice(text), reply_style=turn.style)
        self.on_delivered(uid, user_id)
