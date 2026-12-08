"""Build a chat turn using the current runtime's conversation dependencies."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

from .context_budget import estimate_text_tokens, plan_context
from .prompt import build_chat_messages, build_dynamic_turn_context, reply_style_instruction
from .tts import user_requested_voice

if TYPE_CHECKING:
    from .onebot import QQBotServer

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, runtime: QQBotServer) -> None:
        self.runtime = runtime

    async def reply(self, user_id: int, user_text: str, image_urls: list[str], skip_rag: bool) -> None:
        bot = self.runtime
        uid = bot.state_user_id(user_id)
        now = datetime.now()
        last_time = bot.memory.get_last_message_time(uid)
        try:
            stored_text, image_data_urls = await bot._prepare_user_text(user_text, image_urls)
        except Exception as exc:
            logger.warning("图片处理失败：%s", type(exc).__name__)
            stored_text, image_data_urls = f"{user_text}\n[图片暂时无法读取]".strip(), []
        message_id = bot.memory.add_message(uid, "user", stored_text)

        config = bot.config
        opt, kb = config.optimization, config.knowledge
        use_vector = not skip_rag and (
            (kb.enabled and kb.top_k > 0) or
            (opt.recalled_memory_limit > 0 if opt.enable_prompt_cache_layout else config.memory.prompt_memory_limit > 0)
        )
        query_vec = await bot.query_embedding(stored_text) if use_vector else None
        start = time.perf_counter()
        if opt.enable_prompt_cache_layout:
            memories = bot.memory.get_tiered_memories(
                uid, stored_text, opt.core_memory_limit, 0 if skip_rag else opt.recalled_memory_limit, query_vec
            )
        else:
            memories = bot.memory.get_relevant_memories(uid, stored_text, config.memory.prompt_memory_limit, query_vec)
        kb_chunks = (
            bot.knowledge.search(stored_text, query_vec, top_k=kb.top_k, min_score=kb.min_score)
            if kb.enabled and not skip_rag else []
        )
        logger.debug("本轮召回：记忆=%d 知识片段=%d 耗时 %.1f ms", len(memories), len(kb_chunks), (time.perf_counter() - start) * 1000)
        history = bot.memory.get_recent_session_messages(
            uid, limit=config.memory.short_term_limit, session_gap_hours=opt.session_gap_hours,
        )
        # Storage may cap unusually long debounced batches. Preserve the actual
        # incoming turn in this request, without changing DB retention behavior.
        if history and history[-1].id == message_id and history[-1].content != stored_text:
            history[-1] = replace(history[-1], content=stored_text)
        static_system = bot._static_prompt(uid)
        emotion = bot._emotion_state(uid, now)
        life_context = bot.life_context(now)
        comforted, _cleared = (
            bot.personality.comfort(uid, user_text, now) if config.personality.enabled else (False, False)
        )
        if config.personality.enabled and not comforted:
            bot.personality.maybe_trigger_from_user_text(uid, user_text, now)
        personality_context = bot.personality_context(uid, now, comforted=comforted)
        reply_style = bot.reply_style(now, uid)
        if opt.enable_context_budget:
            overhead = build_dynamic_turn_context(
                [], [], emotion, last_time, now,
                life_context=life_context, personality_context=personality_context,
            )
            protected_memories = 0
            if opt.enable_prompt_cache_layout:
                for item in memories[:opt.core_memory_limit]:
                    if item.importance < 4 and item.category not in ("profile", "relationship"):
                        break
                    protected_memories += 1
            plan = plan_context(
                static_system=static_system, history=history, memories=memories, kb_chunks=kb_chunks,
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
            memories, kb_chunks, emotion, last_time, now,
            life_context=life_context, personality_context=personality_context,
        )
        messages = build_chat_messages(
            static_system=static_system, dynamic_ctx=dynamic, history=history,
            image_data_urls=image_data_urls, cache_layout=opt.enable_prompt_cache_layout,
            turn_instruction=reply_style_instruction(reply_style),
        )
        raw_reply = await bot.llm.chat(messages)
        await bot._deliver_model_reply(
            user_id, raw_reply, force_voice=user_requested_voice(user_text), reply_style=reply_style,
        )
        bot._schedule_background_jobs(uid, user_id)
