"""Model reply markup, voice selection, and OneBot body acknowledgements."""

from __future__ import annotations

import asyncio
import base64
import logging
import random
import re
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .config import ChatConfig, TTSConfig
from .growth import extract_and_strip_persona_tags
from .personality import extract_and_strip_sulk_tag
from .state import EmotionUpdate, extract_state_tag
from .stickers import extract_and_strip_sticker_tag
from .tts import TTSClient, extract_and_strip_voice_tag, prepare_speech_text

logger = logging.getLogger(__name__)
Send = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class ParsedReply:
    text: str
    emotion: EmotionUpdate | None
    sticker: str | None
    wants_voice: bool
    voice_emotion: str | None
    rules: tuple[str, ...]
    sulk: str | None


def parse_reply(raw: str) -> ParsedReply:
    text, emotion = extract_state_tag(raw)
    text, sticker = extract_and_strip_sticker_tag(text)
    text, wants_voice, voice_emotion = extract_and_strip_voice_tag(text)
    text, rules = extract_and_strip_persona_tags(text)
    text, sulk = extract_and_strip_sulk_tag(text)
    if not text:
        raise RuntimeError("模型回复去掉状态与功能标记后没有正文")
    return ParsedReply(text, emotion, sticker, wants_voice, voice_emotion, tuple(rules), sulk)


def should_send_voice(reply: ParsedReply, config: TTSConfig, *, force_voice: bool, proactive: bool) -> bool:
    if not config.enabled or not (force_voice or reply.wants_voice):
        return False
    speech = prepare_speech_text(reply.text)
    limit = config.max_chars * (2 if force_voice else 1)
    return 0 < len(speech) <= limit and (
        force_voice or random.random() < (config.proactive_probability if proactive else config.send_probability)
    )


def split_reply_text(text: str, max_chunks: int) -> list[str]:
    lines = [line.strip() for line in re.split(r"\n+", text) if line.strip()]
    if len(lines) <= max_chunks:
        return lines
    return lines[: max_chunks - 1] + ["\n".join(lines[max_chunks - 1 :])]


async def send_text_body(
    text: str, chat: ChatConfig, reply_style: str | None, send: Send, *,
    confirm: Callable[[str], None] | None = None,
) -> str:
    """Keep a single conversation turn, including only acknowledged chunks on failure/cancellation."""
    chunks = split_reply_text(text, chat.max_reply_chunks) if chat.split_reply else [text]
    if len(chunks) > 1 and reply_style != "burst" and (
        reply_style in {"one", "tiny"} or random.random() < chat.merge_chunks_probability
    ):
        chunks = ["\n".join(chunks)]
    acknowledged: list[str] = []
    try:
        for chunk in chunks:
            if acknowledged:
                delay = random.uniform(chat.typing_delay_min, chat.typing_delay_max) + min(len(chunk) * 0.03, 1.0)
                await asyncio.sleep(delay)
            await send(chunk)
            acknowledged.append(chunk)
    except sqlite3.Error:
        raise
    except Exception as exc:
        if not acknowledged:
            raise
        logger.warning("后续文字未确认，保留已确认的 %d 段，不重发：%s", len(acknowledged), type(exc).__name__)
    finally:
        body = text if len(acknowledged) == len(chunks) else "\n".join(acknowledged)
        if confirm is not None and body:
            confirm(body)
    return body


async def deliver_body(
    reply: ParsedReply, *, tts: TTSClient | None, voice: TTSConfig, chat: ChatConfig,
    force_voice: bool, proactive: bool, reply_style: str | None, current_emotion: Callable[[], str | None],
    send_record: Send, send_text: Send, confirm: Callable[[str], None],
) -> str:
    audio = None
    if tts is not None and should_send_voice(reply, voice, force_voice=force_voice, proactive=proactive):
        emotion = reply.voice_emotion or current_emotion()
        try:
            audio = await tts.synthesize(reply.text, emotion=emotion)
        except Exception as exc:
            logger.warning("语音合成失败，改用文字：%s", type(exc).__name__)
    if not audio:
        return await send_text_body(reply.text, chat, reply_style, send_text, confirm=confirm)

    # A missing record ACK is not a synthesis failure: text fallback could duplicate a delivered reply.
    await send_record(base64.b64encode(audio).decode("ascii"))
    confirm(reply.text)
    if voice.send_text_alongside:
        await asyncio.sleep(random.uniform(0.3, 0.8))
        try:
            await send_text_body(reply.text, chat, reply_style, send_text)
        except sqlite3.Error:
            raise
        except Exception as exc:
            logger.warning("语音已确认，附带文字未确认，不重发：%s", type(exc).__name__)
    return reply.text
