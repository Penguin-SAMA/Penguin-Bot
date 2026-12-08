from __future__ import annotations

import asyncio
import base64
import logging
import random
import re
import sqlite3
import secrets
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from websockets.asyncio.server import ServerConnection, serve

from .chat_service import ChatService
from .config import AppConfig, PersonaConfig, TTSConfig, TTSReference, load_config, load_persona
from .config_edit import ConfigEditError, set_section_flag
from .embedding import EmbeddingClient, build_embedding_client, embedding_signature, pack_embedding
from .features import bulk_features, describe_toggle, resolve_feature, status_lines, usage_text
from .growth import GrowthManager, extract_and_strip_persona_tags
from .images import download_image, to_vision_data_url
from .knowledge import KnowledgeBase
from .life import LifeEngine
from .llm import LLMClient
from .memory import DeletionKind, DeletionSnapshot, MemoryItem, MemoryStore, ReminderItem, scoped_user_id
from .model_usage import chat_request_purpose
from .onebot_transport import OneBotActionError, OneBotTransport
from .persona_pack import activate_pack, discover_packs, read_active_pack, recover_pack_activation
from .personality import PersonalityManager, extract_and_strip_sulk_tag
from .proactive import ProactiveScheduler
from .prompt import (
    CATEGORY_LABELS,
    build_dynamic_turn_context,
    build_life_plan_messages,
    build_life_summary_messages,
    build_memory_extraction_messages,
    build_proactive_messages,
    build_reflection_messages,
    build_static_system_prompt,
)
from .schemas import MemoryOps
from .runtime_gate import RuntimeGate
from .state import EmotionStateManager
from .stickers import StickerManager, extract_and_strip_sticker_tag
from .tts import (
    TTSClient,
    build_tts_client,
    extract_and_strip_voice_tag,
    prepare_speech_text,
)

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 8000
EMBEDDING_SIGNATURE_KEY = "embedding_signature"

_QUESTION_HINTS = ("?", "？", "什么", "怎么", "为啥", "为什么", "哪", "谁", "几", "查", "记得", "笔记", "资料")
_SMALLTALK_RE = re.compile(
    r"^(哈+|呵+|嘻+|嘿+|嗯+|哦+|噢+|额+|呃+|好的?|行吧?|可以|ok|okay|收到|明白|了解|"
    r"早安?|午安|晚安|睡了|拜拜|在吗|吃了吗|笑死|确实|可以的|牛+|6+|赞|好耶|贴贴|抱抱)$",
    re.IGNORECASE,
)

# 中文快捷命令 -> 内部标准命令（同时兼容英文原命令）
COMMAND_ALIASES: dict[str, str] = {
    "/使用菜单": "/help",
    "/菜单": "/help",
    "/帮助": "/help",
    "/记忆": "/memory",
    "/长期记忆": "/memory",
    "/记住": "/remember",
    "/忘记": "/forget",
    "/删记忆": "/forget",
    "/整理记忆": "/summarize",
    "/总结记忆": "/summarize",
    "/清空对话": "/reset",
    "/重置对话": "/reset",
    "/删除数据": "/delete-data",
    "/确认删除": "/confirm-delete",
    "/主动问候": "/greetings",
    "/数据说明": "/privacy",
    "/状态": "/status",
    "/心情": "/status",
    "/生活": "/life",
    "/今天": "/life",
    "/日记": "/diary",
    "/愿望": "/wishes",
    "/愿望清单": "/wishes",
    "/人格": "/personality",
    "/属性": "/personality",
    "/功能": "/features",
    "/功能开关": "/features",
    "/成长": "/growth",
    "/成长档案": "/growth",
    "/反思": "/reflect",
    "/深度反思": "/reflect",
    "/删成长": "/ungrowth",
    "/删表达": "/unexpr",
    "/删梗": "/unexpr",
    "/人设要求": "/rules",
    "/加要求": "/addrule",
    "/删要求": "/delrule",
    "/提醒": "/remind",
    "/设提醒": "/remind",
    "/提醒列表": "/reminders",
    "/看提醒": "/reminders",
    "/删提醒": "/unremind",
    "/取消提醒": "/unremind",
    "/知识库": "/kb",
    "/表情包": "/sticker",
    "/偷图": "/steal",
    "/收藏表情": "/steal",
    "/语音": "/voice",
    "/人设包": "/pack",
    "/切换人设": "/pack",
    "/重载": "/reload",
    "/重载配置": "/reload",
}

_KB_SUB_ALIASES = {"列表": "list", "查看": "list", "重载": "reload", "刷新": "reload", "同步": "reload", "搜索": "search", "查找": "search"}
_STICKER_SUB_ALIASES = {"列表": "list", "查看": "list", "扫描": "scan", "刷新": "scan"}
_VOICE_SUB_ALIASES = {"状态": "status", "查看": "status", "测试": "test", "试听": "test"}
_PACK_SUB_ALIASES = {"列表": "list", "查看": "list", "切换": "switch", "导入": "switch", "使用": "switch"}


def normalize_command(text: str) -> tuple[str, str]:
    """将中文快捷命令与英文命令统一为 (标准命令, 参数)。"""
    parts = text.strip().split(maxsplit=1)
    raw_cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return COMMAND_ALIASES.get(raw_cmd, raw_cmd), arg


def should_skip_rag(text: str) -> bool:
    """判断是否为极短的纯寒暄消息，这类消息跳过知识库与话题记忆检索。"""
    if any(h in text for h in _QUESTION_HINTS):
        return False
    cleaned = re.sub(r"\[(?:图片|表情|语音|视频)[^\]]*\]", "", text)
    cleaned = re.sub(r"[\s，。！？、,.!~～…]+", "", cleaned)
    if len(cleaned) <= 2:
        return True
    return len(cleaned) <= 6 and _SMALLTALK_RE.match(cleaned) is not None


@dataclass
class ParsedMessage:
    text: str = ""
    image_urls: list[str] = field(default_factory=list)
    is_sticker_like: bool = False


def parse_onebot_message(message: list[dict[str, Any]] | str) -> ParsedMessage:
    """将 OneBot v11 的消息段数组或 CQ 码字符串解析为文本 + 图片链接。"""
    result = ParsedMessage()

    if isinstance(message, list):
        parts: list[str] = []
        for seg in message:
            seg_type = seg["type"]
            data = seg.get("data") or {}
            if seg_type == "text":
                parts.append(str(data["text"]))
            elif seg_type == "image":
                summary = str(data.get("summary") or "")
                url = str(data.get("url") or "")
                file_val = str(data.get("file") or "")
                if not url and file_val.startswith(("http://", "https://")):
                    url = file_val
                if url:
                    result.image_urls.append(url)
                if "表情" in summary or str(data.get("sub_type", "")) == "1":
                    result.is_sticker_like = True
                parts.append(f"[图片{summary}]" if summary else "[图片]")
            elif seg_type == "face":
                parts.append("[表情]")
            elif seg_type == "record":
                parts.append("[语音]")
            elif seg_type == "video":
                parts.append("[视频]")
        result.text = "".join(parts).strip()
        return result

    for match in re.finditer(r"\[CQ:image,([^\]]+)\]", message):
        params = match.group(1)
        url_m = re.search(r"url=([^,\]]+)", params)
        if url_m:
            result.image_urls.append(url_m.group(1).replace("&amp;", "&"))
        if "subType=1" in params or "动画表情" in params:
            result.is_sticker_like = True
    text = re.sub(r"\[CQ:image[^\]]*\]", "[图片]", message)
    text = re.sub(r"\[CQ:face[^\]]*\]", "[表情]", text)
    text = re.sub(r"\[CQ:record[^\]]*\]", "[语音]", text)
    text = re.sub(r"\[CQ:video[^\]]*\]", "[视频]", text)
    text = re.sub(r"\[CQ:[^\]]*\]", "", text)
    result.text = text.replace("&#91;", "[").replace("&#93;", "]").replace("&amp;", "&").strip()
    return result


def split_reply_text(text: str, max_chunks: int) -> list[str]:
    """将模型回复按换行拆成多条短消息，超出条数的部分合并到最后一条。"""
    lines = [line.strip() for line in re.split(r"\n+", text) if line.strip()]
    if len(lines) <= max_chunks:
        return lines
    return lines[: max_chunks - 1] + ["\n".join(lines[max_chunks - 1 :])]


HELP_TEXT = (
    "✨【{name} 使用菜单】✨\n"
    "━━━━━━━━━━━━━━\n"
    "🧠 记忆管理\n"
    "  /记忆 [页码] - 分页查看长期记忆\n"
    "  /记住 <内容> - 手动记住一条信息\n"
    "  /忘记 <编号> - 删除指定记忆\n"
    "  /整理记忆 - 立即总结未归档对话\n"
    "  /清空对话 - 清空短期上下文（未整理的对话仍会进入长期记忆）\n"
    "  /删除数据 <历史|记忆|全部> - 预览本地删除，须二次确认\n"
    "  /数据说明 - 查看保存及发送到模型的数据范围\n"
    "🌱 心情与自主成长\n"
    "  /状态 - 查看当前心情、精力与内心独白\n"
    "  /生活 - 查看角色今天的作息、计划与完成情况\n"
    "  /日记 [昨天|日期] - 查看角色睡前后台写的生活总结\n"
    "  /愿望 [加|完成|删 <内容或编号>] - 查看和管理角色的每周愿望清单\n"
    "  /人格 [重置] - 查看角色的人格属性、MBTI 与最近变化\n"
    "  /功能 - 查看或开关功能（如 /功能 开启 生活 / 人格 / 知识库 / 全部）\n"
    "  /成长 - 查看成长特质、学到的梗与反思\n"
    "  /反思 - 立即触发一次深度反思与记忆精简\n"
    "  /人设要求 | /加要求 <内容> | /删要求 <编号> - 查看/增删你要求的人设调整\n"
    "  /删成长 <编号> | /删表达 <编号> - 删除成长条目\n"
    "⏰ 日程提醒\n"
    "  /提醒 <YYYY-MM-DD HH:MM> <内容> - 设定定时提醒\n"
    "  /提醒列表 - 查看待触发的提醒\n"
    "  /删提醒 <编号> - 取消指定提醒\n"
    "  /主动问候 [开启|关闭] - 管理闲聊问候，不影响提醒\n"
    "📚 知识库、表情包与语音\n"
    "  /知识库 - 查看已索引文档（支持：/知识库 重载、/知识库 搜索 <词>）\n"
    "  /表情包 - 查看可用表情标签（支持：/表情包 扫描）\n"
    "  /偷图 <标签> - 收藏刚发的图片为表情包\n"
    "  /语音 - 查看语音状态（支持：/语音 测试 [内容]）\n"
    "⚙️ 系统与人设包\n"
    "  /人设包 - 查看或热切换人设包（如：/人设包 切换 takanashi_rikka 勇太）\n"
    "  /重载 - 热重载配置与人设（免重启）\n"
    "  /使用菜单 - 显示本菜单（同时兼容英文指令）"
)


class QQBotServer:
    """Compose the OneBot transport, conversation service, and background features."""

    def __init__(
        self, config_path: str | Path, persona_path: str | Path, *,
        llm_factory: Callable[..., LLMClient] = LLMClient,
        action_sender: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        on_status: Callable[[str, int, bool], None] | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.persona_path = Path(persona_path)
        self.config: AppConfig = load_config(self.config_path)
        recover_pack_activation(self.config.memory.db_path.parent)
        self.persona: PersonaConfig = load_persona(self.persona_path)
        active_pack = read_active_pack(self.config.memory.db_path.parent)
        self._persona_id = str(active_pack["id"]) if active_pack else "@local"

        self.memory = MemoryStore(self.config.memory.db_path)
        self._llm_factory = llm_factory
        self.llm = llm_factory(self.config.llm, self.config.vision)
        self.embedding = self._build_embedding(self.config)
        self.knowledge = KnowledgeBase(self.memory.conn, self.config.knowledge)
        self.emotion = EmotionStateManager(self.memory.conn, self.config.emotion)
        self.stickers = StickerManager(self.memory.conn, self.config.stickers)
        self.tts = build_tts_client(self._tts_for_pack(self.config.tts, active_pack), self.config.llm.api_key)
        self.growth = GrowthManager(self.memory.conn, self.config.growth)
        self.proactive = ProactiveScheduler(self.memory, self.config.proactive)
        self.life = LifeEngine(
            self.memory,
            self.config.life,
            self.config.calendar,
            persona_provider=lambda: self.persona,
            persona_id_provider=lambda: self._persona_id,
            owner_ids=lambda: list(self.config.onebot.owner_qq),
            owner_uid=self.state_user_id,
            mood_provider=self._life_mood,
            personality_provider=lambda: self.personality.scores() if self.config.personality.enabled else {},
        )
        self.personality = PersonalityManager(
            self.memory.conn,
            self.config.personality,
            persona_provider=lambda: self.persona,
            persona_id_provider=lambda: self._persona_id,
        )

        self._tg: asyncio.TaskGroup | None = None
        # 监听开始后设置；listen_port 为实际监听端口（配置端口为 0 时由系统分配）
        self.started = asyncio.Event()
        self.listen_host: str | None = None
        self.listen_port: int | None = None
        self._on_status = on_status
        self._gate = RuntimeGate()
        self._runtime_epoch = 0
        self._pending_deletions: dict[int, tuple[str, str, float, DeletionSnapshot]] = {}
        self.transport = OneBotTransport(lambda: self.config.onebot, self._receive_message, self._publish_status)
        self.chat = ChatService(self)
        self._action_sender = action_sender or self.transport.call_action
        self._pending_msgs: dict[str, list[ParsedMessage]] = {}
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._last_image_url: dict[str, str] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._summary_locks: dict[str, asyncio.Lock] = {}
        self._reflect_locks: dict[str, asyncio.Lock] = {}
        self._life_locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def _build_embedding(config: AppConfig) -> EmbeddingClient | None:
        return build_embedding_client(config.embedding, config.llm)

    @staticmethod
    def _lock(table: dict[str, asyncio.Lock], user_id: str) -> asyncio.Lock:
        return table.setdefault(user_id, asyncio.Lock())

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        if self._tg is None:
            raise RuntimeError("服务尚未启动，不能创建后台任务")
        return self._tg.create_task(coro)

    def _spawn_request(
        self, operation: Callable[[], Awaitable[Any]], name: str, user_id: int | None = None
    ) -> asyncio.Task[Any]:
        async def run() -> None:
            try:
                await operation()
            except sqlite3.Error:
                raise
            except OneBotActionError:
                logger.warning("%s 未得到 OneBot 确认，不自动重发", name)
            except Exception as exc:
                logger.warning("%s失败：%s", name, type(exc).__name__)
                if user_id is not None:
                    try:
                        await self.send_private_msg(user_id, f"{name}暂时失败，请稍后再试或查看机器人日志。")
                    except OneBotActionError:
                        logger.warning("无法发出失败提示")
        return self._spawn(run())

    def _publish_status(self) -> None:
        if self._on_status is not None and self.listen_host is not None and self.listen_port is not None:
            try:
                self._on_status(self.listen_host, self.listen_port, self.is_connected())
            except OSError:
                logger.warning("无法更新本地运行状态")

    # -------------------- ProactiveTarget 接口 --------------------

    def is_connected(self) -> bool:
        return self.transport.is_connected()

    def owner_ids(self) -> list[int]:
        return list(self.config.onebot.owner_qq)

    # -------------------- OneBot 动作 --------------------

    async def _call_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        return await self._action_sender(action, params)

    async def send_private_msg(self, user_id: int, text: str) -> None:
        await self._call_action("send_private_msg", {"user_id": user_id, "message": [{"type": "text", "data": {"text": text}}]})

    async def send_private_image(self, user_id: int, b64_data: str) -> None:
        await self._call_action(
            "send_private_msg",
            {"user_id": user_id, "message": [{"type": "image", "data": {"file": f"base64://{b64_data}"}}]},
        )

    async def send_private_record(self, user_id: int, b64_data: str) -> None:
        await self._call_action(
            "send_private_msg",
            {"user_id": user_id, "message": [{"type": "record", "data": {"file": f"base64://{b64_data}"}}]},
        )

    def _should_send_voice(self, reply: str, wants_voice: bool, *, force_voice: bool, proactive: bool) -> bool:
        tts_cfg = self.config.tts
        if self.tts is None or not tts_cfg.enabled:
            return False
        speech_text = prepare_speech_text(reply)
        if not speech_text:
            return False
        limit = tts_cfg.max_chars * 2 if force_voice else tts_cfg.max_chars
        if len(speech_text) > limit:
            return False
        if force_voice:
            return True
        if not wants_voice:
            return False
        prob = tts_cfg.proactive_probability if proactive else tts_cfg.send_probability
        return random.random() < prob

    async def _send_sticker_if_needed(self, user_id: int, sticker_tag: str | None) -> None:
        stk = self.config.stickers
        if sticker_tag and stk.enabled and random.random() < stk.send_probability:
            picked = self.stickers.pick_by_tag(sticker_tag)
            if picked is None:
                logger.info("模型选择的表情包标签 [%s] 没有对应图片", sticker_tag)
                return
            item, b64_data = picked
            await asyncio.sleep(random.uniform(0.3, 0.8))
            await self.send_private_image(user_id, b64_data)
            logger.info("发送表情包 [%s]: %s (标签=%s)", user_id, item.filename, sticker_tag)

    async def _send_reply_with_rhythm(
        self, user_id: int, reply: str, sticker_tag: str | None, reply_style: str | None = None,
    ) -> None:
        chat = self.config.chat
        chunks = split_reply_text(reply, chat.max_reply_chunks) if chat.split_reply else [reply]
        if len(chunks) > 1 and reply_style != "burst" and (
            reply_style in {"one", "tiny"} or random.random() < chat.merge_chunks_probability
        ):
            chunks = ["\n".join(chunks)]
        for idx, chunk in enumerate(chunks):
            if idx > 0:
                delay = random.uniform(chat.typing_delay_min, chat.typing_delay_max) + min(len(chunk) * 0.03, 1.0)
                await asyncio.sleep(delay)
            await self.send_private_msg(user_id, chunk)
        await self._optional_sticker(user_id, sticker_tag)

    async def _optional_sticker(self, user_id: int, sticker_tag: str | None) -> None:
        try:
            await self._send_sticker_if_needed(user_id, sticker_tag)
        except sqlite3.Error:
            raise
        except Exception as exc:
            logger.warning("跳过表情包：%s", type(exc).__name__)

    async def _deliver_model_reply(
        self,
        user_id: int,
        raw_reply: str,
        *,
        force_voice: bool = False,
        proactive: bool = False,
        reply_style: str | None = None,
    ) -> str:
        """剥离状态、表情包与语音标记、更新情绪并发送，发送成功后写入对话记录。"""
        uid = self.state_user_id(user_id)
        now = datetime.now()
        if self.config.emotion.enabled:
            reply = self.emotion.parse_and_apply_reply(uid, raw_reply, now=now)
            state = self._emotion_state(uid, now)
            current_emotion: str | None = None if state is None else state.emotion_label
        else:
            reply = raw_reply
            current_emotion = None

        reply, sticker_tag = extract_and_strip_sticker_tag(reply)
        reply, wants_voice, voice_emotion = extract_and_strip_voice_tag(reply)
        reply, new_persona_rules = extract_and_strip_persona_tags(reply)
        reply, sulk_reason = extract_and_strip_sulk_tag(reply)
        if not reply:
            raise RuntimeError("模型回复去掉状态与功能标记后没有正文")

        if self.config.personality.enabled and sulk_reason:
            self.personality.trigger_sulk(uid, sulk_reason, now)
        elif self.config.personality.enabled and self.config.emotion.enabled:
            self.personality.maybe_trigger_from_emotion(uid, state.emotion_label, state.mood, now)

        if self.config.growth.enabled and new_persona_rules:
            for rule in new_persona_rules:
                saved_rule = self.growth.add_persona_rule(uid, rule)
                logger.info("即时记录用户人设要求 [%s]: #%d", user_id, saved_rule.id)

        audio_bytes = None
        if self._should_send_voice(reply, wants_voice, force_voice=force_voice, proactive=proactive):
            assert self.tts is not None
            chosen_emotion = voice_emotion or current_emotion
            try:
                audio_bytes = await self.tts.synthesize(reply, emotion=chosen_emotion)
            except Exception as exc:
                logger.warning("语音合成失败，改用文字：%s", type(exc).__name__)
        if audio_bytes is not None:
            await self.send_private_record(user_id, base64.b64encode(audio_bytes).decode("ascii"))
            logger.info("已发送语音 [%s] (情绪=%s)", user_id, chosen_emotion or "默认")
            if self.config.tts.send_text_alongside:
                await asyncio.sleep(random.uniform(0.3, 0.8))
                await self._send_reply_with_rhythm(user_id, reply, sticker_tag, reply_style)
            else:
                await self._optional_sticker(user_id, sticker_tag)
        else:
            await self._send_reply_with_rhythm(user_id, reply, sticker_tag, reply_style)

        self.memory.add_message(uid, "assistant", reply)
        logger.info("已回复私聊 [%s]", user_id)
        return reply

    # -------------------- 向量与知识库同步 --------------------

    async def _embed_contents(self, contents: list[str]) -> dict[str, bytes] | None:
        if self.embedding is None:
            return None
        unique = list(dict.fromkeys(contents))
        if not unique:
            return {}
        vectors = await self.embedding.embed_texts(unique)
        return {text: pack_embedding(vec) for text, vec in zip(unique, vectors)}

    async def _sync_embeddings_and_knowledge(
        self, config: AppConfig, embedding: EmbeddingClient | None, *, commit: bool = True,
    ) -> dict[str, int]:
        """向量来源变化时清空旧向量，并为所有缺少向量的记忆和知识库文本块补算。"""
        with self.memory.conn if commit else nullcontext():
            return await self._sync_indexes(config, embedding)

    async def _sync_indexes(self, config: AppConfig, embedding: EmbeddingClient | None) -> dict[str, int]:
        signature = embedding_signature(config.embedding, config.llm)
        if self.memory.get_meta(EMBEDDING_SIGNATURE_KEY) != signature:
            self.memory.conn.execute("UPDATE memories SET embedding = NULL")
            self.memory.conn.execute("UPDATE kb_chunks SET embedding = NULL")
            self.memory.conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (EMBEDDING_SIGNATURE_KEY, signature),
            )

        if embedding is not None:
            missing = self.memory.list_memories_without_embedding()
            if missing:
                vectors = await embedding.embed_texts([m.content for m in missing])
                if len(vectors) != len(missing):
                    raise ValueError("向量服务返回的长期记忆数量不匹配")
                self.memory.conn.executemany(
                    "UPDATE memories SET embedding = ? WHERE id = ?",
                    [(pack_embedding(v), m.id) for m, v in zip(missing, vectors)],
                )

        if not config.knowledge.enabled:
            return {"indexed": 0, "skipped": 0, "removed": 0, "chunks": 0}
        return await self.knowledge.sync(embedding, commit=False)

    # -------------------- 管理命令 --------------------

    async def _handle_command(self, user_id: int, parsed: ParsedMessage) -> None:
        cmd, arg = normalize_command(parsed.text)
        exclusive = cmd in {"/pack", "/reload", "/kb", "/features"}
        async with self._gate.write() if exclusive else self._gate.read():
            if user_id not in self.owner_ids():
                return
            reply = await self._run_command(user_id, self.state_user_id(user_id), cmd, arg)
        if reply is None:
            # 不认识的命令按普通聊天处理
            self._enqueue_chat(user_id, parsed)
            return
        await self.send_private_msg(user_id, reply)

    async def _run_command(self, user_id: int, uid: str, cmd: str, arg: str) -> str | None:
        if cmd == "/help":
            return HELP_TEXT.format(name=self.persona.name)

        if cmd == "/growth":
            if not self.config.growth.enabled:
                return "自主学习成长模块当前未启用。"
            return self.growth.format_growth_report(uid, self.persona.name)

        if cmd == "/reflect":
            if not self.config.growth.enabled:
                return "自主学习成长模块当前未启用。"
            stats = await self.run_reflection(uid, force=True)
            if stats is None:
                return "距离上次反思还没有新的对话。"
            return (
                f"深度反思完成：成长特质 +{stats['traits_added']}/改{stats['traits_updated']}/删{stats['traits_deleted']}，"
                f"表达习惯 +{stats['expr_added']}/删{stats['expr_deleted']}，"
                f"记忆精简 +{stats['added']}/删{stats['deleted']}。\n发送 /成长 查看最新档案。"
            )

        if cmd == "/rules":
            if not self.config.growth.enabled:
                return "自主学习成长模块当前未启用。"
            rules = self.growth.list_persona_rules(uid)
            if not rules:
                return "目前还没有记录你明确提出的人设调整。聊天中直接告诉我你的要求，或用 /加要求 <内容> 添加。"
            lines = [f"当前已生效的人设与互动要求（共 {len(rules)} 条，最高优先级）："]
            lines.extend(f"#{r.id} {r.rule}" for r in rules)
            lines.append("发送 /删要求 <编号> 可撤销对应要求。")
            return "\n".join(lines)

        if cmd == "/addrule":
            if not self.config.growth.enabled:
                return "自主学习成长模块当前未启用。"
            if not arg:
                return "用法：/加要求 以后称呼我为老板"
            saved = self.growth.add_persona_rule(uid, arg)
            return f"已记下人设要求（#{saved.id}），从下一句起立即生效：{saved.rule}"

        if cmd in ("/ungrowth", "/unexpr", "/delrule", "/forget", "/unremind"):
            if not arg.isdigit():
                return f"用法：{cmd} <编号>"
            target_id = int(arg)
            if cmd == "/ungrowth":
                ok, name = self.growth.delete_trait(uid, target_id), "成长特质"
            elif cmd == "/unexpr":
                ok, name = self.growth.delete_expression(uid, target_id), "表达习惯"
            elif cmd == "/delrule":
                ok, name = self.growth.delete_persona_rule(uid, target_id), "人设要求"
            elif cmd == "/forget":
                ok, name = self.memory.delete_memory(uid, target_id), "记忆"
            else:
                ok, name = self.memory.delete_reminder(str(user_id), target_id), "提醒"
            return f"已删除{name} #{target_id}。" if ok else f"没找到编号为 #{target_id} 的{name}。"

        if cmd == "/status":
            if not self.config.emotion.enabled:
                return "情绪状态机当前未启用。"
            now = datetime.now()
            return self.emotion.format_status(
                uid, self.persona.name, now=now, restedness=self._restedness(now),
            )

        if cmd == "/life":
            if not self.config.life.enabled:
                return "生活模拟当前未启用（config.yaml 里 life.enabled）。"
            now = datetime.now()
            if arg in {"重试", "retry"}:
                return self.life.retry(now)
            return self.life.format_status(now)

        if cmd == "/diary":
            now = datetime.now()
            target = arg.strip()
            if target in {"昨天", "yesterday"}:
                target = self.life.resolve_day(now - timedelta(days=1))
            elif target and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", target):
                return "用法：/日记 [昨天|YYYY-MM-DD]"
            return self.life.format_diary(target or None, now)

        if cmd == "/wishes":
            if not self.config.life.enabled:
                return "生活模拟当前未启用（config.yaml 里 life.enabled）。"
            now = datetime.now()
            parts = arg.split(maxsplit=1)
            action = parts[0] if parts else ""
            value = parts[1].strip() if len(parts) > 1 else ""
            if action in {"加", "add"}:
                if not value:
                    return "用法：/愿望 加 周末去吃拉面"
                wish_id = self.life.add_wish(value, now)
                return f"已加入愿望清单（#{wish_id}）：{value}" if wish_id else "这条愿望已经在清单里了。"
            if action in {"完成", "done"}:
                if not value.isdigit():
                    return "用法：/愿望 完成 <编号>"
                ok = self.life.complete_wish(int(value), now)
                return f"已标记愿望 #{value} 完成。" if ok else f"没找到未完成的愿望 #{value}。"
            if action in {"删", "delete", "del"}:
                if not value.isdigit():
                    return "用法：/愿望 删 <编号>"
                ok = self.life.delete_wish(int(value))
                return f"已删除愿望 #{value}。" if ok else f"没找到愿望 #{value}。"
            if action:
                return "用法：/愿望 [加 <内容>|完成 <编号>|删 <编号>]"
            return self.life.format_wishes(now)

        if cmd == "/personality":
            if not self.config.personality.enabled:
                return "人格属性当前未启用（config.yaml 里 personality.enabled）。"
            now = datetime.now()
            if arg.strip() in {"重置", "reset"}:
                return self.personality.reset(now, uid)
            return self.personality.format_report(now, uid)

        if cmd == "/features":
            return await self._feature_command(arg)

        if cmd == "/memory":
            if arg and not re.fullmatch(r"[1-9][0-9]{0,8}", arg):
                return "用法：/记忆 [页码]，例如 /记忆 2"
            page = int(arg or "1")
            count = self.memory.count_memories(uid)
            if not count:
                return "目前还没有保存任何长期记忆。"
            pages = (count + 4) // 5
            if page > pages:
                return f"只有 {pages} 页，请发送 /记忆 {pages}。"
            lines = [f"当前共有 {count} 条长期记忆（第 {page}/{pages} 页）："]
            lines.extend(
                f"#{m.id} [{CATEGORY_LABELS[m.category]}·★{m.importance}{'·向量' if m.embedding else ''}] "
                f"{m.content[:180]}{'…' if len(m.content) > 180 else ''}"
                for m in self.memory.list_memories_page(uid, offset=(page - 1) * 5, limit=5)
            )
            if page < pages:
                lines.append(f"下一页：/记忆 {page + 1}")
            return "\n".join(lines)

        if cmd in {"/delete-data", "/confirm-delete"}:
            return await self._delete_data_command(user_id, uid, cmd, arg)

        if cmd == "/greetings":
            qq = str(user_id)
            if arg in {"开启", "on", "关闭", "off"}:
                self.proactive.set_greetings_enabled(qq, arg in {"开启", "on"})
            elif arg:
                return "用法：/主动问候 [开启|关闭]"
            if not self.config.proactive.enabled:
                return "主动消息总开关已关闭；开启 proactive.enabled 后，才会按个人设置发送闲聊问候及提醒。"
            enabled = self.proactive.greetings_enabled(qq)
            return f"闲聊问候{'已开启' if enabled else '已关闭'}；不影响已有提醒。"

        if cmd == "/privacy":
            return (
                "对话和长期记忆会保存在机器人所在设备。聊天、历史和召回片段会发给配置的对话模型；"
                "开启识图后图片会发给对话模型或视觉服务；启用远程向量或云语音时，相关文本也会发往对应服务。"
                "生活模拟开启后，当天作息计划、聊天摘要会发给模型用于生成计划和睡前日记，日记与愿望只保存在本地，不会主动发送。"
                "人格属性与怒气状态也只保存在本地。"
                "\n/清空对话 只重置短期上下文；/删除数据 可删除所选本地记录，不删除 QQ 或模型服务已接收的数据。"
            )

        if cmd == "/remember":
            if not arg:
                return "用法：/记住 要记住的内容"
            generation = self.memory.get_generation(uid)
            vectors = await self._embed_contents([arg])
            if not self.memory.is_generation_current(uid, generation):
                return "保存期间执行了本地删除，本次未保存。"
            mid = self.memory.add_memory(uid, arg, "other", 4, None if vectors is None else vectors[arg])
            return f"已手动记住（#{mid}）：{arg}"

        if cmd == "/summarize":
            stats = await self.run_memory_summarization(uid, force=True, reminder_user_id=str(user_id))
            if stats is None:
                return "没有需要总结的新对话。"
            return (
                f"记忆整理完成：新增 {stats['added']} 条，更新 {stats['updated']} 条，"
                f"删除 {stats['deleted']} 条，提取提醒 {stats['reminders']} 条。"
            )

        if cmd == "/remind":
            m = re.match(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+(.+)$", arg)
            if m is None:
                return "用法：/提醒 2026-12-01 09:00 去医院看牙"
            try:
                remind_at = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M")
            except ValueError:
                return f"「{m.group(1)}」不是有效的日期时间。"
            if remind_at <= datetime.now():
                return "这个时间已经过去了，换一个未来的时间吧。"
            rid = self.memory.add_reminder(str(user_id), remind_at, m.group(2).strip())
            return f"已记下提醒（#{rid}）：{remind_at:%Y-%m-%d %H:%M} - {m.group(2).strip()}"

        if cmd == "/reminders":
            items = self.memory.list_pending_reminders(str(user_id))
            if not items:
                return "目前没有待触发的提醒。"
            lines = [f"待触发提醒（共 {len(items)} 条）："]
            lines.extend(f"#{r.id} [{r.remind_at:%Y-%m-%d %H:%M}] {r.content}" for r in items)
            return "\n".join(lines)

        if cmd == "/kb":
            return await self._run_kb_command(arg)

        if cmd == "/sticker":
            sub = _STICKER_SUB_ALIASES.get(arg.lower(), arg.lower()) or "list"
            if sub == "scan":
                stats = self.stickers.scan_directory()
                return f"表情包目录扫描完成：新增 {stats['added']} 张，移除 {stats['removed']} 张，共 {stats['total']} 张。"
            items = self.stickers.list_stickers()
            if not items:
                return f"还没有表情包。把图片放入 {self.config.stickers.dir} 后发 /表情包 扫描，或发图后用 /偷图 <标签> 收藏。"
            return f"当前共有 {len(items)} 张表情包，可用标签：{' / '.join(self.stickers.get_available_tags())}"

        if cmd == "/steal":
            tags = [t for t in re.split(r"[\s,，]+", arg) if t]
            if not tags:
                return "用法：/偷图 <标签>，例如 /偷图 开心"
            url = self._last_image_url.get(str(user_id))
            if url is None:
                return "刚才没看到你发过图片，先发一张图片给我再发 /偷图 <标签>。"
            image = await download_image(url, self.config.vision.max_image_mb)
            item = self.stickers.save_sticker_from_bytes(image.data, tags)
            return f"收藏成功！已存为 {item.filename}，标签：{' / '.join(item.tags)}"

        if cmd == "/voice":
            return await self._run_voice_command(user_id, uid, arg)

        if cmd == "/pack":
            return await self._run_pack_command(arg)

        if cmd == "/reload":
            return await self._reload()

        if cmd == "/reset":
            qq = str(user_id)
            timer = self._debounce_tasks.pop(qq, None)
            if timer is not None:
                timer.cancel()
            self._pending_msgs.pop(qq, None)
            async with self._lock(self._chat_locks, qq):
                count = self.memory.reset_context(uid)
            return f"已清空 {count} 条短期对话上下文（未删除本地历史，未整理的对话仍会进入长期记忆）。"

        return None

    async def _delete_data_command(self, user_id: int, uid: str, cmd: str, arg: str) -> str:
        if cmd == "/delete-data":
            kinds: dict[str, DeletionKind] = {
                "历史": "chat", "记忆": "long_term", "全部": "both",
                "chat": "chat", "memory": "long_term", "all": "both",
            }
            if arg not in kinds:
                return "用法：/删除数据 <历史|记忆|全部>。范围仅为当前 QQ 和记录模式。"
            kind = kinds[arg]
            snapshot = self.memory.snapshot_deletion(uid, kind)
            life_count = self.life.count_summaries() if self.config.life.enabled and kind != "long_term" else 0
            if not (snapshot.message_count or snapshot.memory_count or snapshot.reflection_count) and not life_count:
                self._pending_deletions.pop(user_id, None)
                return "所选范围内没有可删除的记录。"
            token = secrets.token_hex(4)
            self._pending_deletions[user_id] = (uid, token, time.monotonic() + 120, snapshot)
            life_note = f"以及由聊天生成的 {life_count} 篇生活日记。" if life_count else ""
            return (
                f"将删除当前记录范围内的 {snapshot.message_count} 条对话、"
                f"{snapshot.memory_count} 条长期记忆和 {snapshot.reflection_count} 条反思摘要{life_note}"
                f"\n如确认，请在 2 分钟内发送 /确认删除 {token}\n"
                "不影响提醒、其他角色或平台副本。只删记忆时，保留的对话仍可能产生类似记忆。"
            )
        pending = self._pending_deletions.get(user_id)
        if pending is None or uid != pending[0] or time.monotonic() >= pending[2]:
            self._pending_deletions.pop(user_id, None)
            return "确认码无效或已过期，请重新预览。"
        if not re.fullmatch(r"[a-f0-9]{8}", arg) or not secrets.compare_digest(arg, pending[1]):
            return "确认码无效，请使用预览里给出的确认码。"
        async with self._lock(self._chat_locks, str(user_id)):
            if self._pending_deletions.get(user_id) is not pending or time.monotonic() >= pending[2]:
                return "确认码无效或已过期，请重新预览。"
            counts = self.memory.apply_deletion(pending[3])
            if counts is not None:
                if pending[3].kind == "both":
                    self.life.purge_all()
                    self.personality.purge_all()
                elif pending[3].kind == "chat":
                    self.life.purge_derived()
                    self.personality.clear_sulk(pending[0])
            self._pending_deletions.pop(user_id, None)
        if counts is None:
            return "确认已失效，请重新预览。"
        extra = ""
        if pending[3].kind != "long_term":
            if self.config.life.enabled:
                extra += "；由聊天生成的生活日记、角色记忆与愿望也已清理。"
            if self.config.personality.enabled:
                extra += "；当前用户的怒气状态也已清理。" if pending[3].kind == "chat" else "；人格属性与怒气也已重置。"
        return f"已删除 {counts['messages']} 条对话和 {counts['memories']} 条长期记忆{extra}"

    async def _run_kb_command(self, arg: str) -> str:
        if not self.config.knowledge.enabled:
            return "知识库当前未启用。"
        sub_parts = arg.split(maxsplit=1)
        raw_sub = sub_parts[0].lower() if sub_parts else "list"
        sub = _KB_SUB_ALIASES.get(raw_sub, raw_sub)
        sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""

        if sub == "reload":
            stats = await self.knowledge.sync(self.embedding)
            return (
                f"知识库同步完成：新增/更新 {stats['indexed']} 篇（{stats['chunks']} 块），"
                f"跳过未变更 {stats['skipped']} 篇，移除 {stats['removed']} 篇。"
            )
        if sub == "search":
            if not sub_arg:
                return "用法：/知识库 搜索 <关键词>"
            q_vec = None if self.embedding is None else await self.embedding.embed_text(sub_arg)
            hits = self.knowledge.search(sub_arg, q_vec, top_k=self.config.knowledge.top_k, min_score=0.1)
            if not hits:
                return "知识库里没找到相关内容。"
            lines = ["知识库检索结果："]
            lines.extend(f"- [{h.file_path}] (相似度 {h.score:.2f}) {h.content.replace(chr(10), ' ')[:100]}..." for h in hits)
            return "\n".join(lines)

        files = self.knowledge.list_files()
        if not files:
            return f"知识库目前为空。请把 .md 或 .txt 文件放入 {self.config.knowledge.dir} 后发送 /知识库 重载。"
        return "\n".join([f"已索引知识库文档（共 {len(files)} 篇）："] + [f"- {fp}（{cnt} 块）" for fp, cnt in files])

    async def _run_voice_command(self, user_id: int, uid: str, arg: str) -> str:
        tts_cfg = self.config.tts
        if not tts_cfg.enabled or self.tts is None:
            return "语音回复（TTS）当前未启用，请在 config.yaml 的 tts 段配置本地语音服务后发送 /重载。"
        sub_parts = arg.split(maxsplit=1)
        raw_sub = sub_parts[0].lower() if sub_parts else "status"
        sub = _VOICE_SUB_ALIASES.get(raw_sub, raw_sub)
        sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""

        if sub == "test":
            sample = sub_arg or "喂，能听见我说话吗，我刚测试一下语音效果。"
            emotion = self.emotion.get_state(uid, now=datetime.now()).emotion_label if self.config.emotion.enabled else None
            audio_bytes = await self.tts.synthesize(sample, emotion=emotion)
            await self.send_private_record(user_id, base64.b64encode(audio_bytes).decode("ascii"))
            return f"测试语音已发送（引擎：{tts_cfg.provider}，情绪：{emotion or '默认'}）。"

        refs = " / ".join(tts_cfg.emotion_refs.keys()) if tts_cfg.emotion_refs else "未配置（使用默认参考音色）"
        return (
            f"语音回复状态：已启用\n"
            f"- 引擎：{tts_cfg.provider} ({tts_cfg.base_url})\n"
            f"- 触发概率：日常 {tts_cfg.send_probability:.0%} / 主动消息 {tts_cfg.proactive_probability:.0%}\n"
            f"- 字数上限：{tts_cfg.max_chars} 字 | 格式：{tts_cfg.media_type} | 语速：{tts_cfg.speed}\n"
            f"- 情绪参考音色：{refs}\n"
            f"发送「/语音 测试 你好呀」可直接试听效果。"
        )

    @staticmethod
    def _tts_for_pack(config: TTSConfig, pack: Any) -> TTSConfig:
        if not config.enabled or pack is None or config.provider not in {"fish_speech", "gpt_sovits"}:
            return config
        if urlparse(config.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
            return config
        def asset(field: str, fallback: Any = "") -> Any:
            return pack.get(field, fallback) if isinstance(pack, dict) else getattr(pack, field, fallback)
        path = asset("default_voice_path")
        refs = asset("emotion_refs", {})
        if not path and not refs:
            return config
        updated = config.model_copy(deep=True)
        if path:
            updated.ref_audio_path = path
            updated.prompt_text = asset("default_prompt_text")
            updated.prompt_lang = asset("default_prompt_lang") or config.prompt_lang
            updated.reference_id = ""
        if refs:
            updated.emotion_refs.update({name: TTSReference.model_validate(ref) for name, ref in refs.items()})
        return updated

    async def _run_pack_command(self, arg: str) -> str:
        root_dir = self.persona_path.parent.resolve()
        personas_dir = root_dir / "personas"
        data_dir = self.config.memory.db_path.parent
        sub_parts = arg.split(maxsplit=1)
        raw_sub = sub_parts[0].lower() if sub_parts else "list"
        sub = _PACK_SUB_ALIASES.get(raw_sub, raw_sub)
        sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""

        if sub == "switch":
            if not sub_arg:
                return "用法：/人设包 切换 <人设包ID或路径> [希望TA对你的称呼]\n例如：/人设包 切换 takanashi_rikka 勇太"
            if sub_arg.startswith('"'):
                source, separator, call = sub_arg[1:].partition('"')
                if not separator or not source:
                    return '包含空格的路径请用双引号，例如 /人设包 切换 "D:\\我的人设\\角色.zip"'
                custom_call = call.strip() or None
            else:
                target_parts = sub_arg.split(maxsplit=1)
                source = target_parts[0]
                custom_call = target_parts[1].strip() if len(target_parts) > 1 else None
            new_tts = None
            try:
                with self.memory.conn, activate_pack(
                    source, root_dir, personas_dir=personas_dir, owner_call=custom_call,
                    knowledge_dir=self.config.knowledge.dir, stickers_dir=self.config.stickers.dir, data_dir=data_dir,
                    commit_indexes=self.memory.conn.commit,
                ) as applied:
                    persona = load_persona(self.persona_path)
                    voice_cfg = self._tts_for_pack(self.config.tts, applied)
                    new_tts = build_tts_client(voice_cfg, self.config.llm.api_key)
                    kb_stats = (
                        await self.knowledge.sync(self.embedding, commit=False)
                        if self.config.knowledge.enabled else {"indexed": 0, "removed": 0}
                    )
                    stk_total = self.stickers.scan_directory(commit=False)["total"] if self.config.stickers.enabled else 0
            except BaseException:
                if new_tts is not None:
                    await new_tts.close()
                raise

            old_tts, self.tts = self.tts, new_tts
            self.persona = persona
            self._persona_id = applied.pack_id
            self._runtime_epoch += 1
            self._pending_deletions.clear()
            await self._close_clients(old_tts)
            scope = "沿用原有共享记录" if self.config.memory.persona_scope == "shared" else "使用当前角色的独立记录"
            voice = "使用人设包提供的音色" if voice_cfg is not self.config.tts else "沿用现有语音配置"
            if not self.config.tts.enabled:
                voice = "语音未启用"
            return (
                f"已切换为人设包「{applied.title}」！\n"
                f"- 当前角色：{self.persona.name}（称呼你为：{self.persona.owner_call}）\n"
                f"- 设定知识库：共 {applied.knowledge_count} 篇（本次索引更新 {kb_stats['indexed']} 篇，清理旧文档 {kb_stats['removed']} 篇）\n"
                f"- 当前可用表情包：共 {stk_total} 张\n"
                f"- 记忆：{scope}；语音：{voice}"
            )

        active = read_active_pack(data_dir)
        active_desc = (
            f"{active['title']} (id={active['id']})"
            if active
            else f"{self.persona.name}（当前 persona.yaml）"
        )
        packs = discover_packs(personas_dir)
        lines = [f"当前人设：{active_desc} | 对你的称呼：{self.persona.owner_call}"]
        if packs:
            lines.append("可切换的标准人设包：")
            for m, _, kb_cnt in packs:
                lines.append(f"- {m.id}：{m.title}（知识库 {kb_cnt} 篇）")
            lines.append("发送「/人设包 切换 <ID> [称呼]」即可免重启切换。")
        else:
            lines.append(f"personas/ 目录下暂未发现人设包（可参考 personas/AGENT_PROMPT_人设卡制作规范.md 制作）。")
        return "\n".join(lines)

    def _feature_status(self) -> str:
        lines = ["功能开关：", *status_lines(self.config), usage_text()]
        lines.append("高级项（识图/语音/向量）可单独用 /功能 开启/关闭 <名称> 指定，切换后通常需要重启。")
        if not self.config.life.enabled:
            lines.append("生活模拟关闭时，/生活、/日记、/愿望 不会工作。")
        if not self.config.personality.enabled:
            lines.append("人格属性关闭时，/人格 不会工作，语气也不会受属性影响。")
        return "\n".join(lines)

    async def _feature_command(self, arg: str) -> str:
        parts = arg.split()
        if not parts:
            return self._feature_status()
        action = parts[0].lower()
        if action not in {"开启", "关闭", "on", "off"}:
            return usage_text()
        targets = parts[1:]
        if not targets:
            return usage_text()
        enabled = action in {"开启", "on"}
        picked: dict[str, object] = {}
        for target in targets:
            if target.lower() in {"全部", "all"}:
                for feature in bulk_features():
                    picked.setdefault(feature.id, feature)
                continue
            feature = resolve_feature(target)
            if feature is None:
                return f"不认识的功能：{target}\n{usage_text()}\n可发 /功能 查看全部开关。"
            picked.setdefault(feature.id, feature)
        try:
            for feature in picked.values():
                set_section_flag(self.config_path, feature.section, feature.key, enabled)
            new_config = load_config(self.config_path)
        except ConfigEditError as exc:
            return f"修改配置失败：{exc}\n可改用 python deploy.py features。"
        except Exception as exc:
            return f"修改配置后加载失败：{type(exc).__name__}。请检查 config.yaml 或重启机器人。"
        self.config = new_config
        await self._apply_feature_runtime(list(picked.values()))
        changed = "、".join(feature.label for feature in picked.values())
        restart = [feature.label for feature in picked.values() if feature.restart_required]
        note = f"\n以下功能切换后需要重启才能完全生效：{'、'.join(restart)}。" if restart else ""
        return f"已{'开启' if enabled else '关闭'}：{changed}。{note}\n{self._feature_status()}"

    async def _apply_feature_runtime(self, features: list) -> None:
        for feature in features:
            runtime = feature.runtime
            if runtime == "life":
                self.life.update_config(self.config.life, self.config.calendar)
            elif runtime == "personality":
                self.personality.update_config(self.config.personality)
            elif runtime == "proactive":
                self.proactive.update_config(self.config.proactive)
            elif runtime == "growth":
                self.growth.update_config(self.config.growth)
            elif runtime == "emotion":
                self.emotion.update_config(self.config.emotion)
            elif runtime == "stickers":
                self.stickers.update_config(self.config.stickers)
                if self.config.stickers.enabled:
                    try:
                        self.stickers.scan_directory()
                    except OSError as exc:
                        logger.warning("表情包重新扫描失败：%s", type(exc).__name__)
            elif runtime == "knowledge":
                self.knowledge.update_config(self.config.knowledge)
                if self.config.knowledge.enabled:
                    try:
                        await self.knowledge.sync(self.embedding)
                    except Exception as exc:
                        logger.warning("知识库同步失败：%s", type(exc).__name__)

    async def _reload(self) -> str:
        new_config = load_config(self.config_path)
        old = self.config
        if old.onebot.model_dump(exclude={"owner_qq"}) != new_config.onebot.model_dump(exclude={"owner_qq"}) or (
            old.memory.db_path != new_config.memory.db_path
        ):
            return "监听地址、鉴权信息、动作超时或数据库路径发生变化，需要重启程序后生效。"

        recover_pack_activation(new_config.memory.db_path.parent)
        new_persona = load_persona(self.persona_path)
        active = read_active_pack(new_config.memory.db_path.parent)
        new_llm = new_embedding = new_tts = None
        try:
            new_llm = self._llm_factory(new_config.llm, new_config.vision)
            new_embedding = self._build_embedding(new_config)
            new_tts = build_tts_client(self._tts_for_pack(new_config.tts, active), new_config.llm.api_key)
            self.knowledge.update_config(new_config.knowledge)
            self.stickers.update_config(new_config.stickers)
            with self.memory.conn:
                kb_stats = await self._sync_embeddings_and_knowledge(new_config, new_embedding, commit=False)
                stk_total = self.stickers.scan_directory(commit=False)["total"] if new_config.stickers.enabled else 0
        except BaseException:
            self.knowledge.update_config(old.knowledge)
            self.stickers.update_config(old.stickers)
            await self._close_clients(new_llm, new_embedding, new_tts)
            raise

        old_clients = (self.llm, self.embedding, self.tts)
        self.config = new_config
        self.persona = new_persona
        self._persona_id = str(active["id"]) if active else "@local"
        self._runtime_epoch += 1
        self._pending_deletions.clear()
        self.llm = new_llm
        self.embedding = new_embedding
        self.tts = new_tts
        self.emotion.update_config(new_config.emotion)
        self.growth.update_config(new_config.growth)
        self.proactive.update_config(new_config.proactive)
        self.life.update_config(new_config.life, new_config.calendar)
        self.personality.update_config(new_config.personality)
        await self._close_clients(*old_clients)
        return (
            f"配置已重载，当前人格为 {self.persona.name}，模型为 {self.config.llm.model}。"
            f"知识库更新 {kb_stats['indexed']} 个文件，表情包 {stk_total} 张。"
        )

    # -------------------- 消息接收与防抖 --------------------

    def _on_private_message(self, user_id: int, parsed: ParsedMessage) -> None:
        """同步处理一条私聊消息：只做筛选与排队，耗时工作交给后台任务。"""
        if user_id not in self.config.onebot.owner_qq:
            logger.debug("忽略非白名单用户 %s 的私聊消息", user_id)
            return
        if not parsed.text and not parsed.image_urls:
            return

        uid = str(user_id)
        logger.info("收到私聊 [%s] (图片=%d)", uid, len(parsed.image_urls))
        is_command = parsed.text.startswith("/") and not parsed.image_urls
        if not is_command and self._in_deep_sleep():
            self._record_silent_message(user_id, parsed)
            return
        if len(parsed.text) > MAX_INPUT_CHARS:
            self._spawn_request(lambda: self.send_private_msg(user_id, "这条消息太长了，请分成几条发送。"), "发送长度提示")
            return
        if parsed.image_urls:
            self._last_image_url[uid] = parsed.image_urls[-1]
            stk = self.config.stickers
            if stk.enabled and stk.auto_steal and parsed.is_sticker_like:
                self._spawn_request(lambda: self._auto_steal_sticker(parsed.image_urls[-1], parsed.text), "自动收藏表情")

        if is_command:
            self._spawn_request(lambda: self._handle_command(user_id, parsed), "命令", user_id)
            return
        self._enqueue_chat(user_id, parsed)

    def _in_deep_sleep(self) -> bool:
        try:
            return self.life.in_deep_sleep(datetime.now())
        except Exception as exc:
            logger.warning("深度睡眠判断失败，按正常回复处理：%s", type(exc).__name__)
            return False

    def _record_silent_message(self, user_id: int, parsed: ParsedMessage) -> None:
        """深度睡眠时只把消息记入对话，不生成也不发送回复。"""
        self.memory.add_message(self.state_user_id(user_id), "user", parsed.text)
        logger.info("深度睡眠中，已记录私聊但不回复 [%s]", user_id)

    def _enqueue_chat(self, user_id: int, parsed: ParsedMessage) -> None:
        uid = str(user_id)
        self._pending_msgs.setdefault(uid, []).append(parsed)
        old_timer = self._debounce_tasks.get(uid)
        if old_timer is not None:
            old_timer.cancel()
        self._debounce_tasks[uid] = self._spawn_request(lambda: self._debounced_reply(user_id), "回复", user_id)

    async def _auto_steal_sticker(self, url: str, context_text: str = "") -> None:
        async with self._gate.read():
            if not (self.config.stickers.enabled and self.config.stickers.auto_steal):
                return
            image = await download_image(url, self.config.vision.max_image_mb)
            if self.config.vision.enabled:
                tags = await self.llm.tag_sticker(to_vision_data_url(image), context_text)
            else:
                tags = ["日常"]
            self.stickers.save_sticker_from_bytes(image.data, tags)
            logger.info("已自动收藏表情包")

    async def _debounced_reply(self, user_id: int) -> None:
        uid = str(user_id)
        # 等待期间收到新消息会取消本任务，由新任务合并全部消息
        await asyncio.sleep(self.config.chat.debounce_seconds)
        if self._debounce_tasks.pop(uid) is not asyncio.current_task():
            raise RuntimeError(f"防抖任务状态错乱 [{uid}]")
        buffered = self._pending_msgs.pop(uid)

        combined_text = "\n".join(item.text for item in buffered if item.text).strip()
        image_urls = [url for item in buffered for url in item.image_urls]
        async with self._gate.read():
            if user_id in self.owner_ids():
                async with self._lock(self._chat_locks, uid):
                    await self._generate_and_send_reply(user_id, combined_text, image_urls)

    # -------------------- 对话生成 --------------------

    async def _prepare_user_text(self, user_text: str, image_urls: list[str]) -> tuple[str, list[str]]:
        """处理图片：返回 (写入对话记录的文本, 直接附加给主模型的图片 data URL)。"""
        vision = self.config.vision
        if not image_urls or not vision.enabled:
            return user_text, []
        images = [await download_image(url, vision.max_image_mb) for url in image_urls[: vision.max_images]]
        data_urls = [to_vision_data_url(img) for img in images]
        if vision.mode == "direct":
            return user_text, data_urls
        caption = await self.llm.describe_images(data_urls, user_text)
        return f"{user_text}\n[图片内容：{caption}]".strip(), []

    def _growth_context(self, uid: str) -> tuple[list[Any], list[Any]]:
        if not self.config.growth.enabled:
            return [], []
        return self.growth.list_traits(uid), self.growth.list_expressions(uid)

    def _static_prompt(self, uid: str) -> str:
        traits, expressions = self._growth_context(uid)
        persona_rules = self.growth.list_persona_rules(uid) if self.config.growth.enabled else []
        return build_static_system_prompt(
            persona=self.persona,
            growth_traits=traits,
            expressions=expressions,
            split_reply=self.config.chat.split_reply,
            enable_emotion=self.config.emotion.enabled,
            sticker_tags=self.stickers.get_available_tags() if self.config.stickers.enabled else [],
            enable_voice=self.config.tts.enabled,
            persona_rules=persona_rules,
            enable_persona_adapt=self.config.growth.enabled,
            routine=self.persona.routine,
            temperament=self.persona.temperament,
            enable_personality=self.config.personality.enabled,
        )

    async def _generate_and_send_reply(self, user_id: int, user_text: str, image_urls: list[str]) -> None:
        skip_rag = self.config.optimization.short_message_skip_rag and not image_urls and should_skip_rag(user_text)
        await self.chat.reply(user_id, user_text, image_urls, skip_rag)

    def state_user_id(self, user_id: int) -> str:
        role = self._persona_id if self.config.memory.persona_scope == "isolated" else None
        return scoped_user_id(user_id, role)

    # -------------------- 生活模拟 --------------------

    def _restedness(self, now: datetime) -> float:
        return self.life.restedness(now) if self.config.life.enabled else 1.0

    def _life_mood(self) -> tuple[float, float] | None:
        if not self.config.emotion.enabled:
            return None
        owner = self.life.primary_owner
        if not owner:
            return None
        state = self.emotion.get_state(self.state_user_id(owner), now=datetime.now())
        return state.mood, state.energy

    def _emotion_state(self, uid: str, now: datetime):
        if not self.config.emotion.enabled:
            return None
        return self.emotion.get_state(uid, now=now, restedness=self._restedness(now))

    def life_context(self, now: datetime) -> str | None:
        if not self.config.life.enabled:
            return None
        try:
            return self.life.format_context(now)
        except Exception as exc:
            logger.warning("生活上下文生成失败：%s", type(exc).__name__)
            return None

    def personality_context(self, uid: str, now: datetime, comforted: bool = False) -> str | None:
        if not self.config.personality.enabled:
            return None
        try:
            return self.personality.prompt_context(uid, now, comforted=comforted)
        except Exception as exc:
            logger.warning("人格上下文生成失败：%s", type(exc).__name__)
            return None

    def reply_style(self, now: datetime, uid: str | None = None) -> str:
        weights = self.config.chat.reply_style_weights
        styles = list(weights)
        style = random.choices(styles, weights=[weights[item] for item in styles], k=1)[0]
        if self.config.personality.enabled:
            style = self.personality.adjust_style(style, user_id=uid)
        if self.config.life.enabled and self.config.emotion.enabled:
            owner = self.life.primary_owner
            if owner:
                try:
                    state = self._emotion_state(self.state_user_id(owner), now)
                    snapshot = self.life.snapshot(now)
                    if snapshot.asleep and self.config.life.respond_while_asleep == "groggy":
                        style = "one"
                    elif state is not None and (state.mood < 15 or state.energy < 10):
                        style = "tiny"
                    elif state is not None and (state.mood < 30 or state.energy < 25):
                        style = "one"
                    elif snapshot.availability == "busy" and style == "burst":
                        style = "one"
                except Exception as exc:
                    logger.debug("回复风格采样失败：%s", type(exc).__name__)
        return style

    async def query_embedding(self, text: str):
        if self.embedding is None:
            return None
        try:
            return await self.embedding.embed_text(text)
        except Exception as exc:
            logger.warning("向量查询失败，改用关键词：%s", type(exc).__name__)
            return None

    def _schedule_background_jobs(self, uid: str, qq: int) -> None:
        epoch = self._runtime_epoch

        async def run_job(reflect: bool) -> None:
            async with self._gate.read():
                if epoch != self._runtime_epoch:
                    return
                if reflect:
                    await self.run_reflection(uid, force=False)
                else:
                    await self.run_memory_summarization(uid, force=False, reminder_user_id=str(qq))

        threshold = self.config.memory.summarize_every_n_messages
        if (
            not self._lock(self._summary_locks, uid).locked()
            and self.memory.count_unsummarized_messages(uid) >= threshold
        ):
            self._spawn_request(lambda: run_job(False), "后台记忆整理")

        growth = self.config.growth
        if growth.enabled and not self._lock(self._reflect_locks, uid).locked():
            since = self.memory.count_messages_after_id(uid, self.growth.get_last_reflected_message_id(uid))
            if since >= growth.reflect_every_n_messages:
                self._spawn_request(lambda: run_job(True), "后台反思")

    # -------------------- 主动消息 --------------------

    async def _proactive_memories(self, uid: str, query: str) -> list[MemoryItem]:
        opt = self.config.optimization
        if not (opt.core_memory_limit or opt.recalled_memory_limit):
            return []
        query_vec = await self.query_embedding(query)
        return self.memory.get_relevant_memories(
            uid, query, opt.core_memory_limit + opt.recalled_memory_limit, query_vec
        )

    async def _generate_proactive(
        self, user_id: int, reminder_content: str | None, reason: str | None = None,
    ) -> str:
        uid = self.state_user_id(user_id)
        now = datetime.now()
        dynamic_ctx = build_dynamic_turn_context(
            memories=await self._proactive_memories(uid, reminder_content or "日常问候 近况"),
            kb_chunks=[],
            emotion_state=self._emotion_state(uid, now),
            last_msg_time=self.memory.get_last_message_time(uid),
            now=now,
            life_context=self.life_context(now),
            personality_context=self.personality_context(uid, now),
        )
        messages = build_proactive_messages(
            self._static_prompt(uid), dynamic_ctx, reminder_content, reason,
        )
        with chat_request_purpose("proactive_greeting" if reminder_content is None else "proactive_reminder"):
            return await self.llm.chat(messages)

    async def send_reminder(self, user_id: int, content: str) -> None:
        async with self._lock(self._chat_locks, str(user_id)):
            try:
                raw_reply = await self._generate_proactive(user_id, content)
            except sqlite3.Error:
                raise
            except Exception as exc:
                logger.warning("提醒润色失败，按原文发送：%s", type(exc).__name__)
                await self.send_private_msg(user_id, f"提醒：{content}")
                return
            logger.info("发送日程提醒 [%s]", user_id)
            await self._deliver_model_reply(user_id, raw_reply, proactive=True, reply_style="one")

    async def send_missed_reminders(self, user_id: int, items: list[ReminderItem]) -> None:
        lines = ["我刚才不在线，错过了这些提醒："]
        lines.extend(f"- [{r.remind_at:%m-%d %H:%M}] {r.content}" for r in items)
        text = "\n".join(lines)
        async with self._lock(self._chat_locks, str(user_id)):
            await self.send_private_msg(user_id, text)
            self.memory.add_message(self.state_user_id(user_id), "assistant", text)

    async def send_greeting(self, user_id: int, reason: str | None = None) -> bool:
        async with self._lock(self._chat_locks, str(user_id)):
            raw_reply = await self._generate_proactive(user_id, None, reason)
            cleaned = re.sub(r"<s[^>]*>", "", raw_reply).strip()
            if cleaned.upper().startswith("SKIP"):
                logger.info("模型决定本次不主动打扰 [%s]", user_id)
                return False
            await self._deliver_model_reply(user_id, raw_reply, proactive=True, reply_style="one")
            return True

    def _life_reason(self, user_id: int, now: datetime, sent_today: int) -> str | None:
        if not self.config.life.enabled:
            return None
        uid = str(user_id)
        if not self.proactive.greetings_enabled(uid):
            return None
        skip_until = self.proactive.skip_until(uid)
        if skip_until is not None and skip_until > now:
            return None
        lookup_uid = self.state_user_id(user_id)
        last_user = self.memory.get_last_user_message_time(lookup_uid)
        return self.life.proactive_opportunity(
            now,
            last_user,
            sent_today=sent_today,
            max_daily=self.config.proactive.max_daily_proactive,
            min_idle_hours=self.config.proactive.min_idle_hours,
            quiet=self.proactive.is_quiet_hour(now.hour),
        )

    async def _proactive_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.proactive.check_interval_seconds)
            try:
                now = datetime.now()
                async with self._gate.read():
                    await self.proactive.tick_once(
                        now, self,
                        life_reason_provider=self._life_reason,
                        life_enabled=self.config.life.enabled,
                        greeting_allowed=lambda owner: not self.personality.suppresses_proactive(
                            self.state_user_id(owner), now
                        ),
                    )
            except sqlite3.Error:
                raise
            except Exception as exc:
                logger.warning("主动消息本轮失败：%s", type(exc).__name__)

    # -------------------- 生活模拟后台任务 --------------------

    def _spawn_life(self, coro: Any, name: str) -> None:
        async def run() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("%s失败：%s", name, type(exc).__name__)

        try:
            self._spawn(run())
        except RuntimeError:
            logger.debug("%s未启动：服务尚未运行", name)

    async def _life_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.life.check_interval_seconds)
            if not self.config.life.enabled:
                continue
            try:
                now = datetime.now()
                async with self._gate.read():
                    tick = self.life.tick(now)
                for event in tick.events:
                    if event.kind == "sleep_delay":
                        logger.info("生活记录：决定晚睡 %s", event.detail)
                    elif event.item is not None:
                        logger.info("生活记录：%s「%s」", event.kind, event.item.title)
                    self.personality.apply_life_event(
                        event.kind,
                        event.item.kind if event.item is not None else "",
                        now,
                        event.detail,
                    )
                if tick.plan_needed:
                    self._spawn_life(self._run_life_plan(now), "生活计划")
                if tick.summary_needed:
                    self._spawn_life(self._run_life_summary(now, tick.summary_day), "生活总结")
                self.life.prune(now)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("生活循环本轮失败：%s", type(exc).__name__)

    async def _run_life_plan(self, now: datetime) -> None:
        persona_id = self._persona_id
        epoch = self._runtime_epoch
        async with self._lock(self._life_locks, f"life-plan:{persona_id}:{self.life.resolve_day(now)}"):
            day = self.life.claim_plan(now)
            if day is None:
                return
            try:
                diary, intents, unfinished = self.life.plan_history(now)
                traits = self.life.effective_traits(now)
                wishes = self.life.open_wishes()
                personality_scores = self.personality.scores(now) if self.config.personality.enabled else None
                messages = build_life_plan_messages(
                    self.persona,
                    day.day_kind,
                    now,
                    day_label=self.life.day_label(day.day),
                    procrastination=traits.procrastination,
                    forgetfulness=traits.forgetfulness,
                    night_owl=traits.night_owl_probability,
                    personality=personality_scores,
                    wishes=wishes,
                    yesterday_diary=diary,
                    tomorrow_intent=intents,
                    unfinished=unfinished,
                    recent_life=self.life.recent_life(now),
                    life_memories=self.life.life_memories(),
                    chat_digest=self.life.chat_digest(day.day, now),
                    max_items=self.config.life.max_plan_items,
                )
                with chat_request_purpose("life_plan"):
                    plan = await self.llm.plan_day(messages, self.config.life.plan_model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("生活计划生成失败：%s", type(exc).__name__)
                self.life.fail_plan(persona_id, day.day, datetime.now())
                return
            if self._runtime_epoch != epoch:
                self.life.fail_plan(persona_id, day.day, datetime.now())
                return
            if not self.life.finish_plan(persona_id, day.day, plan, datetime.now()):
                logger.warning("生活计划结果已过期或角色已切换，已丢弃 [%s %s]", persona_id, day.day)

    async def _run_life_summary(self, now: datetime, day_key: str | None = None) -> None:
        persona_id = self._persona_id
        epoch = self._runtime_epoch
        lock_day = day_key or self.life.resolve_day(now)
        async with self._lock(self._life_locks, f"life-summary:{persona_id}:{lock_day}"):
            day = self.life.claim_summary(now, day_key)
            if day is None:
                return
            try:
                items = self.life.summary_items(day.day)
                status_labels = {"planned": "没做", "done": "完成", "skipped": "跳过", "missed": "错过", "postponed": "推迟"}
                items_text = "\n".join(
                    f"- {item.planned_start:%H:%M}-{item.planned_end:%H:%M} {item.title}"
                    f"（{status_labels.get(item.status, item.status)}）"
                    for item in items
                )
                owner = self.life.primary_owner
                emotion_line = "平静"
                if self.config.emotion.enabled and owner:
                    state = self._emotion_state(self.state_user_id(owner), now)
                    if state is not None:
                        emotion_line = f"情绪「{state.emotion_label}」，心情 {state.mood:.0f}，精力 {state.energy:.0f}"
                _, intents, _ = self.life.plan_history(now, day.day)
                wishes = self.life.open_wishes()
                personality_scores = self.personality.scores(now) if self.config.personality.enabled else None
                messages = build_life_summary_messages(
                    self.persona,
                    day.day,
                    day.day_kind,
                    day_label=self.life.day_label(day.day),
                    wake_at=day.wake_at,
                    sleep_at=day.sleep_at,
                    sleep_delay_min=day.sleep_delay_min,
                    items_text=items_text,
                    chat_digest=self.life.chat_digest(day.day, day.sleep_at),
                    emotion_line=emotion_line,
                    yesterday_intent=intents,
                    wishes=wishes,
                    personality=personality_scores,
                    now=now,
                )
                with chat_request_purpose("life_summary"):
                    summary = await self.llm.summarize_day(messages, self.config.life.summary_model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("生活总结生成失败：%s", type(exc).__name__)
                self.life.fail_summary(persona_id, day.day, datetime.now())
                return
            if self._runtime_epoch != epoch:
                self.life.fail_summary(persona_id, day.day, datetime.now())
                return
            if not self.life.save_summary(persona_id, day.day, summary, datetime.now()):
                logger.warning("生活总结结果已过期或角色已切换，已丢弃 [%s %s]", persona_id, day.day)
                return
            self.personality.apply_summary_deltas(summary.personality_deltas, datetime.now())

    # -------------------- 后台记忆整理与反思 --------------------

    async def run_memory_summarization(
        self, user_id: str, force: bool, *, reminder_user_id: str | None = None,
    ) -> dict[str, int] | None:
        async with self._lock(self._summary_locks, user_id):
            generation = self.memory.get_generation(user_id)
            batch = self.memory.get_unsummarized_messages(user_id, limit=self.config.memory.summary_batch_limit)
            if not batch or (not force and len(batch) < self.config.memory.summarize_every_n_messages):
                return None

            conv_query = "\n".join(m.content for m in batch)
            limit = self.config.optimization.summarize_compare_top_k
            conv_vec = await self.query_embedding(conv_query[:2000]) if limit > 0 else None
            existing = self.memory.get_relevant_memories(
                user_id, conv_query, limit, conv_vec
            )
            ops = await self.llm.extract_memories(
                build_memory_extraction_messages(existing, batch, self.persona.name, datetime.now())
            )
            vectors = await self._embed_contents([a.content for a in ops.add] + [u.content for u in ops.update])
            if not self.memory.is_generation_current(user_id, generation):
                return None
            with self.memory.conn:
                stats = self.memory.apply_memory_ops(user_id, ops, vectors, reminder_user_id=reminder_user_id)
                self.memory.mark_messages_summarized([m.id for m in batch])
            self.memory.prune_messages(user_id, self.config.memory.message_retention_limit)
            logger.info(
                "后台记忆整理完成 [%s]: 新增=%d 更新=%d 删除=%d 提醒=%d",
                user_id, stats["added"], stats["updated"], stats["deleted"], stats["reminders"],
            )
            return stats

    async def run_reflection(self, user_id: str, force: bool) -> dict[str, int] | None:
        """深度反思：演进成长特质、学习表达习惯，并合并精简长期记忆。"""
        async with self._lock(self._reflect_locks, user_id):
            generation = self.memory.get_generation(user_id)
            last_ref_id = self.growth.get_last_reflected_message_id(user_id)
            recent = self.memory.get_messages_after_id(user_id, after_id=last_ref_id, limit=80)
            if not recent or (not force and len(recent) < self.config.growth.reflect_every_n_messages):
                return None

            prompt = build_reflection_messages(
                persona=self.persona,
                current_traits=self.growth.list_traits(user_id),
                current_expressions=self.growth.list_expressions(user_id),
                current_memories=self.memory.list_memories(user_id, limit=40),
                recent_messages=recent,
            )
            result = await self.llm.run_reflection(prompt, self.config.growth.reflection_model)
            mem_ops = MemoryOps(add=result.memory_add, update=[], delete=result.memory_delete, reminders=[])
            vectors = await self._embed_contents([a.content for a in result.memory_add])
            if not self.memory.is_generation_current(user_id, generation):
                return None
            with self.memory.conn:
                m_stats = self.memory.apply_memory_ops(user_id, mem_ops, vectors)
                g_stats = self.growth.apply_reflection(user_id, result, recent[-1].id)
            combined = {**g_stats, "added": m_stats["added"], "deleted": m_stats["deleted"]}
            logger.info("深度反思完成 [%s]: %s", user_id, combined)
            return combined

    # -------------------- WebSocket 服务 --------------------

    def _receive_message(self, user_id: int, message: Any) -> None:
        try:
            parsed = parse_onebot_message(message)
        except (AttributeError, KeyError, TypeError, ValueError):
            logger.warning("忽略无效 OneBot 消息段")
            return
        self._on_private_message(user_id, parsed)

    async def _ws_handler(self, ws: ServerConnection) -> None:
        await self.transport.connection_loop(ws)

    @staticmethod
    async def _close_clients(*clients: Any) -> None:
        for client in clients:
            if client is not None:
                try:
                    await client.close()
                except Exception as exc:
                    logger.warning("关闭服务客户端失败：%s", type(exc).__name__)

    async def _initialize_optional_indexes(self) -> None:
        try:
            stats = await self._sync_embeddings_and_knowledge(self.config, self.embedding)
            logger.info("知识库已就绪: %s", stats)
        except sqlite3.Error:
            raise
        except Exception as exc:
            logger.warning("可选索引未初始化：%s。保留文字聊天。", type(exc).__name__)
            await self._close_clients(self.embedding)
            self.embedding = None
            if self.config.knowledge.enabled:
                try:
                    await self.knowledge.sync(None)
                except sqlite3.Error:
                    raise
                except Exception as kb_exc:
                    logger.warning("暂时关闭知识库，修复文件后可 /重载：%s", type(kb_exc).__name__)
                    self.config.knowledge = self.config.knowledge.model_copy(update={"enabled": False})
                    self.knowledge.update_config(self.config.knowledge)
        if self.config.stickers.enabled:
            try:
                logger.info("表情包库已就绪: 共 %d 张", self.stickers.scan_directory()["total"])
            except OSError as exc:
                logger.warning("暂时关闭表情包，修复目录后可 /重载：%s", type(exc).__name__)
                self.config.stickers = self.config.stickers.model_copy(update={"enabled": False})
                self.stickers.update_config(self.config.stickers)

    async def serve_forever(self) -> None:
        try:
            await self._initialize_optional_indexes()
            await self._serve_transport()
        finally:
            self._tg = None
            self.listen_host = None
            self.listen_port = None
            await self._close_clients(self.llm, self.embedding, self.tts)

    async def _serve_transport(self) -> None:
        onebot = self.config.onebot
        logger.info(
            "当前人设: %s | 主模型: %s | 语义向量: %s | 识图: %s | 语音: %s | 私聊白名单: %s",
            self.persona.name,
            self.config.llm.model,
            "已启用" if self.embedding is not None else "未启用（关键词检索）",
            self.config.vision.mode if self.config.vision.enabled else "已关闭",
            self.config.tts.provider if self.config.tts.enabled else "已关闭",
            onebot.owner_qq,
        )
        if not self.config.life.enabled or not self.config.personality.enabled:
            logger.info(
                "新功能未启用：在 QQ 里发送 /功能 开启 生活 或 /功能 开启 人格；"
                "也可以运行 python deploy.py features 或手动修改 config.yaml 后 /重载。"
            )
        async with asyncio.TaskGroup() as tg:
            self._tg = tg
            tg.create_task(self._proactive_loop())
            tg.create_task(self._life_loop())
            async with serve(
                self._ws_handler, onebot.host, onebot.port, process_request=self.transport.process_request
            ) as server:
                sockets = server.sockets
                # Prefer IPv4 for local LLBot when both families were bound.
                # With port=0 each family may be assigned a different port.
                bound = next((sock for sock in sockets if len(sock.getsockname()) == 2), sockets[0])
                host, port, *_ = bound.getsockname()
                self.listen_host, self.listen_port = host, port
                logger.info(
                    "OneBot v11 反向 WebSocket 服务已启动: ws://%s:%d%s",
                    f"[{host}]" if ":" in host else host, port, onebot.path,
                )
                self.started.set()
                self._publish_status()
                await server.serve_forever()

    def close(self) -> None:
        self.memory.close()

