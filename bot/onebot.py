from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import random
import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response
from websockets.exceptions import ConnectionClosedError

from .config import AppConfig, PersonaConfig, load_config, load_persona
from .embedding import EmbeddingClient, build_embedding_client, embedding_signature, pack_embedding
from .growth import GrowthManager, extract_and_strip_persona_tags
from .images import download_image, to_vision_data_url
from .knowledge import KnowledgeBase
from .llm import LLMClient
from .memory import MemoryItem, MemoryStore, ReminderItem
from .persona_pack import apply_pack, discover_packs, read_active_pack
from .proactive import ProactiveScheduler
from .prompt import (
    CATEGORY_LABELS,
    build_chat_messages,
    build_dynamic_turn_context,
    build_memory_extraction_messages,
    build_proactive_messages,
    build_reflection_messages,
    build_static_system_prompt,
)
from .schemas import MemoryOps
from .state import EmotionStateManager
from .stickers import StickerManager, extract_and_strip_sticker_tag
from .tts import (
    TTSClient,
    build_tts_client,
    extract_and_strip_voice_tag,
    prepare_speech_text,
    user_requested_voice,
)

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 8000
SEEN_MESSAGE_CACHE = 4096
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
    "/状态": "/status",
    "/心情": "/status",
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
    "  /记忆 - 查看所有长期记忆\n"
    "  /记住 <内容> - 手动记住一条信息\n"
    "  /忘记 <编号> - 删除指定记忆\n"
    "  /整理记忆 - 立即总结未归档对话\n"
    "  /清空对话 - 清空短期上下文（未整理的对话仍会进入长期记忆）\n"
    "🌱 心情与自主成长\n"
    "  /状态 - 查看当前心情、精力与内心独白\n"
    "  /成长 - 查看成长特质、学到的梗与反思\n"
    "  /反思 - 立即触发一次深度反思与记忆精简\n"
    "  /人设要求 | /加要求 <内容> | /删要求 <编号> - 查看/增删你要求的人设调整\n"
    "  /删成长 <编号> | /删表达 <编号> - 删除成长条目\n"
    "⏰ 日程提醒\n"
    "  /提醒 <YYYY-MM-DD HH:MM> <内容> - 设定定时提醒\n"
    "  /提醒列表 - 查看待触发的提醒\n"
    "  /删提醒 <编号> - 取消指定提醒\n"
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
    """个人私聊 QQ 机器人：OneBot v11 反向 WebSocket + 记忆 / 知识库 / 识图 / 情绪 / 表情包 / 主动消息。

    所有后台任务都运行在同一个 TaskGroup 中，任何任务抛出异常都会终止整个进程。
    """

    def __init__(self, config_path: str | Path, persona_path: str | Path) -> None:
        self.config_path = Path(config_path)
        self.persona_path = Path(persona_path)
        self.config: AppConfig = load_config(self.config_path)
        self.persona: PersonaConfig = load_persona(self.persona_path)

        self.memory = MemoryStore(self.config.memory.db_path)
        self.llm = LLMClient(self.config.llm, self.config.vision)
        self.embedding = self._build_embedding(self.config)
        self.knowledge = KnowledgeBase(self.memory.conn, self.config.knowledge)
        self.emotion = EmotionStateManager(self.memory.conn, self.config.emotion)
        self.stickers = StickerManager(self.memory.conn, self.config.stickers)
        self.tts = build_tts_client(self.config.tts)
        self.growth = GrowthManager(self.memory.conn, self.config.growth)
        self.proactive = ProactiveScheduler(self.memory, self.config.proactive)

        self._tg: asyncio.TaskGroup | None = None
        # 监听开始后设置；listen_port 为实际监听端口（配置端口为 0 时由系统分配）
        self.started = asyncio.Event()
        self.listen_port: int | None = None
        self._active_ws: ServerConnection | None = None
        self._pending_actions: dict[str, tuple[ServerConnection, asyncio.Future[dict[str, Any]]]] = {}
        self._seen_message_ids: OrderedDict[str, None] = OrderedDict()
        self._pending_msgs: dict[str, list[ParsedMessage]] = {}
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._last_image_url: dict[str, str] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._summary_locks: dict[str, asyncio.Lock] = {}
        self._reflect_locks: dict[str, asyncio.Lock] = {}
        # 热重载替换下来的模型客户端；可能仍有请求在使用，进程退出时统一关闭
        self._retired_clients: list[LLMClient | EmbeddingClient | TTSClient] = []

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

    # -------------------- ProactiveTarget 接口 --------------------

    def is_connected(self) -> bool:
        return self._active_ws is not None

    def owner_ids(self) -> list[int]:
        return list(self.config.onebot.owner_qq)

    # -------------------- OneBot 动作 --------------------

    async def _call_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        """发送 OneBot 动作并等待实现端回应；未连接、超时或返回失败都会抛出异常。"""
        ws = self._active_ws
        if ws is None:
            raise RuntimeError(f"OneBot 未连接，无法执行 {action}")
        echo = uuid.uuid4().hex
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_actions[echo] = (ws, future)
        try:
            await ws.send(json.dumps({"action": action, "params": params, "echo": echo}, ensure_ascii=False))
            async with asyncio.timeout(self.config.onebot.action_timeout_seconds):
                response = await future
        finally:
            # 收到回应时条目已被取走，超时或断开时在这里清理
            self._pending_actions.pop(echo, None)
        if response.get("status") != "ok":
            raise RuntimeError(f"OneBot 动作 {action} 执行失败: {response}")
        return response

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

    async def _send_reply_with_rhythm(self, user_id: int, reply: str, sticker_tag: str | None) -> None:
        chat = self.config.chat
        chunks = split_reply_text(reply, chat.max_reply_chunks) if chat.split_reply else [reply]
        for idx, chunk in enumerate(chunks):
            if idx > 0:
                delay = random.uniform(chat.typing_delay_min, chat.typing_delay_max) + min(len(chunk) * 0.03, 1.0)
                await asyncio.sleep(delay)
            await self.send_private_msg(user_id, chunk)
        await self._send_sticker_if_needed(user_id, sticker_tag)

    async def _deliver_model_reply(
        self,
        user_id: int,
        raw_reply: str,
        *,
        force_voice: bool = False,
        proactive: bool = False,
    ) -> str:
        """剥离状态、表情包与语音标记、更新情绪并发送，发送成功后写入对话记录。"""
        uid = str(user_id)
        now = datetime.now()
        if self.config.emotion.enabled:
            reply = self.emotion.parse_and_apply_reply(uid, raw_reply, now=now)
            current_emotion: str | None = self.emotion.get_state(uid, now=now).emotion_label
        else:
            reply = raw_reply
            current_emotion = None

        reply, sticker_tag = extract_and_strip_sticker_tag(reply)
        reply, wants_voice, voice_emotion = extract_and_strip_voice_tag(reply)
        reply, new_persona_rules = extract_and_strip_persona_tags(reply)
        if not reply:
            raise RuntimeError(f"模型回复去掉状态与功能标记后没有正文 [{uid}]: {raw_reply!r}")

        if self.config.growth.enabled and new_persona_rules:
            for rule in new_persona_rules:
                saved_rule = self.growth.add_persona_rule(uid, rule)
                logger.info("即时记录用户人设要求 [%s]: #%d %s", uid, saved_rule.id, saved_rule.rule)

        if self._should_send_voice(reply, wants_voice, force_voice=force_voice, proactive=proactive):
            assert self.tts is not None
            chosen_emotion = voice_emotion or current_emotion
            audio_bytes = await self.tts.synthesize(reply, emotion=chosen_emotion)
            await self.send_private_record(user_id, base64.b64encode(audio_bytes).decode("ascii"))
            logger.info("发送语音 [%s]: %s (情绪=%s)", uid, reply.replace("\n", " / "), chosen_emotion or "默认")
            if self.config.tts.send_text_alongside:
                await asyncio.sleep(random.uniform(0.3, 0.8))
                await self._send_reply_with_rhythm(user_id, reply, sticker_tag)
            else:
                await self._send_sticker_if_needed(user_id, sticker_tag)
        else:
            await self._send_reply_with_rhythm(user_id, reply, sticker_tag)

        self.memory.add_message(uid, "assistant", reply)
        logger.info("回复私聊 [%s]: %s", uid, reply.replace("\n", " / "))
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
        self, config: AppConfig, embedding: EmbeddingClient | None
    ) -> dict[str, int]:
        """向量来源变化时清空旧向量，并为所有缺少向量的记忆和知识库文本块补算。"""
        signature = embedding_signature(config.embedding, config.llm)
        if self.memory.get_meta(EMBEDDING_SIGNATURE_KEY) != signature:
            with self.memory.conn:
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
                self.memory.set_memory_embeddings([(m.id, pack_embedding(v)) for m, v in zip(missing, vectors)])

        if not config.knowledge.enabled:
            return {"indexed": 0, "skipped": 0, "removed": 0, "chunks": 0}
        return await self.knowledge.sync(embedding)

    # -------------------- 管理命令 --------------------

    async def _handle_command(self, user_id: int, parsed: ParsedMessage) -> None:
        uid = str(user_id)
        cmd, arg = normalize_command(parsed.text)
        reply = await self._run_command(user_id, uid, cmd, arg)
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
                ok, name = self.memory.delete_reminder(uid, target_id), "提醒"
            return f"已删除{name} #{target_id}。" if ok else f"没找到编号为 #{target_id} 的{name}。"

        if cmd == "/status":
            if not self.config.emotion.enabled:
                return "情绪状态机当前未启用。"
            return self.emotion.format_status(uid, self.persona.name, now=datetime.now())

        if cmd == "/memory":
            items = self.memory.list_memories(uid)
            if not items:
                return "目前还没有保存任何长期记忆。"
            lines = [f"当前共有 {len(items)} 条长期记忆："]
            lines.extend(
                f"#{m.id} [{CATEGORY_LABELS[m.category]}·★{m.importance}{'·向量' if m.embedding else ''}] {m.content}"
                for m in items
            )
            return "\n".join(lines)

        if cmd == "/remember":
            if not arg:
                return "用法：/记住 要记住的内容"
            vectors = await self._embed_contents([arg])
            mid = self.memory.add_memory(uid, arg, "other", 4, None if vectors is None else vectors[arg])
            return f"已手动记住（#{mid}）：{arg}"

        if cmd == "/summarize":
            stats = await self.run_memory_summarization(uid, force=True)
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
            rid = self.memory.add_reminder(uid, remind_at, m.group(2).strip())
            return f"已记下提醒（#{rid}）：{remind_at:%Y-%m-%d %H:%M} - {m.group(2).strip()}"

        if cmd == "/reminders":
            items = self.memory.list_pending_reminders(uid)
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
            url = self._last_image_url.get(uid)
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
            timer = self._debounce_tasks.pop(uid, None)
            if timer is not None:
                timer.cancel()
            self._pending_msgs.pop(uid, None)
            async with self._lock(self._chat_locks, uid):
                count = self.memory.reset_context(uid)
            return f"已清空 {count} 条短期对话上下文（未整理的对话仍会进入长期记忆）。"

        return None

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
            target_parts = sub_arg.split(maxsplit=1)
            source = target_parts[0].strip()
            custom_call = target_parts[1].strip() if len(target_parts) > 1 else None
            try:
                applied = apply_pack(
                    source,
                    root_dir,
                    personas_dir=personas_dir,
                    owner_call=custom_call,
                    knowledge_dir=self.config.knowledge.dir,
                    stickers_dir=self.config.stickers.dir,
                    data_dir=data_dir,
                )
            except Exception as exc:
                return f"切换人设包失败：{exc}"

            self.persona = load_persona(self.persona_path)
            kb_stats = (
                await self.knowledge.sync(self.embedding)
                if self.config.knowledge.enabled
                else {"indexed": 0, "removed": 0}
            )
            stk_total = self.stickers.scan_directory()["total"] if self.config.stickers.enabled else 0
            return (
                f"已切换为人设包「{applied.title}」！\n"
                f"- 当前角色：{self.persona.name}（称呼你为：{self.persona.owner_call}）\n"
                f"- 设定知识库：共 {applied.knowledge_count} 篇（本次索引更新 {kb_stats['indexed']} 篇，清理旧文档 {kb_stats['removed']} 篇）\n"
                f"- 当前可用表情包：共 {stk_total} 张\n"
                f"提示：可用 /清空对话 开启新角色全新对话上下文。"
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

    async def _reload(self) -> str:
        new_config = load_config(self.config_path)
        new_persona = load_persona(self.persona_path)
        old = self.config
        if old.onebot.model_dump(exclude={"owner_qq"}) != new_config.onebot.model_dump(exclude={"owner_qq"}) or (
            old.memory.db_path != new_config.memory.db_path
        ):
            return "监听地址、鉴权信息、动作超时或数据库路径发生变化，需要重启程序后生效。"

        new_llm = LLMClient(new_config.llm, new_config.vision)
        new_embedding = self._build_embedding(new_config)
        new_tts = build_tts_client(new_config.tts)
        self.knowledge.update_config(new_config.knowledge)
        kb_stats = await self._sync_embeddings_and_knowledge(new_config, new_embedding)

        self._retired_clients.append(self.llm)
        if self.embedding is not None:
            self._retired_clients.append(self.embedding)
        if self.tts is not None:
            self._retired_clients.append(self.tts)
        self.config = new_config
        self.persona = new_persona
        self.llm = new_llm
        self.embedding = new_embedding
        self.tts = new_tts
        self.emotion.update_config(new_config.emotion)
        self.stickers.update_config(new_config.stickers)
        self.growth.update_config(new_config.growth)
        self.proactive.update_config(new_config.proactive)
        stk_total = self.stickers.scan_directory()["total"] if new_config.stickers.enabled else 0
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
        logger.info("收到私聊 [%s]: %s (图片=%d)", uid, parsed.text, len(parsed.image_urls))
        if len(parsed.text) > MAX_INPUT_CHARS:
            self._spawn(self.send_private_msg(user_id, "这条消息太长了，请分成几条发送。"))
            return
        if parsed.image_urls:
            self._last_image_url[uid] = parsed.image_urls[-1]
            stk = self.config.stickers
            if stk.enabled and stk.auto_steal and parsed.is_sticker_like:
                self._spawn(self._auto_steal_sticker(parsed.image_urls[-1], parsed.text))

        if parsed.text.startswith("/") and not parsed.image_urls:
            self._spawn(self._handle_command(user_id, parsed))
            return
        self._enqueue_chat(user_id, parsed)

    def _enqueue_chat(self, user_id: int, parsed: ParsedMessage) -> None:
        uid = str(user_id)
        self._pending_msgs.setdefault(uid, []).append(parsed)
        old_timer = self._debounce_tasks.get(uid)
        if old_timer is not None:
            old_timer.cancel()
        self._debounce_tasks[uid] = self._spawn(self._debounced_reply(user_id))

    async def _auto_steal_sticker(self, url: str, context_text: str = "") -> None:
        image = await download_image(url, self.config.vision.max_image_mb)
        if self.config.vision.enabled:
            tags = await self.llm.tag_sticker(to_vision_data_url(image), context_text)
        else:
            tags = ["日常"]
        item = self.stickers.save_sticker_from_bytes(image.data, tags)
        logger.info("自动收藏表情包: %s (标签=%s)", item.filename, " / ".join(item.tags))

    async def _debounced_reply(self, user_id: int) -> None:
        uid = str(user_id)
        # 等待期间收到新消息会取消本任务，由新任务合并全部消息
        await asyncio.sleep(self.config.chat.debounce_seconds)
        if self._debounce_tasks.pop(uid) is not asyncio.current_task():
            raise RuntimeError(f"防抖任务状态错乱 [{uid}]")
        buffered = self._pending_msgs.pop(uid)

        combined_text = "\n".join(item.text for item in buffered if item.text).strip()
        image_urls = [url for item in buffered for url in item.image_urls]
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
        )

    async def _generate_and_send_reply(self, user_id: int, user_text: str, image_urls: list[str]) -> None:
        uid = str(user_id)
        now = datetime.now()
        last_time = self.memory.get_last_message_time(uid)
        stored_text, image_data_urls = await self._prepare_user_text(user_text, image_urls)
        self.memory.add_message(uid, "user", stored_text)

        opt = self.config.optimization
        skip_rag = opt.short_message_skip_rag and not image_urls and should_skip_rag(stored_text)
        query_vec = None if (self.embedding is None or skip_rag) else await self.embedding.embed_text(stored_text)

        if opt.enable_prompt_cache_layout:
            memories = self.memory.get_tiered_memories(
                uid,
                query=stored_text,
                core_limit=opt.core_memory_limit,
                recalled_limit=0 if skip_rag else opt.recalled_memory_limit,
                query_embedding=query_vec,
            )
        else:
            memories = self.memory.get_relevant_memories(
                uid, stored_text, self.config.memory.prompt_memory_limit, query_vec
            )

        kb = self.config.knowledge
        kb_chunks = (
            self.knowledge.search(stored_text, query_vec, top_k=kb.top_k, min_score=kb.min_score)
            if kb.enabled and not skip_rag
            else []
        )
        dynamic_ctx = build_dynamic_turn_context(
            memories=memories,
            kb_chunks=kb_chunks,
            emotion_state=self.emotion.get_state(uid, now=now) if self.config.emotion.enabled else None,
            last_msg_time=last_time,
            now=now,
        )
        history = self.memory.get_recent_session_messages(
            uid, limit=self.config.memory.short_term_limit, session_gap_hours=opt.session_gap_hours
        )
        messages = build_chat_messages(
            static_system=self._static_prompt(uid),
            dynamic_ctx=dynamic_ctx,
            history=history,
            image_data_urls=image_data_urls,
            cache_layout=opt.enable_prompt_cache_layout,
        )

        raw_reply = await self.llm.chat(messages)
        await self._deliver_model_reply(user_id, raw_reply, force_voice=user_requested_voice(user_text))
        self._schedule_background_jobs(uid)

    def _schedule_background_jobs(self, uid: str) -> None:
        threshold = self.config.memory.summarize_every_n_messages
        if (
            not self._lock(self._summary_locks, uid).locked()
            and self.memory.count_unsummarized_messages(uid) >= threshold
        ):
            self._spawn(self.run_memory_summarization(uid, force=False))

        growth = self.config.growth
        if growth.enabled and not self._lock(self._reflect_locks, uid).locked():
            since = self.memory.count_messages_after_id(uid, self.growth.get_last_reflected_message_id(uid))
            if since >= growth.reflect_every_n_messages:
                self._spawn(self.run_reflection(uid, force=False))

    # -------------------- 主动消息 --------------------

    async def _proactive_memories(self, uid: str, query: str) -> list[MemoryItem]:
        query_vec = None if self.embedding is None else await self.embedding.embed_text(query)
        opt = self.config.optimization
        return self.memory.get_relevant_memories(
            uid, query, opt.core_memory_limit + opt.recalled_memory_limit, query_vec
        )

    async def _generate_proactive(self, user_id: int, reminder_content: str | None) -> str:
        uid = str(user_id)
        now = datetime.now()
        dynamic_ctx = build_dynamic_turn_context(
            memories=await self._proactive_memories(uid, reminder_content or "日常问候 近况"),
            kb_chunks=[],
            emotion_state=self.emotion.get_state(uid, now=now) if self.config.emotion.enabled else None,
            last_msg_time=self.memory.get_last_message_time(uid),
            now=now,
        )
        messages = build_proactive_messages(self._static_prompt(uid), dynamic_ctx, reminder_content)
        return await self.llm.chat(messages)

    async def send_reminder(self, user_id: int, content: str) -> None:
        async with self._lock(self._chat_locks, str(user_id)):
            raw_reply = await self._generate_proactive(user_id, content)
            logger.info("发送日程提醒 [%s]: %s", user_id, content)
            await self._deliver_model_reply(user_id, raw_reply, proactive=True)

    async def send_missed_reminders(self, user_id: int, items: list[ReminderItem]) -> None:
        lines = ["我刚才不在线，错过了这些提醒："]
        lines.extend(f"- [{r.remind_at:%m-%d %H:%M}] {r.content}" for r in items)
        text = "\n".join(lines)
        async with self._lock(self._chat_locks, str(user_id)):
            await self.send_private_msg(user_id, text)
            self.memory.add_message(str(user_id), "assistant", text)

    async def send_greeting(self, user_id: int) -> bool:
        async with self._lock(self._chat_locks, str(user_id)):
            raw_reply = await self._generate_proactive(user_id, None)
            if raw_reply.strip().upper().startswith("SKIP"):
                logger.info("模型决定本次不主动打扰 [%s]", user_id)
                return False
            await self._deliver_model_reply(user_id, raw_reply, proactive=True)
            return True

    async def _proactive_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.proactive.check_interval_seconds)
            await self.proactive.tick_once(datetime.now(), self)

    # -------------------- 后台记忆整理与反思 --------------------

    async def run_memory_summarization(self, user_id: str, force: bool) -> dict[str, int] | None:
        async with self._lock(self._summary_locks, user_id):
            batch = self.memory.get_unsummarized_messages(user_id, limit=self.config.memory.summary_batch_limit)
            if not batch or (not force and len(batch) < self.config.memory.summarize_every_n_messages):
                return None

            conv_query = "\n".join(m.content for m in batch)
            conv_vec = None if self.embedding is None else await self.embedding.embed_text(conv_query[:2000])
            existing = self.memory.get_relevant_memories(
                user_id, conv_query, self.config.optimization.summarize_compare_top_k, conv_vec
            )
            ops = await self.llm.extract_memories(
                build_memory_extraction_messages(existing, batch, self.persona.name, datetime.now())
            )
            vectors = await self._embed_contents([a.content for a in ops.add] + [u.content for u in ops.update])
            with self.memory.conn:
                stats = self.memory.apply_memory_ops(user_id, ops, vectors)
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
            last_ref_id = self.growth.get_last_reflected_message_id(user_id)
            recent = self.memory.get_messages_after_id(user_id, after_id=last_ref_id, limit=80)
            if not recent or (not force and len(recent) < self.config.growth.reflect_every_n_messages):
                return None

            prompt = build_reflection_messages(
                persona=self.persona,
                current_traits=self.growth.list_traits(user_id),
                current_expressions=self.growth.list_expressions(user_id),
                current_memories=self.memory.list_memories(user_id)[:40],
                recent_messages=recent,
            )
            result = await self.llm.run_reflection(prompt, self.config.growth.reflection_model)
            mem_ops = MemoryOps(add=result.memory_add, update=[], delete=result.memory_delete, reminders=[])
            vectors = await self._embed_contents([a.content for a in result.memory_add])
            with self.memory.conn:
                m_stats = self.memory.apply_memory_ops(user_id, mem_ops, vectors)
                g_stats = self.growth.apply_reflection(user_id, result, recent[-1].id)
            combined = {**g_stats, "added": m_stats["added"], "deleted": m_stats["deleted"]}
            logger.info("深度反思完成 [%s]: %s", user_id, combined)
            return combined

    # -------------------- WebSocket 服务 --------------------

    def _authorized(self, request: Request) -> bool:
        expected = self.config.onebot.access_token
        if not expected:
            return True
        auth_header = request.headers.get("Authorization", "")
        supplied = auth_header.removeprefix("Bearer ").strip()
        if not supplied:
            supplied = (parse_qs(urlparse(request.path).query).get("access_token") or [""])[0]
        return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        if urlparse(request.path).path != self.config.onebot.path:
            logger.warning("拒绝未知路径的连接: %s", urlparse(request.path).path)
            return connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")
        if not self._authorized(request):
            logger.warning("OneBot 连接鉴权失败: %s", connection.remote_address)
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        return None

    def _handle_frame(self, ws: ServerConnection, raw: str | bytes) -> None:
        if isinstance(raw, bytes):
            raise TypeError("OneBot 发来了二进制帧，本程序只支持 JSON 文本帧")
        event = json.loads(raw)

        if "post_type" not in event:
            # 动作回应
            conn, future = self._pending_actions.pop(event["echo"])
            if conn is not ws:
                raise RuntimeError("动作回应来自另一条连接")
            future.set_result(event)
            return

        if event["post_type"] != "message" or event["message_type"] != "private":
            return
        message_id = str(event["message_id"])
        if message_id in self._seen_message_ids:
            return
        self._seen_message_ids[message_id] = None
        if len(self._seen_message_ids) > SEEN_MESSAGE_CACHE:
            self._seen_message_ids.popitem(last=False)
        self._on_private_message(int(event["user_id"]), parse_onebot_message(event["message"]))

    async def _connection_loop(self, ws: ServerConnection) -> None:
        old_ws = self._active_ws
        self._active_ws = ws
        if old_ws is not None:
            await old_ws.close(code=1012, reason="Replaced by a newer connection")
        logger.info("OneBot 客户端已连接: %s", ws.remote_address)
        try:
            async for raw in ws:
                self._handle_frame(ws, raw)
        except ConnectionClosedError as exc:
            logger.warning("OneBot 连接异常断开: %s", exc)
        finally:
            if self._active_ws is ws:
                self._active_ws = None
            for conn, future in self._pending_actions.values():
                if conn is ws and not future.done():
                    future.set_exception(ConnectionError("OneBot 连接在动作回应前断开"))
        logger.info("OneBot 客户端连接已结束: %s", ws.remote_address)

    async def _ws_handler(self, ws: ServerConnection) -> None:
        # 连接处理放进 TaskGroup，任何异常都会终止整个进程
        await self._spawn(self._connection_loop(ws))

    async def serve_forever(self) -> None:
        kb_stats = await self._sync_embeddings_and_knowledge(self.config, self.embedding)
        logger.info("知识库已就绪: %s", kb_stats)
        if self.config.stickers.enabled:
            logger.info("表情包库已就绪: 共 %d 张", self.stickers.scan_directory()["total"])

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
        try:
            async with asyncio.TaskGroup() as tg:
                self._tg = tg
                tg.create_task(self._proactive_loop())
                async with serve(self._ws_handler, onebot.host, onebot.port, process_request=self._process_request) as server:
                    self.listen_port = int(next(iter(server.sockets)).getsockname()[1])
                    logger.info(
                        "OneBot v11 反向 WebSocket 服务已启动: ws://%s:%d%s", onebot.host, self.listen_port, onebot.path
                    )
                    self.started.set()
                    await server.serve_forever()
        finally:
            self._tg = None
            await self.llm.close()
            if self.embedding is not None:
                await self.embedding.close()
            if self.tts is not None:
                await self.tts.close()
            for client in self._retired_clients:
                await client.close()

    def close(self) -> None:
        self.memory.close()

