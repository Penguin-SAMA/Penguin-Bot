from __future__ import annotations

import asyncio
import base64
import json
import re
import struct
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import LOCAL_HOSTS, TTSConfig, TTSReference

VOICE_TAG_RE = re.compile(r"\[voice(?:\s*[:：]\s*([^\]]+))?\]", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_BRACKET_ACTION_RE = re.compile(r"[（(][^）)\n]{1,16}[）)]|(?<!\*)\*[^*\n]{1,16}\*(?!\*)")
_MARKDOWN_RE = re.compile(r"[`*_~#>]+")
# 过滤常见 Emoji，避免部分本地 TTS 模型把表情符号读乱或停顿异常
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
)
_VOICE_REQUEST_RE = re.compile(
    r"(发个?条?语音|语音回复|用语音|语音说|说给我听|念给我听|想听你(说话|的声音)|给我发语音)"
)
_VOICE_REJECT_RE = re.compile(r"(别发语音|不要发语音|不用语音|别用语音|发文字)")
_LINE_END_PUNCT = frozenset("。！？!?…，,；;~～")


def extract_and_strip_voice_tag(reply: str) -> tuple[str, bool, str | None]:
    """提取模型回复中的 [voice] / [voice:情绪词] 标记并从正文中剥离。"""
    match = VOICE_TAG_RE.search(reply)
    if match is None:
        return reply, False, None
    emotion_hint = match.group(1).strip() if match.group(1) else None
    cleaned = VOICE_TAG_RE.sub("", reply).strip()
    return cleaned, True, emotion_hint or None


def user_requested_voice(user_text: str) -> bool:
    """判断用户是否明确要求用语音回复。"""
    if not user_text or _VOICE_REJECT_RE.search(user_text):
        return False
    return _VOICE_REQUEST_RE.search(user_text) is not None


def _fix_streaming_wav_header(data: bytes) -> bytes:
    """修复流式 WAV 头部中的 0xFFFFFFFF / 0 占位长度，避免转码器（FFmpeg/SILK）判定文件损坏。"""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    riff_size = struct.unpack("<I", data[4:8])[0]
    data_pos = data.find(b"data", 12)
    if data_pos == -1 or data_pos + 8 > len(data):
        return data
    data_size = struct.unpack("<I", data[data_pos + 4 : data_pos + 8])[0]
    if riff_size not in (0, 0xFFFFFFFF) and data_size not in (0, 0xFFFFFFFF):
        return data
    buf = bytearray(data)
    buf[4:8] = struct.pack("<I", len(data) - 8)
    buf[data_pos + 4 : data_pos + 8] = struct.pack("<I", len(data) - (data_pos + 8))
    return bytes(buf)


def prepare_speech_text(text: str) -> str:
    """把聊天文本整理为适合语音合成的自然口语文本。"""
    cleaned = _URL_RE.sub("", text)
    cleaned = _BRACKET_ACTION_RE.sub("", cleaned)
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub("", cleaned)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    parts: list[str] = []
    for idx, line in enumerate(lines):
        if idx < len(lines) - 1 and line[-1] not in _LINE_END_PUNCT:
            parts.append(line + "。")
        else:
            parts.append(line)
    return "".join(parts).strip()


class TTSClient:
    """TTS 客户端：支持 DeepSeek 官方 TTS、GPT-SoVITS、Fish-Speech 与 OpenAI 兼容语音接口。"""

    def __init__(self, config: TTSConfig, fallback_api_key: str = "") -> None:
        self.config = config
        self._fallback_api_key = fallback_api_key

    async def close(self) -> None:
        return None

    def _resolve_reference(self, emotion: str | None) -> TTSReference | None:
        if not emotion or not self.config.emotion_refs:
            return None
        target = emotion.strip().lower()
        for key, ref in self.config.emotion_refs.items():
            if key.strip().lower() == target:
                return ref
        for key, ref in self.config.emotion_refs.items():
            k = key.strip().lower()
            if k and (k in target or target in k):
                return ref
        return None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self.config.api_key or (self._fallback_api_key if self.config.provider == "deepseek" else "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def synthesize(self, text: str, emotion: str | None = None) -> bytes:
        """合成语音并返回音频二进制数据；服务不可用或返回异常内容时直接抛错。"""
        speech_text = prepare_speech_text(text)
        if not speech_text:
            raise ValueError("清洗后的语音文本为空，无法合成语音")

        ref = self._resolve_reference(emotion)
        provider = self.config.provider
        if provider == "deepseek":
            return await self._synthesize_deepseek(speech_text, ref)
        if provider == "gpt_sovits":
            return await self._synthesize_gpt_sovits(speech_text, ref)
        if provider == "fish_speech":
            return await self._synthesize_fish_speech(speech_text, ref)
        return await self._synthesize_openai(speech_text, ref)

    def _post_audio_sync(self, url: str, payload: dict[str, Any]) -> bytes:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
        host = (urlparse(url).hostname or "").lower()
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in LOCAL_HOSTS
            else urllib.request.build_opener()
        )
        try:
            with opener.open(req, timeout=self.config.timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                content_type = (resp.headers.get("Content-Type") or "").lower()
                data = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300].strip()
            raise RuntimeError(f"TTS 服务返回错误 HTTP {exc.code} ({url}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接本地 TTS 服务 ({url}): {exc.reason}") from exc

        if status != 200:
            raise RuntimeError(f"TTS 服务返回错误 HTTP {status} ({url})")
        if "application/json" in content_type or "text/" in content_type:
            preview = data.decode("utf-8", errors="replace")[:300].strip()
            raise RuntimeError(f"TTS 服务未返回音频数据 ({content_type}): {preview}")
        if not data:
            raise RuntimeError(f"TTS 服务返回空音频 ({url})")
        return _fix_streaming_wav_header(data)

    async def _post_audio(self, url: str, payload: dict[str, Any]) -> bytes:
        return await asyncio.to_thread(self._post_audio_sync, url, payload)

    async def _synthesize_deepseek(self, text: str, ref: TTSReference | None) -> bytes:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/tools/tts"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/tools/tts"
        else:
            url = f"{base}/v1/tools/tts"
        voice_id = (ref.voice if ref and ref.voice else self.config.voice).strip().lower()
        if voice_id not in ("stella", "tide"):
            voice_id = "stella"
        payload: dict[str, Any] = {
            "text": text,
            "voice_id": voice_id,
            "format": "wav",
            "filter_markdown": True,
        }
        return await self._post_audio(url, payload)

    async def _synthesize_gpt_sovits(self, text: str, ref: TTSReference | None) -> bytes:
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/tts") else f"{base}/tts"
        ref_audio = (ref.ref_audio_path if ref and ref.ref_audio_path else self.config.ref_audio_path).strip()
        prompt_text = ref.prompt_text if ref and ref.prompt_text else self.config.prompt_text
        prompt_lang = ref.prompt_lang if ref and ref.prompt_lang else self.config.prompt_lang
        payload: dict[str, Any] = {
            "text": text,
            "text_lang": self.config.text_lang,
            "ref_audio_path": ref_audio,
            "prompt_text": prompt_text,
            "prompt_lang": prompt_lang,
            "media_type": self.config.media_type,
            "speed_factor": self.config.speed,
            "streaming_mode": False,
        }
        return await self._post_audio(url, payload)

    async def _synthesize_fish_speech(self, text: str, ref: TTSReference | None) -> bytes:
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/tts") else f"{base}/v1/tts"
        reference_id = (ref.reference_id if ref and ref.reference_id else self.config.reference_id).strip()
        ref_audio = (ref.ref_audio_path if ref and ref.ref_audio_path else self.config.ref_audio_path).strip()
        prompt_text = ref.prompt_text if ref and ref.prompt_text else self.config.prompt_text

        payload: dict[str, Any] = {
            "text": text,
            "format": self.config.media_type,
            "streaming": False,
        }
        if reference_id:
            payload["reference_id"] = reference_id
        elif ref_audio:
            audio_path = Path(ref_audio)
            if not audio_path.is_file():
                raise FileNotFoundError(f"Fish-Speech 参考音频文件不存在: {audio_path}")
            payload["references"] = [
                {
                    "audio": base64.b64encode(audio_path.read_bytes()).decode("ascii"),
                    "text": prompt_text,
                }
            ]
        return await self._post_audio(url, payload)

    async def _synthesize_openai(self, text: str, ref: TTSReference | None) -> bytes:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/audio/speech"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/audio/speech"
        else:
            url = f"{base}/v1/audio/speech"
        voice = (ref.voice if ref and ref.voice else self.config.voice).strip()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": text,
            "voice": voice,
            "response_format": self.config.media_type,
            "speed": self.config.speed,
        }
        return await self._post_audio(url, payload)


def build_tts_client(config: TTSConfig, fallback_api_key: str = "") -> TTSClient | None:
    if not config.enabled:
        return None
    return TTSClient(config, fallback_api_key=fallback_api_key)
