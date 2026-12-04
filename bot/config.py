from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OneBotConfig(_Section):
    host: str = "127.0.0.1"
    # 0 表示由系统分配空闲端口
    port: int = Field(default=8080, ge=0, le=65535)
    path: str = Field(default="/onebot/v11/ws", pattern=r"^/")
    access_token: str = ""
    owner_qq: list[int] = Field(min_length=1)
    # 等待 OneBot 实现回应动作（发送消息等）的超时时间
    action_timeout_seconds: float = Field(default=15.0, gt=0)

    @model_validator(mode="after")
    def _require_token_for_remote(self) -> OneBotConfig:
        if not self.access_token and self.host not in LOCAL_HOSTS:
            raise ValueError("onebot.host 不是本机地址时必须设置 onebot.access_token")
        return self


class LLMConfig(_Section):
    api_key: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    temperature: float = Field(default=0.85, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    # 后台提取长期记忆所用的模型，留空则复用 model
    memory_model: str = ""
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    # 后台记忆整理与反思要求模型输出 JSON 的方式：
    # json_schema 由接口按字段定义强制约束输出（OpenAI、Ollama 等支持）；
    # json_object 只保证输出是合法 JSON（DeepSeek 等只支持这种）
    json_mode: Literal["json_schema", "json_object"] = "json_schema"

    @property
    def effective_memory_model(self) -> str:
        return self.memory_model or self.model


class EmbeddingConfig(_Section):
    enabled: bool = False
    # openai：调用 OpenAI 兼容的 /embeddings 接口；local：在进程内用 ONNX 模型推理
    provider: Literal["openai", "local"] = "openai"
    # provider 为 openai 时使用；api_key 与 base_url 留空时复用 llm 的配置
    api_key: str = ""
    base_url: str = ""
    model: str = Field(default="text-embedding-3-small", min_length=1)
    # provider 为 local 时存放 model.onnx 与 tokenizer.json 的目录
    model_dir: Path = Path("models/bge-m3-onnx")
    # 单条文本最多切多少个 token
    max_length: int = Field(default=512, ge=8)
    batch_size: int = Field(default=32, ge=1)


class VisionConfig(_Section):
    enabled: bool = False
    # direct：主模型原生识图；caption：先用视觉模型把图片转成文字描述
    mode: Literal["direct", "caption"] = "caption"
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    max_images: int = Field(default=3, ge=1, le=10)
    max_image_mb: float = Field(default=5.0, ge=0.5, le=20.0)

    @model_validator(mode="after")
    def _require_caption_model(self) -> VisionConfig:
        if self.enabled and self.mode == "caption" and not self.model:
            raise ValueError("vision.mode 为 caption 时必须填写 vision.model")
        return self


class KnowledgeConfig(_Section):
    enabled: bool = True
    dir: Path = Path("knowledge")
    chunk_size: int = Field(default=500, ge=100)
    chunk_overlap: int = Field(default=80, ge=0)
    top_k: int = Field(default=3, ge=1, le=50)
    min_score: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_overlap(self) -> KnowledgeConfig:
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError("knowledge.chunk_overlap 不能超过 chunk_size 的一半")
        return self


class EmotionConfig(_Section):
    enabled: bool = True
    sleep_start_hour: int = Field(default=23, ge=0, le=23)
    sleep_end_hour: int = Field(default=7, ge=0, le=23)


class StickerConfig(_Section):
    enabled: bool = True
    dir: Path = Path("stickers")
    send_probability: float = Field(default=0.35, ge=0.0, le=1.0)
    auto_steal: bool = False


class TTSReference(_Section):
    # 按情绪切换参考音频/音色，留空字段回退到顶层 tts 配置
    ref_audio_path: str = ""
    prompt_text: str = ""
    prompt_lang: str = ""
    reference_id: str = ""
    voice: str = ""


class TTSConfig(_Section):
    enabled: bool = False
    # TTS 服务协议：
    # deepseek：DeepSeek 官方 TTS（POST /v1/tools/tts，api_key 留空自动复用 llm.api_key）
    # gpt_sovits：GPT-SoVITS api_v2.py (POST /tts)
    # fish_speech：Fish-Speech / OpenAudio-S1-mini (POST /v1/tts)
    # openai：OpenAI 兼容 /audio/speech（硅基流动 CosyVoice2 / IndexTTS 等兼容服务）
    provider: Literal["deepseek", "gpt_sovits", "fish_speech", "openai"] = "gpt_sovits"
    base_url: str = Field(default="http://127.0.0.1:9880", min_length=1)
    api_key: str = ""
    timeout_seconds: float = Field(default=60.0, gt=0)
    # 拟人化主动语音触发：日常聊天与主动消息的发送概率
    send_probability: float = Field(default=0.65, ge=0.0, le=1.0)
    proactive_probability: float = Field(default=0.8, ge=0.0, le=1.0)
    # 超过该字数时不转语音（用户明确要求发语音时放宽为 2 倍）
    max_chars: int = Field(default=120, ge=10, le=500)
    # 发送语音后是否顺带发文字版本
    send_text_alongside: bool = False
    speed: float = Field(default=1.0, gt=0.2, le=2.5)
    media_type: Literal["wav", "mp3", "ogg"] = "wav"
    # GPT-SoVITS 专用参数（也可用于 Fish-Speech 本地参考音频）
    ref_audio_path: str = ""
    prompt_text: str = ""
    prompt_lang: str = "zh"
    text_lang: str = "zh"
    # Fish-Speech 专用音色 ID
    reference_id: str = ""
    # OpenAI 兼容接口参数（CosyVoice2 / IndexTTS 等）
    model: str = "cosyvoice2"
    voice: str = "default"
    # 可选：供 deploy.py run 自动拉起本地 TTS 服务的启动命令与工作目录
    launch_cmd: str = ""
    launch_cwd: str = ""
    # 按情绪词切换参考音频/音色（如 {"开心": {...}, "慵懒": {...}}）
    emotion_refs: dict[str, TTSReference] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_provider_fields(self) -> TTSConfig:
        if self.enabled and self.provider == "gpt_sovits" and not self.ref_audio_path:
            raise ValueError("tts.provider 为 gpt_sovits 时必须填写 tts.ref_audio_path")
        return self


class ProactiveConfig(_Section):
    enabled: bool = True
    greetings_enabled: bool = True
    check_interval_seconds: int = Field(default=60, ge=10)
    quiet_hours_start: int = Field(default=23, ge=0, le=23)
    quiet_hours_end: int = Field(default=8, ge=0, le=23)
    min_idle_hours: float = Field(default=12.0, ge=0.0)
    max_daily_proactive: int = Field(default=2, ge=0)
    # 模型判断本次不适合打扰（回复 SKIP）后，间隔多久才再次询问模型
    skip_cooldown_minutes: float = Field(default=120.0, ge=0.0)
    # 提醒超过约定时间多久仍未送达（例如机器人离线）就视为错过，改为一次性列出错过的提醒
    reminder_grace_minutes: float = Field(default=60.0, gt=0.0)


class ChatConfig(_Section):
    debounce_seconds: float = Field(default=2.5, ge=0.0)
    split_reply: bool = True
    typing_delay_min: float = Field(default=0.5, ge=0.0)
    typing_delay_max: float = Field(default=1.4, ge=0.0)
    max_reply_chunks: int = Field(default=4, ge=1)

    @model_validator(mode="after")
    def _check_delay_order(self) -> ChatConfig:
        if self.typing_delay_min > self.typing_delay_max:
            raise ValueError("chat.typing_delay_min 不能大于 typing_delay_max")
        return self


class MemoryConfig(_Section):
    db_path: Path = Path("data/bot.db")
    persona_scope: Literal["shared", "isolated"] = "shared"
    short_term_limit: int = Field(default=24, ge=1)
    summarize_every_n_messages: int = Field(default=10, ge=1)
    # 关闭前缀缓存布局时，每轮注入 Prompt 的长期记忆条数
    prompt_memory_limit: int = Field(default=25, ge=1)
    summary_batch_limit: int = Field(default=50, ge=1)
    message_retention_limit: int = Field(default=2000, ge=1)

    @model_validator(mode="after")
    def _check_retention(self) -> MemoryConfig:
        if self.message_retention_limit < self.short_term_limit:
            raise ValueError("memory.message_retention_limit 不能小于 short_term_limit")
        return self


class OptimizationConfig(_Section):
    enable_prompt_cache_layout: bool = True
    short_message_skip_rag: bool = True
    session_gap_hours: float = Field(default=4.0, ge=0.0)
    summarize_compare_top_k: int = Field(default=15, ge=0)
    core_memory_limit: int = Field(default=6, ge=0)
    recalled_memory_limit: int = Field(default=6, ge=0)
    enable_context_budget: bool = True
    context_budget_tokens: int = Field(default=6000, ge=256)
    context_extended_budget_tokens: int = Field(default=10000, ge=256)
    context_protected_turns: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _check_context_budget(self) -> OptimizationConfig:
        if self.context_extended_budget_tokens < self.context_budget_tokens:
            raise ValueError("optimization.context_extended_budget_tokens 不能小于 context_budget_tokens")
        return self


class GrowthConfig(_Section):
    enabled: bool = True
    reflect_every_n_messages: int = Field(default=30, ge=1)
    max_traits: int = Field(default=6, ge=0)
    max_expressions: int = Field(default=10, ge=0)
    # 用户明确提出的人设/互动要求上限（高优先级，实时生效）
    max_persona_rules: int = Field(default=15, ge=0)
    # 反思所用模型，留空复用主模型
    reflection_model: str = ""


class AppConfig(_Section):
    onebot: OneBotConfig
    llm: LLMConfig
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    emotion: EmotionConfig = Field(default_factory=EmotionConfig)
    stickers: StickerConfig = Field(default_factory=StickerConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    proactive: ProactiveConfig = Field(default_factory=ProactiveConfig)
    chat: ChatConfig = Field(default_factory=ChatConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    growth: GrowthConfig = Field(default_factory=GrowthConfig)


class PersonaExample(_Section):
    user: str = Field(min_length=1)
    assistant: str = Field(min_length=1)


class PersonaConfig(_Section):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    owner_call: str = "你"
    identity: str = ""
    personality: list[str] = Field(default_factory=list)
    speaking_style: list[str] = Field(default_factory=list)
    taboos: list[str] = Field(default_factory=list)
    examples: list[PersonaExample] = Field(default_factory=list)


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是键值对: {path}")
    return data


def _resolve(base: Path, value: Path) -> Path:
    return value if value.is_absolute() else (base / value).resolve()


def load_config(path: str | Path) -> AppConfig:
    """读取并校验配置；相对路径一律以配置文件所在目录为基准。"""
    path = Path(path).resolve()
    config = AppConfig.model_validate(_read_yaml(path))
    base = path.parent
    config.memory.db_path = _resolve(base, config.memory.db_path)
    config.knowledge.dir = _resolve(base, config.knowledge.dir)
    config.stickers.dir = _resolve(base, config.stickers.dir)
    config.embedding.model_dir = _resolve(base, config.embedding.model_dir)
    return config


def load_persona(path: str | Path) -> PersonaConfig:
    return PersonaConfig.model_validate(_read_yaml(Path(path)))
