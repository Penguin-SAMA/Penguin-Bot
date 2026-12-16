from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CLOCK_RE = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_RANGE_RE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s*\.\.\s*(\d{4}-\d{2}-\d{2})\s*$")


def parse_clock(value: str) -> int:
    """把 HH:MM 解析成从午夜开始的分钟数。"""
    match = _CLOCK_RE.match(value)
    if match is None:
        raise ValueError("时间必须使用 HH:MM 格式")
    return int(match.group(1)) * 60 + int(match.group(2))


def _parse_date(value: str) -> date:
    if _DATE_RE.match(value) is None:
        raise ValueError("日期必须使用 YYYY-MM-DD 格式")
    return date.fromisoformat(value)


def expand_date_specs(specs: list[str]) -> set[str]:
    """展开 'YYYY-MM-DD' 与 'YYYY-MM-DD..YYYY-MM-DD' 两种写法。"""
    result: set[str] = set()
    for spec in specs:
        raw = spec.strip()
        if not raw:
            continue
        match = _DATE_RANGE_RE.match(raw)
        if match is None:
            result.add(_parse_date(raw).isoformat())
            continue
        start, end = _parse_date(match.group(1)), _parse_date(match.group(2))
        if end < start:
            raise ValueError(f"日期区间结束早于开始：{raw}")
        if (end - start).days > 60:
            raise ValueError(f"日期区间过长（最多 60 天）：{raw}")
        cursor = start
        while cursor <= end:
            result.add(cursor.isoformat())
            cursor += timedelta(days=1)
    return result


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
    # 「沉默」按用户消息还是任意消息计时；用户消息更接近真人「想你了」的节奏
    idle_reference: Literal["user", "any"] = "user"
    min_idle_hours: float = Field(default=0.5, ge=0.0)
    # 兼容旧配置，已取消每日上限。
    max_daily_proactive: int | None = Field(default=None, exclude=True)
    min_greeting_interval_minutes: float = Field(default=120, ge=0)
    fallback_idle_hours: float = Field(default=8, gt=0)
    failure_retry_minutes: float = Field(default=5, gt=0)
    # 模型判断本次不适合打扰（回复 SKIP）后，间隔多久才再次询问模型
    skip_cooldown_minutes: float = Field(default=30.0, ge=0.0)
    # 提醒超过约定时间多久仍未送达（例如机器人离线）就视为错过，改为一次性列出错过的提醒
    reminder_grace_minutes: float = Field(default=60.0, gt=0.0)


class ChatConfig(_Section):
    debounce_seconds: float = Field(default=2.5, ge=0.0)
    split_reply: bool = True
    typing_delay_min: float = Field(default=0.5, ge=0.0)
    typing_delay_max: float = Field(default=1.4, ge=0.0)
    max_reply_chunks: int = Field(default=4, ge=1)
    # 即使模型写了多行，也有概率合并成一条发送，避免固定拆成 3~4 条
    merge_chunks_probability: float = Field(default=0.7, ge=0.0, le=1.0)
    # 每轮回复风格采样权重：one=一句话 / two=短两句 / burst=自然分条 / tiny=几个字
    reply_style_weights: dict[str, float] = Field(
        default_factory=lambda: {"one": 0.55, "two": 0.30, "burst": 0.10, "tiny": 0.05}
    )

    @model_validator(mode="after")
    def _check_delay_order(self) -> ChatConfig:
        if self.typing_delay_min > self.typing_delay_max:
            raise ValueError("chat.typing_delay_min 不能大于 typing_delay_max")
        return self

    @field_validator("reply_style_weights")
    @classmethod
    def _check_style_weights(cls, value: dict[str, float]) -> dict[str, float]:
        allowed = {"one", "two", "burst", "tiny"}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"chat.reply_style_weights 含未知风格：{sorted(unknown)}")
        if any(weight < 0 for weight in value.values()):
            raise ValueError("chat.reply_style_weights 不能为负数")
        if sum(value.values()) <= 0:
            raise ValueError("chat.reply_style_weights 至少要有一种风格权重大于 0")
        return value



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


class LifeConfig(_Section):
    enabled: bool = False
    check_interval_seconds: int = Field(default=60, ge=10)
    # 凌晨几点换日；熬夜到 2 点仍算前一天
    day_rollover_hour: int = Field(default=4, ge=0, le=12)
    # 起床前多久开始生成当天计划
    plan_lead_minutes: int = Field(default=15, ge=0, le=120)
    # 入睡后多久补当天总结
    summary_delay_minutes: int = Field(default=30, ge=0, le=240)
    max_plan_items: int = Field(default=8, ge=1, le=16)
    # 空闲时每次检查触发「找点事做」的概率
    impulse_chance_per_tick: float = Field(default=0.02, ge=0.0, le=1.0)
    # 每次检查触发主动消息的概率（仅在满足空闲/沉默条件时）
    proactive_chance_per_check: float = Field(default=0.05, ge=0.0, le=1.0)
    recent_summary_days: int = Field(default=7, ge=0, le=30)
    retention_days: int = Field(default=90, ge=7, le=3650)
    plan_model: str = ""
    summary_model: str = ""
    # 多主人时用哪个 QQ 的聊天做总结；0 表示使用 owner_qq 第一个
    primary_owner: int = Field(default=0, ge=0)
    respond_while_asleep: Literal["groggy", "normal"] = "groggy"
    # 深度睡眠：角色睡着且时间落在区间内时不回复私聊（消息照常记下，命令仍可用）
    deep_sleep_enabled: bool = False
    deep_sleep_start: str = "01:00"
    deep_sleep_end: str = "06:00"

    @field_validator("deep_sleep_start", "deep_sleep_end")
    @classmethod
    def _check_deep_sleep_clock(cls, value: str) -> str:
        parse_clock(value)
        return value

    @model_validator(mode="after")
    def _check_deep_sleep_window(self) -> LifeConfig:
        if parse_clock(self.deep_sleep_start) == parse_clock(self.deep_sleep_end):
            raise ValueError("life.deep_sleep_start 与 deep_sleep_end 不能相同")
        return self


class CalendarConfig(_Section):
    # 支持 "2026-10-01" 与 "2026-10-01..2026-10-07" 两种写法
    holidays: list[str] = Field(default_factory=list)
    # 调休上班日，优先级高于节假日与周末
    makeup_workdays: list[str] = Field(default_factory=list)
    # 命名节假日：{"春节": ["2027-02-06..2027-02-12"], "国庆": ["2027-10-01..2027-10-07"]}
    holiday_names: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("holidays", "makeup_workdays")
    @classmethod
    def _check_dates(cls, value: list[str]) -> list[str]:
        expand_date_specs(value)
        return value

    @field_validator("holiday_names")
    @classmethod
    def _check_named_dates(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for name, specs in value.items():
            if not name.strip():
                raise ValueError("calendar.holiday_names 的键不能为空")
            if name in {"workday", "weekend", "holiday"}:
                raise ValueError(f"calendar.holiday_names 不能使用保留名称：{name}")
            if len(name) > 20:
                raise ValueError("calendar.holiday_names 的键不能超过 20 个字")
            expand_date_specs(specs)
        return value

    def expand(self) -> tuple[set[str], set[str], dict[str, str]]:
        holidays = expand_date_specs(self.holidays)
        named: dict[str, str] = {}
        for name, specs in self.holiday_names.items():
            for day in expand_date_specs(specs):
                named[day] = name
        holidays |= set(named)
        return holidays, expand_date_specs(self.makeup_workdays), named


class RoutineSlot(_Section):
    # "07:30-08:10"
    time: str
    activity: str = Field(min_length=1, max_length=80)
    availability: Literal["free", "busy", "sleep"] = "free"

    @field_validator("time")
    @classmethod
    def _check_time(cls, value: str) -> str:
        match = re.match(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*[-~—–]\s*([01]?\d|2[0-3]):([0-5]\d)\s*$", value)
        if match is None:
            raise ValueError("routine.time 必须使用 HH:MM-HH:MM 格式")
        if parse_clock(f"{match.group(3)}:{match.group(4)}") <= parse_clock(f"{match.group(1)}:{match.group(2)}"):
            raise ValueError("routine.time 结束时间必须晚于开始时间")
        return value

    @property
    def start_minute(self) -> int:
        match = re.match(r"^\s*(\d{1,2}):(\d{2})", self.time)
        assert match is not None
        return int(match.group(1)) * 60 + int(match.group(2))

    @property
    def end_minute(self) -> int:
        match = re.search(r"[-~—–]\s*(\d{1,2}):(\d{2})\s*$", self.time)
        assert match is not None
        return int(match.group(1)) * 60 + int(match.group(2))


class RoutineConfig(_Section):
    workday: list[RoutineSlot] = Field(default_factory=list)
    weekend: list[RoutineSlot] = Field(default_factory=list)
    holiday: list[RoutineSlot] = Field(default_factory=list)
    # 命名节假日作息，例如 {"春节": [...], "国庆": [...]}
    named_holidays: dict[str, list[RoutineSlot]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_overlap(self) -> RoutineConfig:
        groups = {
            "workday": self.workday,
            "weekend": self.weekend,
            "holiday": self.holiday,
            **{f"named_holidays.{name}": slots for name, slots in self.named_holidays.items()},
        }
        for name, slots in groups.items():
            ordered = sorted(slots, key=lambda slot: slot.start_minute)
            for previous, current in zip(ordered, ordered[1:]):
                if current.start_minute < previous.end_minute:
                    raise ValueError(f"routine.{name} 时间段重叠：{previous.time} 与 {current.time}")
        return self

    def slots_for(self, day_kind: str, named: str | None = None) -> list[RoutineSlot]:
        if named and named in self.named_holidays:
            return list(self.named_holidays[named])
        return list(getattr(self, day_kind, []) or [])


class TemperamentConfig(_Section):
    wake: str = "07:30"
    sleep: str = "23:30"
    procrastination: float = Field(default=0.35, ge=0.0, le=1.0)
    forgetfulness: float = Field(default=0.12, ge=0.0, le=1.0)
    chronotype: Literal["early_bird", "neutral", "night_owl"] = "neutral"
    hobbies: list[str] = Field(default_factory=list)
    night_activities: list[str] = Field(default_factory=list)

    @field_validator("wake", "sleep")
    @classmethod
    def _check_clock(cls, value: str) -> str:
        parse_clock(value)
        return value

    @property
    def wake_minute(self) -> int:
        return parse_clock(self.wake)

    @property
    def sleep_minute(self) -> int:
        value = parse_clock(self.sleep)
        return value + 1440 if value <= self.wake_minute else value


class PersonalityConfig(_Section):
    enabled: bool = False
    # 是否从日常行为（翘课/家务/熬夜）更新属性
    update_from_life: bool = True
    # 是否接受每日总结的 personality_deltas
    update_from_summary: bool = True
    # 每天向基础值回归的比例
    daily_reversion: float = Field(default=0.03, ge=0.0, le=0.5)
    # 每天每轴最多变化
    max_daily_change: float = Field(default=5.0, gt=0.0, le=30.0)
    # 单条总结 delta 上限
    max_summary_delta: float = Field(default=2.0, gt=0.0, le=10.0)
    # 生气 / 哄
    sulk_enabled: bool = True
    # 模型忘记输出 [sulk:原因] 时，是否允许根据情绪标签兜底进入轻度生气
    sulk_emotion_fallback: bool = True
    # 用户说出明显伤人的话（如“不想理你”）时，是否允许兜底进入生气
    sulk_text_fallback: bool = True
    sulk_threshold: float = Field(default=40.0, ge=0.0, le=100.0)
    sulk_grace_hours: float = Field(default=6.0, ge=0.0, le=48.0)
    sulk_decay_per_hour: float = Field(default=2.0, ge=0.0, le=20.0)
    comfort_recovery: float = Field(default=25.0, ge=0.0, le=100.0)
    proactive_suppression_threshold: float = Field(default=40.0, ge=0.0, le=100.0)
    # 是否在 /人格 显示 MBTI
    mbti_display: bool = True


class DispositionConfig(_Section):
    laziness: float = Field(default=50.0, ge=0.0, le=100.0)
    sociability: float = Field(default=50.0, ge=0.0, le=100.0)
    imagination: float = Field(default=50.0, ge=0.0, le=100.0)
    agreeableness: float = Field(default=50.0, ge=0.0, le=100.0)
    temper: float = Field(default=50.0, ge=0.0, le=100.0)
    clinginess: float = Field(default=50.0, ge=0.0, le=100.0)

    def values(self) -> dict[str, float]:
        return {
            "laziness": self.laziness,
            "sociability": self.sociability,
            "imagination": self.imagination,
            "agreeableness": self.agreeableness,
            "temper": self.temper,
            "clinginess": self.clinginess,
        }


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
    calendar: CalendarConfig = Field(default_factory=CalendarConfig)
    life: LifeConfig = Field(default_factory=LifeConfig)
    personality: PersonalityConfig = Field(default_factory=PersonalityConfig)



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
    temperament: TemperamentConfig = Field(default_factory=TemperamentConfig)
    routine: RoutineConfig = Field(default_factory=RoutineConfig)
    disposition: DispositionConfig = Field(default_factory=DispositionConfig)

    @model_validator(mode="after")
    def _check_routine_window(self) -> PersonaConfig:
        wake, sleep = self.temperament.wake_minute, self.temperament.sleep_minute
        groups = {
            "workday": self.routine.workday,
            "weekend": self.routine.weekend,
            "holiday": self.routine.holiday,
            **{f"named_holidays.{name}": slots for name, slots in self.routine.named_holidays.items()},
        }
        for day_kind, slots in groups.items():
            for slot in slots:
                # 只提示明显越界的条目；不因为人设写错就拒绝启动
                if slot.start_minute < wake - 30 or slot.end_minute > sleep + 30:
                    raise ValueError(
                        f"routine.{day_kind} 的 {slot.time} 超出了作息时间 "
                        f"{self.temperament.wake}-{self.temperament.sleep}"
                    )
        return self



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
