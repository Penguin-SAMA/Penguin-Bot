from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

REMIND_AT_FORMAT = "%Y-%m-%d %H:%M"

MemoryCategory = Literal["profile", "preference", "event", "relationship", "other"]


class _LLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class MemoryAdd(_LLMOutput):
    category: MemoryCategory
    content: str = Field(min_length=1, max_length=2000)
    importance: int = Field(ge=1, le=5)


class MemoryUpdate(_LLMOutput):
    id: int
    category: MemoryCategory
    content: str = Field(min_length=1, max_length=2000)
    importance: int = Field(ge=1, le=5)


class ReminderOp(_LLMOutput):
    # 本地时间，格式 YYYY-MM-DD HH:MM
    remind_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    content: str = Field(min_length=1)

    @field_validator("remind_at")
    @classmethod
    def _check_real_datetime(cls, value: str) -> str:
        datetime.strptime(value, REMIND_AT_FORMAT)
        return value

    @property
    def remind_time(self) -> datetime:
        return datetime.strptime(self.remind_at, REMIND_AT_FORMAT)


class MemoryOps(_LLMOutput):
    """后台记忆整理模型输出的增删改与日程提醒。"""

    add: list[MemoryAdd]
    update: list[MemoryUpdate]
    delete: list[int]
    reminders: list[ReminderOp]


class TraitUpdate(_LLMOutput):
    id: int
    trait: str = Field(min_length=1)


class ExpressionAdd(_LLMOutput):
    trigger: str
    expression: str = Field(min_length=1)
    confidence: int = Field(ge=1, le=5)


class ReflectionResult(_LLMOutput):
    """深度反思模型输出的成长特质、表达习惯与记忆精简操作。"""

    traits_add: list[str]
    traits_update: list[TraitUpdate]
    traits_delete: list[int]
    expr_add: list[ExpressionAdd]
    expr_delete: list[int]
    memory_delete: list[int]
    memory_add: list[MemoryAdd]
    summary: str


LifeItemKind = Literal["routine", "work", "study", "hobby", "chore", "impulse", "promise"]
LifeAvailability = Literal["free", "busy", "sleep"]
PersonalityAxis = Literal[
    "laziness", "sociability", "imagination", "agreeableness", "temper", "clinginess"
]


def _coerce_str_list(value):
    """兼容模型把数组写成单个字符串或空值的情况。"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, tuple):
        return list(value)
    return value


class LifePlanItem(_LLMOutput):
    title: str = Field(min_length=1, max_length=60)
    start: str
    end: str
    kind: LifeItemKind = "routine"
    availability: LifeAvailability = "free"

    @field_validator("start", "end")
    @classmethod
    def _check_clock(cls, value: str) -> str:
        if not re.fullmatch(r"\d{1,2}:\d{2}", value):
            raise ValueError("时间必须使用 H:MM 或 HH:MM 格式")
        hour, minute = value.split(":", 1)
        if int(hour) > 23 or int(minute) > 59:
            raise ValueError("时间超出范围")
        return value

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        return " ".join(value.split())[:60]

    @field_validator("kind", mode="before")
    @classmethod
    def _safe_kind(cls, value):
        allowed = {"routine", "work", "study", "hobby", "chore", "impulse", "promise"}
        return value if value in allowed else "routine"

    @field_validator("availability", mode="before")
    @classmethod
    def _safe_availability(cls, value):
        return value if value in {"free", "busy", "sleep"} else "free"


class LifePlan(_LLMOutput):
    """角色一天的日程计划（模型输出）。"""

    items: list[LifePlanItem]
    wake_note: str = Field(default="", max_length=200)
    shareable: list[str] = Field(default_factory=list)
    mood_note: str = Field(default="", max_length=200)

    @field_validator("items", mode="before")
    @classmethod
    def _coerce_items(cls, value):
        if isinstance(value, dict):
            return [value]
        return value

    @field_validator("shareable", mode="before")
    @classmethod
    def _coerce_shareable(cls, value):
        return _coerce_str_list(value)

    @field_validator("wake_note", "mood_note", mode="before")
    @classmethod
    def _truncate_notes(cls, value):
        return str(value)[:200] if value is not None else ""


class SelfMemory(_LLMOutput):
    content: str = Field(min_length=1, max_length=200)
    importance: int = Field(ge=1, le=5)

    @field_validator("content", mode="before")
    @classmethod
    def _trim(cls, value):
        return str(value)[:200]

    @field_validator("importance", mode="before")
    @classmethod
    def _clamp_importance(cls, value):
        try:
            return max(1, min(5, int(value)))
        except (TypeError, ValueError):
            return 3


class PersonalityDelta(_LLMOutput):
    """每日总结对人格属性的微调；实际写入时还会再受每日限额约束。"""

    axis: str = Field(min_length=1, max_length=20)
    delta: float = Field(ge=-2.0, le=2.0)
    reason: str = Field(default="", max_length=80)

    @field_validator("delta", mode="before")
    @classmethod
    def _clamp_delta(cls, value):
        try:
            return max(-2.0, min(2.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @field_validator("reason", mode="before")
    @classmethod
    def _trim_reason(cls, value):
        return str(value)[:80] if value is not None else ""


class LifeSummary(_LLMOutput):
    """角色睡前的后台自我总结（模型输出，不直接发到对话框）。"""

    diary: str = Field(min_length=1, max_length=800)
    highlights: list[str] = Field(default_factory=list)
    tomorrow_intent: list[str] = Field(default_factory=list)
    wishes: list[str] = Field(default_factory=list)
    self_memories: list[SelfMemory] = Field(default_factory=list)
    personality_deltas: list[PersonalityDelta] = Field(default_factory=list)

    @field_validator("diary", mode="before")
    @classmethod
    def _coerce_diary(cls, value):
        if isinstance(value, (list, tuple)):
            value = "\n".join(str(item) for item in value)
        return str(value)[:800]

    @field_validator("highlights", "tomorrow_intent", mode="before")
    @classmethod
    def _coerce_lists(cls, value):
        return _coerce_str_list(value)

    @field_validator("wishes", mode="before")
    @classmethod
    def _coerce_wishes(cls, value):
        return _coerce_str_list(value)

    @field_validator("self_memories", mode="before")
    @classmethod
    def _coerce_self_memories(cls, value):
        if isinstance(value, dict):
            return [value]
        if isinstance(value, str):
            return []
        if isinstance(value, (list, tuple)):
            return [
                {"content": item, "importance": 3} if isinstance(item, str) else item
                for item in value
            ]
        return value

    @field_validator("personality_deltas", mode="before")
    @classmethod
    def _coerce_personality_deltas(cls, value):
        if isinstance(value, dict):
            return [value]
        if isinstance(value, str):
            return []
        return value
