from __future__ import annotations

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
