"""Local, deterministic context budgeting; no extra inference or storage writes."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .knowledge import KnowledgeChunk
    from .memory import ChatMessage, MemoryItem

_PARTS = re.compile(r"[A-Za-z0-9_]+|[^\s]")
_FOLLOW_UP = re.compile(
    r"继续|接着|刚才|前面|上面|上一|之前|再说|第二个|第[一二三四五六七八九十\d]+[个条项步]"
    r"|不对|不是.{0,12}而是|更正|纠正|详细|逐步|展开|沿用|方案|实现|"
    r"\b(?:continue|earlier|previous|second|instead|step.by.step)\b",
    re.IGNORECASE,
)


def estimate_text_tokens(text: str) -> int:
    """Cheap heuristic for mixed Chinese/English; provider usage is authoritative."""
    return sum((len(piece) + 2) // 3 for piece in _PARTS.findall(text)) + text.count("\n")


def _key(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip()


def _message_cost(message: ChatMessage) -> int:
    return 5 + estimate_text_tokens(message.content)


@dataclass(frozen=True)
class ContextPlan:
    history: list[ChatMessage]
    memories: list[MemoryItem]
    kb_chunks: list[KnowledgeChunk]
    budget: int
    estimated_tokens: dict[str, int]


def plan_context(
    *,
    static_system: str,
    history: list[ChatMessage],
    memories: list[MemoryItem],
    kb_chunks: list[KnowledgeChunk],
    budget: int,
    extended_budget: int,
    protected_turns: int,
    protected_memories: int = 0,
    overhead_tokens: int = 0,
) -> ContextPlan:
    if not history or history[-1].role != "user":
        raise ValueError("对话历史必须以本轮 user 消息结尾")
    latest = history[-1].content
    budget = max(budget, extended_budget) if len(latest) >= 500 or _FOLLOW_UP.search(latest) else budget
    system_cost = estimate_text_tokens(static_system) + 5
    available = budget - system_cost - overhead_tokens
    message_costs = [_message_cost(m) for m in history]

    # Keep whole turns as a contiguous suffix. The current user message and the
    # most recent user-anchored turns are kept even when they exceed the budget.
    starts = [i for i, message in enumerate(history[:-1]) if message.role == "user"]
    start = starts[max(0, len(starts) - protected_turns)] if starts and protected_turns else len(history) - 1
    hist_cost = sum(message_costs[start:])
    remaining = available - hist_cost
    evidence: list[tuple[str, MemoryItem | KnowledgeChunk, int]] = []
    for i in range(max(len(memories), len(kb_chunks))):
        if i < len(memories):
            item = memories[i]
            evidence.append(("memory", item, 12 + estimate_text_tokens(item.content)))
        if i < len(kb_chunks):
            chunk = kb_chunks[i]
            evidence.append(("knowledge", chunk, 8 + estimate_text_tokens(chunk.content + chunk.file_path)))

    seen = {_key(m.content) for m in history[start:]}
    selected: dict[int, tuple[str, MemoryItem | KnowledgeChunk, int]] = {}
    # Keep core profile memories and the top-ranked knowledge result even if
    # the protected history consumes the soft budget.
    memory_rank = 0
    first_knowledge = True
    for i, entry in enumerate(evidence):
        kind, item, cost = entry
        if kind == "memory":
            required = memory_rank < protected_memories
            memory_rank += 1
        else:
            required = first_knowledge
            first_knowledge = False
        key = _key(item.content)
        if required and key and key not in seen:
            selected[i] = entry
            seen.add(key)
            remaining -= cost

    def pick_evidence(capacity: int) -> int:
        initial = capacity
        for i, entry in enumerate(evidence):
            kind, item, cost = entry
            key = _key(item.content)
            if i in selected or not key or key in seen or cost > capacity:
                continue
            selected[i] = (kind, item, cost)
            seen.add(key)
            capacity -= cost
        return initial - capacity

    remaining -= pick_evidence(remaining // 3)
    # Include any leading greeting/session bridge if the full prefix fits.
    boundaries = [i for i in starts if 0 < i < start]
    if start:
        boundaries.insert(0, 0)
    for boundary in reversed(boundaries):
        cost = sum(message_costs[boundary:start])
        older_text = {_key(m.content) for m in history[boundary:start]}
        duplicates = [i for i, (_, item, _) in selected.items() if _key(item.content) in older_text]
        net_cost = cost - sum(selected[i][2] for i in duplicates)
        if net_cost > remaining:
            break
        remaining -= net_cost
        hist_cost += cost
        start = boundary
        seen.update(older_text)
        for i in duplicates:
            del selected[i]
    pick_evidence(remaining)

    chosen_memories: list[MemoryItem] = []
    chosen_chunks: list[KnowledgeChunk] = []
    lengths = {"system": system_cost, "history": hist_cost, "memory": 0, "knowledge": 0, "overhead": overhead_tokens}
    for i in sorted(selected):
        kind, item, cost = selected[i]
        lengths[kind] += cost
        if kind == "memory":
            chosen_memories.append(item)
        else:
            chosen_chunks.append(item)
    return ContextPlan(history[start:], chosen_memories, chosen_chunks, budget, lengths)
