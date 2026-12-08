# 人格属性系统（Personality Attributes）开发路径

> 状态：P0~P4 已完成（表、配置、分数、MBTI、`/人格`、动态上下文、回复风格、`study` 翘课/作业、生活事件更新、总结 delta、主动消息概率、生气/哄与主动消息抑制、文档与真实模型冒烟）。
> 目标：给角色增加一组随对话与日常行为缓慢变化的人格属性；不同属性组合会真实影响作息、语气、主动消息、任务完成与生气/哄的关系状态。

---

## 0. 一句话方案

在现有「情绪（快）」「生活习惯（中）」「成长特质（慢）」之外，再加一层**人格属性（更慢）**：

- **人格属性**：按角色保存的 6 个 0~100 连续值，决定长期倾向；
- **情绪 / 关系**：仍然按用户保存，负责当轮心情与生气；
- **行为**：属性只做「倾向」和概率，不直接写死台词，避免变成播报数值。

---

## 1. 设计原则

1. **三层分离**：人格（按角色、按天/周变） / 情绪（按用户、按轮变） / 关系怒气（按角色×用户）。
2. **数值不直接说**：聊天里不主动报「我懒惰值 72」，只通过语气、行为、`/人格` 体现。
3. **慢变量**：每天变化有上限，且有均值回归，防止一天变成另一个人。
4. **行为优先于台词**：懒惰高要真的更容易翘课/拖作业，而不只是说「我好懒」。
5. **不可跳过的事不被随机吞掉**：上班/通勤/承诺仍然可靠；只有 `study`（上课/作业）与家务/爱好受懒惰影响。
6. **生气必须有恢复路径**：不能无限记仇，也不能变成情绪勒索；哄、道歉、时间都能恢复。
7. **一切可测试**：时钟、随机数、模型输出都可注入。

---

## 2. 属性体系

### 2.1 六个连续属性（0~100）

| 属性 | 键 | 高位 | 低位 |
|---|---|---|---|
| 懒惰 | `laziness` | 翘课、拖作业、家务拖延、起晚、回复更短 | 自律、按计划做事 |
| 外向 | `sociability` | 话多、爱分享、主动找话题 | 慢热、话少、少主动 |
| 想象力 | `imagination` | 脑洞、比喻、中二 | 务实、直说 |
| 温和 | `agreeableness` | 软、哄人、舍不得说重话 | 嘴硬、毒舌、爱怼 |
| 脾气 | `temper` | 易怒、敏感、记仇一点 | 好脾气、消气快 |
| 黏人 | `clinginess` | 久不回会失落、频繁主动 | 独立、少打扰 |

### 2.2 MBTI 仅作为展示

| 维度 | 判定 |
|---|---|
| E / I | `sociability >= 50` → E |
| S / N | `imagination >= 50` → N |
| T / F | `agreeableness >= 50` → F |
| J / P | `laziness < 50` → J |

例子：`sociability=62, imagination=71, agreeableness=48, laziness=68` → `ENTP`。

MBTI 只用于 `/人格` 展示与聊天里偶尔自嘲，**不参与硬判定**；真正驱动行为的是连续值。

### 2.3 基础值写在哪

放在 `persona.yaml` 的 `disposition` 里。**不能叫 `personality`**，因为 `PersonaConfig.personality` 已经是文本性格列表。

```yaml
disposition:
  laziness: 55
  sociability: 60
  imagination: 65
  agreeableness: 55
  temper: 35
  clinginess: 60
```

---

## 3. 数值变化规则

### 3.1 日常行为（确定性）

| 事件 | 变化 |
|---|---|
| 翘掉 `study`（上课/作业） | 懒惰 +1.5 |
| 跳过家务 | 懒惰 +1.0 |
| 跳过爱好/临时起意 | 懒惰 +0.3 |
| 完成家务 | 懒惰 -0.5 |
| 完成学习任务 | 懒惰 -0.8 |
| 熬夜 > 60 分钟 | 懒惰 +0.5 |
| 连续自律（当天学习/家务全部完成） | 懒惰 -1.0 |

- 每天每轴最多变化 `±5`；
- 每条变化都写入 `personality_log`，方便 `/人格` 查看和排错。

### 3.2 每日总结（模型输出，有限额）

`LifeSummary` 增加：

```json
"personality_deltas": [
  {"axis": "sociability", "delta": 1.2, "reason": "今天聊得很开心"},
  {"axis": "temper", "delta": -0.8, "reason": "被耐心哄好了"}
]
```

- 最多 3 条；每条 `±2`；每天每轴仍受 `±5` 限制。
- **懒惰主要由实际行为决定**；总结模型对懒惰最多 `±0.5`，避免它凭感觉改。
- 不合法 axis / 超范围 delta 直接丢弃，不信任模型。

### 3.3 均值回归

- 每天第一次访问时，每个属性向 `disposition` 基础值回拉 `3%`；
- 回归单独记日志，不占「每日变化额度」；
- 结果 clamp 到 `0~100`。

### 3.4 对话即时影响

- 现有 `<s 心情,精力,亲近|情绪|独白>` 继续负责当轮情绪；
- 人格值不因一句普通聊天大幅变化；
- 「被哄」「被夸」「被冷落」主要通过每日总结与关系状态体现。

---

## 4. 属性如何影响行为

### 4.1 生活与作息

- **懒惰高**：
  - `study` 类计划有概率直接跳过（翘课/不写作业）；
  - 家务、爱好更容易拖延/跳过（通过 `EffectiveTraits` 已有逻辑）；
  - 起床时间略微推迟（`+ (laziness-50) * 0.5` 分钟，clamp）；
  - 回复更倾向「一句话 / 几个字」。
- **外向 / 黏人**：
  - 主动消息机会概率提高；
  - 主动分享的内容更多；
  - 久不回时更容易主动追问（黏人）。
- **想象力**：
  - 计划里更容易出现「突然想做的事」；
  - 语气偶尔中二、比喻、脑洞。
- **温和 / 脾气**：
  - 决定生气阈值、回复带刺程度、哄的难度。
- **工作/通勤/承诺**：不受懒惰随机跳过，保证角色基本可靠。

### 4.2 新增 `study` 类型

- `LifeItemKind` 增加 `study`；
- 计划提示词允许输出 `study`（上课、写作业、复习、考试）；
- 执行时：
  ```text
  skip_p = clamp((laziness - 40) / 100 * 0.8, 0, 0.6)
  到点掷骰：skip_p 概率直接 skipped（记录「翘了」）
  否则到结束时间标记 done
  ```
- 掉过的 `study` 会出现在日记和第二天计划里，形成「昨天翘课，今天补救/继续摆」的连续性。
- 回退计划按活动名识别：含「上课/学校/作业/复习/考试」→ `study`，其余仍 `routine`。

### 4.3 回复风格

在现有 4 种风格采样（`one/two/burst/tiny`）上叠加：

- `sulk >= 阈值` → 强制 `tiny` 或 `one`；
- `laziness >= 70` → 更高概率 `one/tiny`；
- `sociability >= 70` → 更高概率 `two/burst`；
- 情绪/精力/Life 的现有覆盖仍然有效。

### 4.4 主动消息

- `clinginess`、`sociability` 提高 `proactive_opportunity` 的概率；
- `sulk` 高时**抑制主动问候**（提醒不受影响）；
- 可以后续加一个可选的「生闷气主动消息」（低概率「哼」），v1 不做，避免烦人。

---

## 5. 生气 / 哄状态机

> 这是关系状态，不是人格属性；按「角色 × 用户」保存。

### 5.1 触发

- 模型真的被惹恼/委屈时，在回复末尾输出 `[sulk:简短原因]`（类似 `[voice]`、`[sticker]`）；
- 系统剥离标签，不发给用户；
- 严重程度：`35 + temper * 0.3`，clamp `20~80`；
- 同一用户同时只保留一个未解决的 sulk；普通吐槽禁止使用该标签。
- 兜底：如果情绪标签是「生气/委屈」且 `mood < 30`，可以自动进入轻度 sulk（可配置开关），避免模型忘记输出标签时完全没有反应。
- 另一个兜底：用户说出「不想理你 / 你根本不在乎 / 又忘了」这类明显伤人的话时，也可以进入生气状态（可配置开关），但同一轮不会叠加。

### 5.2 生气时的表现

- 动态上下文注入：
  > 你还在生 TA 的气（原因）。回复冷淡、短，不要主动示好；只有 TA 认真哄你/道歉才会慢慢消气。
- 回复风格强制偏短；
- 主动问候被抑制；
- 普通聊天时仍然回复，不会冷暴力消失。

### 5.3 恢复

- 用户文本命中安慰/道歉词（「对不起」「我错了」「别生气」「抱抱」「哄你」「原谅我」「心疼」等）：
  - 按强度降低 `20~40`；
  - `temper` 越高，恢复越慢（乘 `1.2 - temper/150`）；
- 时间自然衰减：超过 `sulk_grace_hours`（默认 6 小时）后，每小时 `-2`；
- 降到 `<= 10` 视为和好，清空原因；
- 和好后的下一轮上下文会提示「TA 刚哄了你，可以慢慢软化，但别立刻完全翻篇」。

### 5.4 防情绪勒索

- 怒气上限 80，不会无限增加；
- 有明确恢复路径（哄 / 道歉 / 时间）；
- `/人格 重置` 可一键恢复；
- 不因用户忙/没空而持续加怒气。

---

## 6. 数据模型

```sql
-- 每个角色每轴一行
CREATE TABLE IF NOT EXISTS personality_scores (
    persona_id TEXT NOT NULL,
    axis TEXT NOT NULL,
    value REAL NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (persona_id, axis)
);

-- 变化流水：限额、调试、趋势
CREATE TABLE IF NOT EXISTS personality_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    persona_id TEXT NOT NULL,
    day TEXT NOT NULL,
    axis TEXT NOT NULL,
    delta REAL NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_personality_log_day
    ON personality_log(persona_id, day, axis);

-- 关系状态：生气/哄（按角色 × 用户）
CREATE TABLE IF NOT EXISTS personality_relationships (
    persona_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    sulk REAL NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (persona_id, user_id)
);
```

设计说明：

- 基础值来自 `persona.yaml`，DB 只存当前值；
- `personality_log` 保留 90 天（可配置），用于每日限额、`/人格` 历史和调试；
- 人格按角色隔离；切换人设包后各角色独立成长；
- 关系状态按角色 × 用户隔离，多主人不会串。

---

## 7. 配置与人设 Schema

### 7.1 `config.yaml`

```yaml
personality:
  # 总开关。关闭时不改变任何现有行为。
  enabled: false
  # 是否从日常行为（翘课/家务/熬夜）更新属性
  update_from_life: true
  # 是否接受每日总结的 personality_deltas
  update_from_summary: true
  # 每天向基础值回归的比例
  daily_reversion: 0.03
  # 每天每轴最多变化
  max_daily_change: 5.0
  # 单条总结 delta 上限
  max_summary_delta: 2.0
  # 生气/哄
  sulk_enabled: true
  sulk_threshold: 40
  sulk_grace_hours: 6
  sulk_decay_per_hour: 2.0
  comfort_recovery: 25
  # 生气时抑制主动问候
  proactive_suppression_threshold: 40
  # 是否在 /人格 显示 MBTI
  mbti_display: true
```

### 7.2 `persona.yaml`

```yaml
disposition:
  laziness: 55
  sociability: 60
  imagination: 65
  agreeableness: 55
  temper: 35
  clinginess: 60
```

### 7.3 兼容性

- `PersonaConfig` 新增 `disposition`，旧人设包不写也能加载；
- `persona_pack.dump_persona_yaml` 必须输出 `disposition`，否则切换人设包会丢；
- `AppConfig` 新增 `personality`，示例配置默认 `false`；
- 用户本地 `config.yaml` 验收后改 `true`。

---

## 8. 模块与集成点

| 模块 | 改动 |
|---|---|
| `bot/personality.py`（新） | `PersonalityStore`、`PersonalityManager`、MBTI、sulk 状态机、`[sulk]` 解析、安慰词识别 |
| `bot/config.py` | `DispositionConfig`、`PersonalityConfig`、`PersonaConfig.disposition`、`AppConfig.personality` |
| `bot/schemas.py` | `PersonalityDelta`、`LifeSummary.personality_deltas`、`LifeItemKind` 增加 `study` |
| `bot/prompt.py` | 人格动态上下文、`[sulk]` 规则、计划/总结提示词注入属性 |
| `bot/life.py` | `study` 执行、懒惰影响起晚、`EffectiveTraits` 不重复计算、事件产生 |
| `bot/onebot.py` | 实例化 manager；动态上下文；`[sulk]` 剥离；生活事件更新；总结 delta；`/人格`；主动消息抑制；删除 |
| `bot/chat_service.py` | 读取人格上下文；生气时缩短；哄的检测 |
| `bot/proactive.py` | 问候时增加 `greeting_allowed` 回调；提醒不受影响 |
| `bot/state.py` | 不改；情绪仍按用户 |
| `bot/persona_pack.py` | dump `disposition` |
| `config.example.yaml` / `persona.yaml` / personas | 新字段与示例 |
| `README.md` / 帮助菜单 | `/人格`、属性说明 |
| `tests/` | 新单元与集成测试 |

---

## 9. Prompt 与标签协议

### 9.1 动态上下文

最多 2~3 行：

```text
最近的你：有点懒，能拖就拖；提到作业会心虚，回复偏短。
最近的你：话多、爱分享，遇到有趣的事会主动找 TA。
```

生气时优先：

```text
你还在生 TA 的气（因为你答应了又反悔）。回复冷淡、短，不要主动示好；只有 TA 认真哄你才会消气。
```

规则：

- 不出现数字（如「懒惰 72」）；
- 不播报属性；
- 只描述可感知的行为倾向；
- 与 `life_context`、情绪上下文合并时保持总长度可控。

### 9.2 `[sulk]` 标签

静态提示词加一条（仅人格开启时）：

> 如果对方真的惹恼或委屈到你，而且你不想马上翻篇，可以在回复末尾加 `[sulk:简短原因]`。系统会记住并需要对方哄你；普通吐槽不要用。

剥离顺序：状态标记 → sticker → voice → persona → sulk → 正文。

### 9.3 计划 / 总结提示词

- 计划提示词注入：懒惰、外向、想象力、温和、脾气、黏人，以及对应的行为提示；
- 总结提示词注入当前属性，要求输出 0~3 条 `personality_deltas`，并说明懒惰主要由实际行为统计，不要凭感觉大改。

---

## 10. 命令与可观测性

| 命令 | 作用 |
|---|---|
| `/人格` / `/属性` | 查看 6 个属性、MBTI、当前怒气/原因、最近变化 |
| `/人格 重置` | 重置当前角色属性到基础值，并清除当前用户的怒气（调试用，可加确认） |
| `/生活` | 保持现状；可增加一行「最近倾向」 |
| `/日记` | 不受影响 |

日志：

- 属性变化 `INFO`：轴、delta、原因；
- 生气触发/和好 `INFO`；
- 模型 `personality_deltas` 被丢弃时 `WARNING`。

---

## 11. 幂等、并发与容错

1. `personality_scores` 主键 `(persona_id, axis)`；写入用 UPSERT。
2. 每日回归只执行一次：查当天 `personality_log` 是否已有 `reason='reversion'`。
3. 每日限额：当天该轴 `SUM(ABS(delta))`，`reversion` 不计入。
4. 生活事件与总结可能并发：写入串行；先读后写，必要时用事务。
5. 人设切换：manager 使用 `persona_provider`/`persona_id_provider`，结果写当前角色；跨切换的任务用 `persona_id` 校验。
6. `/重载` 更新 `personality.update_config`。
7. 模型 delta 非法：丢弃并记录，不影响聊天。
8. 所有异常不阻塞聊天；人格子系统失败只影响属性。

---

## 12. 隐私与删除

- `/privacy` 补充：人格属性与生气状态保存在本地；情绪/关系状态只由当前角色使用。
- `/删除数据 历史`：
  - 清当前用户的 `personality_relationships`；
  - 不重置角色人格属性（它是角色成长，不是聊天原文）。
- `/删除数据 全部`：
  - 清当前角色的 `personality_scores / personality_log / personality_relationships`。
- 人设包切换不影响已有人格数据；切回角色继续。

---

## 13. 测试计划

### 单元

1. `DispositionConfig` 校验、默认值、MBTI 派生。
2. 属性初始化、UPSERT、clamp。
3. 每日限额：超过 `max_daily_change` 被截断。
4. 均值回归：每天一次、不占额度、向 base 靠近。
5. `study` 跳过：懒惰高时概率上升、懒惰低时几乎不跳。
6. 生活事件映射：翘课/家务/熬夜 → 懒惰变化正确。
7. 总结 delta：非法 axis/超范围被丢弃；合法值生效。
8. `[sulk:...]` 解析/剥离；普通文本不含标签。
9. sulk 触发、temper 影响严重度、时间衰减、哄的恢复、清空。
10. 动态上下文阈值：高/低属性产生不同描述；不出现数字。
11. 回复风格偏置：懒惰/外向/生气覆盖。
12. 主动消息抑制：sulk 时不问候，提醒仍发。
13. `dump_persona_yaml` 保留 `disposition`。
14. 删除：聊天清关系、全部清属性。

### 集成

1. 假模型返回 `[sulk:...]` → 下一轮 prompt 含生气上下文；用户哄 → 怒气下降。
2. 假模型返回 `personality_deltas` → `/人格` 数值变化。
3. 高懒惰模拟两天 → 至少一次 `study` 被跳过，`/生活` 显示。
4. `/人格` 输出 MBTI 与各轴。
5. 关闭 `personality.enabled` → 行为与现在完全一致。
6. 人设切换后属性隔离。

### 多日仿真

- 固定 seed + 固定时钟，模拟 3 天：
  - 第一天翘课 → 懒惰上升；
  - 第二天完成学习 → 懒惰回落；
  - 生气 → 用户哄 → 和好；
  - 每天回归到基础值附近。

---

## 14. 分阶段开发路径

### P0：地基（不改变行为）

**目标**：表、配置、纯逻辑、测试齐全，开关默认关。

- `bot/personality.py`：`PersonalityStore`、`PersonalityManager`（scores/MBTI/限额/回归）、纯函数。
- `bot/config.py`：`DispositionConfig`、`PersonalityConfig`、`AppConfig.personality`、`PersonaConfig.disposition`。
- `bot/persona_pack.py`：dump `disposition`。
- `config.example.yaml`：`personality.enabled: false`。
- `tests/test_personality.py`：分数、限额、回归、MBTI、配置。

**验收**：现有 149 个测试全绿；新单元测试通过；开关关闭时行为零变化。

---

### P1：可查看、影响语气

**目标**：把属性接进运行时，先只影响提示词与显示。

- `QQBotServer` 实例化 `PersonalityManager`；
- `chat_service` 读取 `personality_context` 注入动态上下文；
- `reply_style` 加入属性偏置；
- `/人格`、`/属性` 命令与帮助；
- 静态提示词暂时不加入 `[sulk]`（P3 再加）。

**验收**：`/人格` 显示 6 轴与 MBTI；极端 disposition 产生不同的上下文描述；聊天与现有行为兼容；测试通过。

---

### P2：行为耦合与生活模拟

**目标**：属性真的改变生活习惯。

**P2 已落地：** `LifeItemKind` 已增加 `study`；懒惰会提高翘课/作业跳过概率、略微推迟起床；生活事件（翘课/家务/熬夜）会更新懒惰；总结可以输出 `personality_deltas`；外向/黏人会提高主动消息概率；计划与总结提示词已注入人格属性。

- `LifeItemKind` 增加 `study`；计划提示词与回退计划识别；
- `tick` 中 `study` 按懒惰掷骰跳过；
- 起床时间受懒惰影响；
- 生活事件（翘课/家务/熬夜）更新懒惰，带每日限额；
- `LifeSummary.personality_deltas`，总结任务应用；
- 计划/总结提示词注入属性；
- 主动消息概率受外向/黏人影响；
- 生活模拟关闭时，属性只受对话/总结影响（或保持静态，取决于实现）。

**验收**：多日仿真高懒惰 → 至少一次 `study` 跳过；属性变化不超限；回归生效；真实模型能生成 `study` 计划；`/生活` 有体现。

---

### P3：生气 / 哄 / 关系状态

**目标**：完成情绪化闭环。

**P3 已落地：** `[sulk:原因]` 标签会剥离并进入按「角色 × 用户」保存的怒气状态；怒气受 `temper` 影响严重度，支持强/中/弱安慰、时间衰减与和好；生气时回复偏短、动态上下文冷淡、主动问候被抑制（提醒不受影响）；`/人格` 显示怒气，`/人格 重置` 可清除。

- `[sulk:原因]` 标签解析与剥离；
- `personality_relationships` 表；
- 触发、严重度、时间衰减、安慰词恢复、和好；
- 动态上下文生气提示；回复风格强制短；
- 主动消息抑制（提醒不受影响）；
- `/人格` 显示怒气；`/人格 重置`；
- 删除数据清理关系状态。

**验收**：端到端假模型测试；愤怒不会无限；哄后能恢复；主动消息在生气时被抑制；所有测试通过。

---

### P4：打磨与文档

**目标**：可长期运行。

**P4 已完成：**

- 内置人设与模板补 `disposition` 示例；
- `README`、帮助菜单、`docs` 更新；
- `config.example.yaml` 注释；
- 真实模型冒烟：
  - 六花人设生成含 `study` 的计划；
  - 日记生成 `personality_deltas`；
  - 真实两轮对话中「不想理你」触发怒气 44，道歉后清零并和好；
- 参数调优：翘课概率最高 0.6、怒气上限 80、6 小时后每小时 -2、哄的恢复受 `temper` 影响。

- 内置人设与模板补 `disposition` 示例；
- `README`、帮助菜单、`docs` 更新；
- `config.example.yaml` 注释；
- 真实模型冒烟：计划含 `study`、总结含 `personality_deltas`、聊天可触发 `[sulk]`；
- 参数调优（翘课概率、怒气恢复、回归速度）。

**验收**：文档齐全；真人模型冒烟通过；149+ 测试全绿。

---

## 15. 漏设计与待拍板

1. **命名冲突**：`PersonaConfig.personality` 已是文本列表，数值字段必须叫 `disposition`。
2. **懒惰不是越高越坏事**：要有上限和回归，否则角色会变成纯粹摆烂，失去反差。
3. **`study` 与工作分离**：只让 `study` 可翘，工作/通勤/承诺保持可靠。
4. **生气不是人格值**：必须按角色×用户单独存，否则 A 惹生气会影响 B。
5. **哄的判定**：关键词是启发式，可能误判；需要配置、日志和 `/人格 重置` 兜底。
6. **模型标签滥用**：`[sulk]` 只在真正需要时使用；限制频率，普通吐槽不允许。
7. **数值可见性**：不主动播报；`/人格` 是唯一入口。
8. **MBTI 只是标签**：不要用它替代连续值。
9. **与 `EffectiveTraits` 的关系**：人格懒惰（慢）与短期拖延（快）分开，避免同一行为被双重放大。
10. **总结与行为双重计数**：懒惰主要来自行为；总结对懒惰最多 ±0.5。
11. **人设包 round-trip**：`dump_persona_yaml` 必须带 `disposition`。
12. **多主人**：sulk 按用户隔离；主动消息抑制只影响对应的 owner。
13. **删除范围**：历史只清关系；全部清属性+关系。
14. **提示词预算**：人格上下文最多 2~3 行，不能挤占历史对话。
15. **时间与随机数**：必须可注入，否则怒气/翘课测试不稳定。
16. **失败隔离**：人格子系统异常不能阻塞聊天或生活循环。

### 推荐默认值

| 决策 | 推荐 |
|---|---|
| 属性数量 | 6 轴连续值 + MBTI 展示 |
| 数值字段名 | `disposition` |
| 人格作用域 | 按角色，切换人设独立 |
| 怒气作用域 | 按角色 × 用户 |
| 可翘范围 | 仅 `study`；工作/通勤/承诺不翘 |
| 怒气触发 | `[sulk:原因]` + 情绪标签兜底（可关） |
| 怒气恢复 | 哄/道歉 + 6 小时后每小时 -2 |
| 每日变化上限 | ±5/轴，总结单条 ±2，懒惰总结 ±0.5 |
| 回归 | 每天 3% 向基础值 |
| 默认开关 | 示例配置 `false`，验收后用户本地开 `true` |
| 删除历史 | 清当前用户怒气，保留角色属性 |
| 删除全部 | 清当前角色属性+日志+关系 |

---

## 16. 风险

- **Flanderization（角色变成单一标签）**：靠 clamp、均值回归、多轴组合和「数值不播报」抑制。
- **情绪勒索**：靠怒气上限、时间衰减、明确哄的恢复路径、`/人格 重置`。
- **伪随机感**：翘课概率太高会显得角色崩坏；建议最高 0.6，并在日记里给出理由。
- **提示词膨胀**：人格上下文只保留极端轴，最多 3 行。
- **模型输出不可控**：所有 delta/tag 都校验、限额、丢弃非法值。
- **测试脆弱**：时钟/RNG 注入是硬性要求。
