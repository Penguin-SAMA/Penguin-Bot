# 拟人化生活模拟（动态作息）实现规划

> 状态：Phase 0~3 已实现（配置、生活引擎、计划/总结、聊天与主动消息集成、回复节奏、行为倾向学习、命名节假日、愿望清单）。
> 目标：让角色有「自己的日子」——每天生成计划、会拖延/忘事/熬夜/起晚、每天后台写日记，并让这些状态自然影响聊天与主动消息。

---

## 0. 一句话方案

**用 SQLite 保存「角色今天真实在过什么日子」的状态机，每天只在「生成计划」和「睡前总结」两个时点调用模型，其余（执行、拖延、忘事、熬夜、起晚、主动消息时机）全部由本地带种子的概率逻辑决定。**

模型只负责「写计划」和「写日记」，不负责在每一轮对话里现编事实。

---

## 1. 设计原则（先定边界，避免后面返工）

1. **单一事实来源**：生活事实只存在于 DB；对话、主动消息、总结都读同一份状态，禁止各自现编。
2. **锚点不可随机消失**：上班/上课/睡觉这类固定锚点不做「跳过」掷骰，随机只作用于可自由支配的事（爱好、家务、临时起意）和时间（晚睡、晚起、迟到）。
3. **用户永远优先**：角色「忙/困/在睡觉」只影响语气和长度，不阻塞用户消息；只有主动消息会被忙闲和睡眠拦截。
4. **提醒永远优先**：用户设的提醒/承诺不受生活状态影响，仍按原逻辑发送。
5. **不编造现实大事**：只允许生成无害日常（吃饭、通勤、游戏、追番、散步、收拾房间）；禁止疾病、事故、第三方重大事件；用户说的事实永远覆盖生成内容。
6. **一切可测试**：时钟与随机数必须可注入；否则「熬夜/拖延」这类功能无法稳定测试。
7. **成本可控**：每天最多 2 次额外模型调用（计划 + 总结），失败有本地兜底，不阻塞聊天。
8. **可开关、可回滚**：`life.enabled` 总开关；关闭时行为与现状完全一致。

---

## 2. 总体架构

```text
                    ┌──────────────────────────────┐
                    │          SQLite (bot.db)      │
                    │ life_days / life_items /      │
                    │ life_summaries / life_memories│
                    └──────────────▲───────────────┘
                                   │ 读写
      ┌────────────────────────────┴────────────────────────────┐
      │                     LifeEngine (bot/life.py)             │
      │  · 日界线/工作日判定   · 计划状态机   · 执行掷骰          │
      │  · 熬夜/起晚/精力     · 主动消息机会   · 快照             │
      └───────▲───────────────────────▲──────────────────┬──────┘
              │ tick(now)             │ 读快照            │ 触发计划/总结
      ┌───────┴────────┐      ┌───────┴────────┐  ┌───────▼────────┐
      │ _life_loop     │      │ chat_service   │  │ LLMClient      │
      │ (60s 心跳)     │      │ proactive      │  │ plan_day /     │
      └────────────────┘      └────────────────┘  │ summarize_day  │
                                                  └────────────────┘
```

关键点：

- `LifeEngine.tick()` 只做同步状态推进，不调模型；
- 需要模型时，由 `onebot.py` 的后台任务去调用，带锁、带幂等、带失败重试；
- 所有 prompt 通过 `prompt.py` 的统一函数生成。

---

## 3. 数据模型

新增表（全部 `CREATE TABLE IF NOT EXISTS`，幂等）：

```sql
-- 每天一行；以凌晨 4 点为界（可配置）
CREATE TABLE IF NOT EXISTS life_days (
    persona_id TEXT NOT NULL,          -- 人设包 id 或 "@local"
    day TEXT NOT NULL,                 -- 2026-12-07
    day_kind TEXT NOT NULL,            -- workday / weekend / holiday
    wake_at TEXT NOT NULL,             -- 实际起床时间（含漂移）
    sleep_at TEXT NOT NULL,            -- 实际入睡时间（含漂移）
    sleep_delay_min INTEGER NOT NULL DEFAULT 0,
    restedness REAL NOT NULL DEFAULT 1.0,  -- 0~1，睡眠质量
    status TEXT NOT NULL DEFAULT 'pending',
        -- pending / planning / planned / summary_pending / summarized / failed
    plan_attempts INTEGER NOT NULL DEFAULT 0,
    summary_attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (persona_id, day)
);

-- 每件事一行；方便改状态、统计、复盘
CREATE TABLE IF NOT EXISTS life_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    persona_id TEXT NOT NULL,
    day TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,                -- routine / work / hobby / chore / impulse / promise
    title TEXT NOT NULL,
    planned_start TEXT NOT NULL,
    planned_end TEXT NOT NULL,
    availability TEXT NOT NULL,        -- free / busy / sleep
    status TEXT NOT NULL DEFAULT 'planned',
        -- planned / done / skipped / postponed / missed
    attempts INTEGER NOT NULL DEFAULT 0,
    actual_start TEXT,
    actual_end TEXT,
    note TEXT,
    UNIQUE (persona_id, day, seq)
);
CREATE INDEX IF NOT EXISTS idx_life_items_due
    ON life_items(persona_id, status, planned_start);

-- 每天睡前后台生成，只进库不主动发
CREATE TABLE IF NOT EXISTS life_summaries (
    persona_id TEXT NOT NULL,
    day TEXT NOT NULL,
    diary TEXT NOT NULL,               -- 第一人称短日记（喂给后续 prompt）
    facts_json TEXT NOT NULL,          -- 结构化执行结果，调试/统计用
    highlights_json TEXT NOT NULL,     -- 值得记住/可分享的点
    tomorrow_intent_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (persona_id, day)
);

-- 角色自己的长期记忆（不要污染用户长期记忆表）
CREATE TABLE IF NOT EXISTS life_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    persona_id TEXT NOT NULL,
    content TEXT NOT NULL,
    importance INTEGER NOT NULL,       -- 1~5
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    UNIQUE (persona_id, content)
);

-- 每周愿望清单
CREATE TABLE IF NOT EXISTS life_wishes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    persona_id TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE (persona_id, content)
);
```

设计说明：

- **按 `persona_id` 隔离**：`memory.persona_scope` 只影响用户记忆；生活状态**永远**按角色隔离，切回人设能接着过。
- `life_items` 不存 JSON blob，便于按时间查询、统计拖延率、做 `/生活` 展示。
- `life_memories` 与 `memories` 分开：角色自己的经历（「上周说想开始跑步」）不属于用户画像。
- 不需要迁移现有表；新增表即可。若后续加列，再加一个轻量 `_ensure_column`。

---

## 4. 配置与人设 Schema

### 4.1 `config.yaml`（全局）

```yaml
# 日历：只管"哪几天是节假日/调休"，不属于角色
calendar:
  # 支持单日与区间；调休上班优先级最高
  holidays: ["2026-10-01..2026-10-07", "2027-01-01"]
  makeup_workdays: ["2026-10-11"]
  # 命名节日：key 与 persona.yaml 的 routine.named_holidays 对应
  holiday_names:
    春节: ["2027-02-06..2027-02-12"]
    国庆: ["2027-10-01..2027-10-07"]

life:
  enabled: false                 # 先默认关，验收后再开
  check_interval_seconds: 60
  day_rollover_hour: 4           # 凌晨 4 点换日，熬夜不算第二天
  plan_lead_minutes: 15          # 起床前多少分钟开始生成计划
  summary_delay_minutes: 30      # 入睡后多久补总结
  max_plan_items: 8
  impulse_chance_per_tick: 0.02  # 空闲时偶发"找点事做"
  recent_summary_days: 7         # 注入"最近生活"的天数
  retention_days: 90             # 明细保留，过期清理
  plan_model: ""                 # 留空复用 llm.memory_model
  summary_model: ""
  primary_owner: 0               # 多主人时用哪个 QQ 的聊天做总结；0 = owner_qq 第一个
  respond_while_asleep: "groggy" # groggy / normal（v1 不做延迟回复）
```

### 4.2 `persona.yaml`（每个角色一套）

```yaml
temperament:
  wake: "07:30"
  sleep: "23:30"
  procrastination: 0.45          # 0~1
  forgetfulness: 0.20            # 0~1
  chronotype: "night_owl"        # early_bird / neutral / night_owl
  hobbies: ["打游戏", "追番", "听歌", "散步"]
  night_activities: ["打排位", "追番", "刷视频"]

# 只列醒着的时间段；睡觉由 temperament.wake/sleep 决定
routine:
  workday:
    - time: "07:30-08:10"
      activity: "起床洗漱、挤地铁"
      availability: busy
    - time: "08:10-12:00"
      activity: "公司上班，偶尔摸鱼"
      availability: busy
    - time: "12:00-13:30"
      activity: "午饭和午休"
      availability: free
    - time: "18:30-20:00"
      activity: "下班回家、做饭"
      availability: free
    - time: "20:00-23:30"
      activity: "打游戏、追番、和你聊天"
      availability: free
  weekend:
    - time: "10:00-12:00"
      activity: "赖床刷手机"
      availability: free
    - time: "14:00-18:00"
      activity: "出门逛逛或在家补番"
      availability: free
  holiday:
    - time: "09:00-21:00"
      activity: "回老家陪家人，偶尔看手机"
      availability: busy
  named_holidays:
    春节:
      - time: "10:00-12:00"
        activity: "睡到自然醒，家里准备年饭"
        availability: free
      - time: "12:00-21:00"
        activity: "走亲戚、吃年饭"
        availability: busy
```

校验规则：

- `time` 用 `HH:MM-HH:MM`，同一套作息内不允许重叠；
- 时间段必须落在 `wake~sleep` 内（跨天由 wake/sleep 表达，不再支持跨天 slot）；
- `routine` 可缺省：缺省时引擎按 `wake/sleep` 生成一个最小计划（吃饭、工作/自由活动）；
- `temperament` 可缺省：使用保守默认值（procrastination 0.3 / forgetfulness 0.1 / neutral）。

### 4.3 兼容性

- `AppConfig` / `PersonaConfig` 都是 `extra="forbid"`：新增字段必须有默认值，旧配置/旧人设包照常加载。
- `persona_pack.dump_persona_yaml` 必须同步输出 `temperament` / `routine`，否则切换人设包会丢数据。
- `deploy.py` 的 `write_config_yaml` 从 `config.example.yaml` 合并，只要示例里加上新段即可。

---

## 5. 每日时间线与状态机

```text
04:00  换日：创建 life_days（根据昨天实际入睡时间算今天 wake_at）
wake-15min  计划时点：status=pending → planning → planned
起床后  执行引擎开始每 60s 推进 life_items
...     事件：完成 / 推迟 / 跳过 / 临时起意
sleep-30min  入睡决策点：决定今晚是否熬夜（只掷一次）
sleep  状态变为 asleep；主动消息停止
sleep+30min  总结时点：status → summary_pending → summarized
```

状态机（`life_days.status`）：

```text
pending ──(到计划点)──> planning ──成功──> planned
   │                        └──失败3次──> failed（用模板兜底计划后仍置 planned）
   └──(当天没来得及计划)──> planned（模板兜底）
planned ──(到总结点)──> summary_pending ──成功──> summarized
                                   └──失败3次──> summarized（本地兜底摘要）
```

关键规则：

- **每天每角色只生成一次计划/总结**：用主键 + status 条件更新保证幂等；
- `planning/summary_pending` 卡住超过 10 分钟视为失败，允许重试；
- 重试用尽必须写兜底，不能永远卡住；
- 计划/总结任务在开始时记录 `persona_id`，写库前再校验一次，防止 `/人设包 切换` 期间写错角色。

---

## 6. 计划生成

### 输入

- 角色压缩版设定（姓名、identity、personality，不要整份静态 prompt）
- 当天 `day_kind` 对应的作息表
- `temperament`（拖延、健忘、作息类型、爱好）
- 昨天日记 + `tomorrow_intent` + 昨天未完成事项
- 最近 5 条 `life_memories`
- 今天已有聊天摘要（最多 3 行，避免把私聊细节带进计划）
- 当前时间（若已过中午，只安排剩余时间）

### 输出（严格 JSON）

```json
{
  "wake_note": "昨晚两点才睡，今天有点起不来",
  "items": [
    {"title": "上班", "start": "09:00", "end": "12:00", "kind": "work", "availability": "busy"},
    {"title": "收拾房间", "start": "14:00", "end": "15:00", "kind": "chore", "availability": "free"},
    {"title": "打两把排位", "start": "20:00", "end": "21:30", "kind": "hobby", "availability": "free"}
  ],
  "shareable": ["今天终于把房间收拾了"],
  "mood_note": "有点累，但心情还行"
}
```

### 校验与兜底

- 时间必须能解析、`start < end`、不重叠、落在 `wake~sleep`；
- 单项标题 ≤ 30 字、不能含换行；
- 超过 `max_plan_items` 截断；非法项丢弃而不是整份失败；
- 空闲块必须至少留出 1 个「想做的事」，否则从 `hobbies` 本地补；
- 模型失败 3 次：用 `routine` 模板生成确定性计划，状态仍推进；
- 模型不得生成 `promise` 类型（承诺只能来自真实聊天/提醒）。

### Prompt 约束（写进 system）

- 这是角色自己的日程，不是给用户看的，不要写解释；
- 只安排今天，不编造现实中的重大事件/疾病/事故；
- `availability` 只影响是否方便聊天，不代表不能回消息；
- 可以安排 1~2 件「今天想做」的事，但不要每天一样。

---

## 7. 执行引擎（拖延、忘事、熬夜、起晚）

### 7.1 到点掷骰（每件事只掷一次）

```text
p_done = base[kind]
       * (1 - procrastination * weight[kind])
       * (0.7 + 0.3 * energy / 100)
       * (0.85 + 0.15 * mood / 100)

base:   routine 0.95 / work 0.98 / promise 1.0
        hobby 0.65 / chore 0.50 / impulse 0.70
weight: chore 1.0 / hobby 0.8 / impulse 0.6 / routine 0 / work 0

if rng < p_done: done
elif rng < forgetfulness * weight_forget[kind]: skipped
else: postponed(20~90min, attempts += 1)
attempts >= 3: 50% done / 50% skipped，避免无限顺延
```

- `routine/work/promise` 是锚点：到结束时间直接 `done`，不掷骰；
- `chore/hobby/impulse` 才可能被跳过/推迟；
- 推迟过的项在总结里会留下「今天没做成」，第二天计划可再次安排（连续性）；
- 记录 `actual_start/actual_end`，用于「今天两点才吃午饭」这类自然细节。

### 7.2 「找事做」

- 计划生成时顺带产出 1~2 个 `hobby/impulse`；
- 空闲且醒着时，`impulse_chance_per_tick` 小概率从 `hobbies` + 最近生活记忆里触发一个临时活动；
- 同一活动 7 天内不重复（本地去重），避免每天"打游戏/追番"两件套；
- 临时活动只写库，不额外调用模型。

### 7.3 熬夜

在 `sleep - 30min` 的「入睡决策点」只掷一次：

```text
delay = 0
if rng < night_owl_probability(chronotype):        # early_bird 0.1 / neutral 0.25 / night_owl 0.4
    delay += uniform(30, 90)
if 用户最近 30 分钟还在聊天 and rng < 0.5:
    delay += uniform(15, 60)
delay = clamp(delay + uniform(-15, 15), 0, 180)
sleep_at = 模板入睡 + delay
```

- 连续 3 天熬夜后，`night_owl_probability` 减半（均值回归，避免一路漂到凌晨 5 点）；
- 熬夜记录写入 `sleep_delay_min`，供第二天计划与总结使用。

### 7.4 起晚

```text
wake_at = 模板起床
        + 0.6 * 昨天 sleep_delay_min
        + uniform(0, 20)
        clamp 到 [模板起床 - 30min, 模板起床 + 180min]

restedness = clamp(
    1 - (sleep_delay_min / 180) * 0.6
      - (max(0, wake_late_min) / 120) * 0.4
      + uniform(-0.05, 0.05),
    0.1, 1.0
)
```

- 起晚后，`wake_at` 之前的计划项直接标记 `missed`（"今天没来得及"），不补发消息；
- `restedness` 注入动态上下文，并作为情绪系统精力恢复的系数（见 9.7）。

### 7.5 离线/重启补偿

- 启动时先 `reconcile(now)`：
  - 今天有 `life_days` 但计划点已过且未计划 → 立即生成「剩余时间」计划；
  - 今天 `life_items` 中 `planned_start` 已过且未执行 → 标记 `missed`，不补发；
  - 昨天 `planned` 但未总结 → 立即补一次总结（只补最近一天，不补多天）；
- **不伪造离线期间的生活**：离线超过 1 天，只生成昨天/今天的总结，中间日期留空并在 `/生活` 标注「机器人离线」；
- 启动不发送任何积压的主动消息。

---

## 8. 每日总结（后台，不发对话框）

### 触发

`now >= sleep_at + summary_delay_minutes` 且 `status == planned`；或换日后补昨天。

### 输入

- 当天计划与每项最终状态、实际时间
- 当天聊天摘要（只取 `primary_owner`，最多 40 条 / 2000 字，过滤命令与寒暄）
- 当天开始/结束的情绪与精力
- 昨天 `tomorrow_intent`

### 输出（严格 JSON）

```json
{
  "diary": "第一人称 80~200 字，像自己睡前随手记的，不要写成汇报",
  "highlights": ["把房间收拾了", "排位连跪三把"],
  "tomorrow_intent": ["想早点睡", "把没看完的番补完"],
  "self_memories": [
    {"content": "决定周末去试试新开的拉面店", "importance": 3}
  ]
}
```

### 落库与使用

- `diary` / `facts_json` / `highlights_json` / `tomorrow_intent_json` 写入 `life_summaries`；
- `self_memories` 写入 `life_memories`（0~2 条，去重）；
- **不作为长期用户记忆**，不写 `memories` 表，不改变消息的 `summarized` 标记；
- 第二天计划、主动消息、聊天上下文按需读取最近 7 天摘要；更早的只保留在 `/日记`；
- 模型失败 3 次：本地生成兜底摘要（"今天做了 X，没做成 Y，晚上 Z 点睡"），照常落库。

### 查看

- `/日记` / `/日记 昨天` / `/日记 2026-12-06`：只给主人看；
- 绝不自动发到私聊。

---

## 9. 与现有模块的集成

| 模块 | 改动 |
|---|---|
| `bot/config.py` | 新增 `LifeConfig`、`CalendarConfig`；`PersonaConfig` 新增 `routine`、`temperament`；校验时间与重叠 |
| `bot/schemas.py` | 新增 `LifePlanItem`、`LifePlan`、`LifeSummary`、`SelfMemory` |
| `bot/llm.py` | 新增 `plan_day()` / `summarize_day()`，复用 `_complete_json`，purpose 为 `life_plan` / `life_summary` |
| `bot/life.py`（新） | `LifeStore`、`LifeEngine`、纯函数（日类型、slot、掷骰、漂移） |
| `bot/prompt.py` | 静态作息段、`format_life_context`、计划/总结 prompt、主动消息 reason、每轮回复长度指令 |
| `bot/onebot.py` | 实例化 `LifeEngine`；新增 `_life_loop`；计划/总结后台任务；`send_greeting(reason)`；命令；`/重载` 更新 life；启动补偿 |
| `bot/chat_service.py` | 读取生活快照；采样本轮回复风格；传给 prompt |
| `bot/proactive.py` | 保留提醒；问候改为「生活事件机会」；`min_idle_hours` 语义改为距上次用户消息 |
| `bot/state.py` | `get_state` 增加可选 `restedness`，影响精力目标；睡眠窗口与 life 统一 |
| `bot/memory.py` | 新增 `get_messages_between`、`get_last_user_message_time`（或放 LifeStore） |
| `bot/persona_pack.py` | `dump_persona_yaml` 输出新字段；模板与规范文档更新 |
| `config.example.yaml` | 新增 `calendar` / `life` 段与注释 |
| `persona.yaml`、`personas/*/persona.yaml`、`_template` | 补作息与性格参数 |
| `README.md`、帮助菜单 | 新功能、命令、隐私说明 |
| `deploy.py` | 可选：setup 询问是否启用 life；确认新段合并渲染正常 |
| `tests/` | 新增生命周期单元测试与集成测试 |

### 9.1 聊天动态上下文

在现有 `<context>` 中增加**最多两行**：

```text
现在是周三 15:20（距离上次聊天约 3 小时）。
你此刻：在公司开会（忙，不方便长聊）；昨晚只睡了 5 小时，有点困。
今天：已经完成 3 件事，还有「收拾房间」没做。
```

规则：

- 只给当前活动 + 一个相关未完成项，不贴完整计划；
- 明确「这是背景，不要主动汇报行程」；
- 忙碌/困倦时允许短回复（与问题 2 的修复联动）。

### 9.2 主动消息

保留现有 `ProactiveScheduler` 的提醒、发送间隔、免打扰、冷却；把「沉默问候」升级为「生活机会」：

```text
机会 = 醒了 + 不在免打扰 + 今天还没到上限
     + 距上次用户消息 >= proactive.min_idle_hours（默认从 12h 降到 6h）
     + (当前 availability == free 或 刚发生可分享事件)
     + 随机门槛（如 15%/次检查）
```

- `send_greeting(reason)` 把 reason 带进 prompt：「你刚下班/刚打完一局/周末下午闲着，想给 TA 发条消息」；
- 每天最多分享 1 次「生活事件」，其余仍是普通问候，避免变流水账；
- 睡觉/忙碌/用户刚聊完：不发；
- 提醒不受这些限制；
- 如果 `life.enabled=false`：退回原逻辑，但 `min_idle_hours` 改为 6h 且按用户消息计时，修复当前「永不触发」。

### 9.3 回复长短（同时解决问题 2）

在 `chat_service.reply` 每轮采样一个风格，注入动态上下文：

| 风格 | 概率 | 指令 |
|---|---|---|
| 一句话 | 55% | 只回一句，不要换行分条 |
| 短两句 | 30% | 最多两句，可以一条消息发完 |
| 分条 | 10% | 可以自然分成 2 条 |
| 极短 | 5% | 只回几个字（"嗯"、"困"、"不想动"） |

情绪/精力覆盖：`mood < 30` 或 `energy < 25` 时强制「极短/一句话」。

发送端：

- 新增 `chat.merge_chunks_probability`（默认 0.7）：即使模型写了多行，也按概率合并成一条发送；
- 分条只在风格允许时发生；
- 这样即使模型偶尔仍写 3 行，也不会每轮都拆成 3~4 条。

### 9.4 情绪与精力统一

- life 开启时，`emotion.sleep_start_hour/end_hour` 仅作为兜底；
- `EmotionStateManager.get_state(..., restedness=...)` 用 `restedness` 调整清醒时的精力目标；
- `/状态` 显示「昨晚睡了 X 小时 / 睡眠质量」；
- 避免出现「熬夜到 3 点但精力满格」的矛盾。

### 9.5 提醒优先级

- `tick_once` 的提醒发送不受 life 忙闲/睡眠影响；
- 生活引擎生成的 `promise` 项不参与掷骰，且不能替代真实提醒；
- 记忆整理提取的提醒仍然走 `reminders` 表，life 不重复创建。

### 9.6 命令

| 命令 | 作用 |
|---|---|
| `/生活` / `/今天` | 当前日期/工作日类型、实际起床入睡、此刻在做什么、今日事项与状态、精力 |
| `/日记` / `/日记 昨天` / `/日记 YYYY-MM-DD` | 查看后台总结 |
| `/生活 重试` | 计划/总结失败时手动重试（调试用） |

帮助菜单、README 同步。

---

## 10. 幂等、并发与容错

1. **任务锁**：`_life_locks` 按 `persona_id:day:plan|summary` 加锁，同一任务不并发。
2. **状态条件更新**：
   - 计划：`UPDATE life_days SET status='planning' WHERE ... AND status='pending'`，`rowcount==0` 直接退出；
   - 总结同理。
3. **人设变更保护**：任务开始时记录 `persona_id` 与 `_runtime_epoch`；写库前校验，不一致则丢弃结果。
4. **不在事务中 await**：先读状态 → await 模型 → 校验 → 再写库。
5. **失败隔离**：life 后台任务捕获所有异常并记录，不让 `sqlite3.Error` 冒泡杀掉 TaskGroup（这点与现有 `_proactive_loop` 的写法不同，需要显式处理）。
6. **重试上限**：计划/总结各最多 3 次，之后写兜底并推进状态。
7. **启动补偿**：见 7.5；所有补偿只写库，不补发主动消息。
8. **时钟回拨/跳变**：以 `day` 主键防重复；发现 `now` 早于 `life_days.updated_at` 时不回滚状态。

---

## 11. 隐私与数据删除

- `/privacy` 补充：生活计划、日记、角色长期记忆保存在本机；生成计划/总结时会把当天聊天摘要发给所用模型。
- `/删除数据`：
  - 「聊天」范围应同时删除**由聊天衍生的生活日记/摘要**，否则删了聊天记录但日记里还留着内容；
  - 「全部」额外清空 `life_days/life_items/life_summaries/life_memories`；
  - 需要扩展 `DeletionSnapshot`/`apply_deletion`，或在 life 表上做单独删除；保持二次确认。
- 多主人场景：
  - 生活是角色全局的，但**总结与主动消息不得引用其他主人的聊天内容**；
  - v1 只允许 `life.primary_owner` 的聊天进入总结；其他主人只收提醒；
  - 如果暂时不做多主人，文档明确「仅支持单主人」。

---

## 12. 测试计划

### 单元测试（无网络、可注入时钟/RNG）

1. `resolve_day_kind`：工作日/周末/节假日/调休优先级、区间、跨年、非法日期。
2. `resolve_day`：凌晨 2 点仍属于前一天；4 点换日。
3. 作息 slot：边界、空隙、缺省作息、重叠校验。
4. 计划校验：非法时间丢弃、重叠处理、数量截断、空计划兜底。
5. 掷骰：锚点永不跳过；`chore` 可跳过；连续推迟 3 次收敛；精力/心情影响方向正确。
6. 熬夜/起晚：边界、均值回归、`restedness` 范围。
7. 状态机：计划/总结幂等；失败重试与兜底；人设切换丢弃。
8. 快照：asleep/busy/free/current item。
9. Prompt：作息段存在、生活上下文 ≤ 2 行、不包含「汇报行程」诱导。
10. 主动消息机会：睡眠/免打扰/忙碌/用户刚聊 → false；空闲 + 超时 → true；每日次数仅统计，不设上限。
11. 回复风格采样：固定种子下的分布；极短风格生成。
12. 人设包 round-trip：`dump_persona_yaml` 保留 `routine/temperament`，`validate` 通过。
13. 删除：`/删除数据` 覆盖 life 表与衍生日记。

### 集成测试（Fake LLM + FakeNapCat，沿用现有 `ServerTestCase`）

1. 计划生成 → items 落库 → tick 执行 → 状态变化。
2. 总结到点 → 落库、不发送；`/日记` 可查。
3. 重启/重复 tick 不重复生成计划与总结。
4. 模型失败 → 兜底计划/摘要，聊天仍正常。
5. 主动消息带生活 reason；睡眠/免打扰期间不发；提醒照发。
6. 用户消息在角色「忙碌/睡觉」时仍即时回复，只是更短。
7. 人设切换后生活状态按新 `persona_id` 隔离。

### 多日仿真

- 用 15 分钟步进模拟 3 天，脚本化用户消息；
- 断言：每天 1 份计划、≥1 次跳过、≥1 次推迟、≥1 次熬夜、每天 1 份总结、无重复消息。

---

## 13. 分阶段实施

### Phase 0：基础设施（不改变现有行为）

- `config.py` 新增 schema 与校验
- `life.py` 纯函数 + 表结构 + 单元测试
- `life.enabled` 默认 false
- 验收：现有测试全绿；新单元测试通过

### Phase 1：生活引擎可用

- 计划生成、执行引擎、每日总结、兜底
- `/生活`、`/日记`
- 启动补偿、幂等、失败重试
- 验收：多日仿真通过；关掉开关后行为与现在一致

### Phase 2：接回聊天与主动消息（同时修复前两个问题）

- 静态作息段 + 动态生活上下文
- 主动消息机会化 + reason + `min_idle_hours` 新语义
- 回复风格采样 + 合并概率
- 情绪/精力联动
- 验收：主动消息可触发；回复以单条为主；提醒不受影响

### Phase 3：成长与打磨

- 从每日总结与最近行为中微调 `procrastination / night_owl`（带 clamp 与均值回归）
- 节假日命名（春节/国庆不同活动）
- 周计划/愿望清单
- 文档、示例人设、真人模型冒烟测试

**Phase 3 已落地（2026-12-07）：**

- 行为倾向不再改 `persona.yaml`，而是从最近 14 天的 `life_items` 与最近 7 天的 `sleep_delay_min` 计算有效值；基础人设只作为锚点，结果始终 clamp 在附近。
- `calendar.holiday_names` 把日期映射到「春节 / 国庆」等名称，`persona.yaml` 的 `routine.named_holidays` 提供对应作息；命名节日优先于普通节假日。
- 新增 `life_wishes` 表与 `/愿望` 命令；每日总结可以产出 0~2 条本周愿望，第二天计划会带上它们。
- 每日计划/总结提示词会注入有效行为倾向、命名节日和愿望清单；`/生活` 会显示学到的拖延/忘事/熬夜概率。

---

## 14. 验收标准（Definition of Done）

- [ ] 3 天仿真：每天 1 份计划、1 份总结；出现跳过、推迟、熬夜、起晚各至少 1 次
- [ ] 重启/重复 tick 不重复生成；离线不补发消息
- [ ] 模型失败时兜底，聊天、提醒完全不受影响
- [ ] 主动消息在仿真中可触发，且睡眠/免打扰/忙碌/刚聊完时不发
- [ ] 50 轮对话中 ≥50% 为单条消息，3 条以上 ≤15%
- [ ] 用户消息在「忙/睡」时仍即时回复，只是更短
- [ ] 人设包切换保留作息；`validate` 通过
- [ ] `/生活`、`/日记`、`/重载`、`/删除数据` 行为正确
- [ ] 现有测试全绿；新增测试可重复运行

---

## 15. 漏设计与需要拍板的事项（重点）

下面这些是前几轮讨论**没有覆盖**、但实现前必须定下来的点：

1. **锚点 vs 可拖延事项**：上班/上课/睡觉不能随机「跳过」，否则角色会显得不靠谱。随机只作用于家务、爱好、临时起意和时间漂移。
2. **多主人隐私**：生活日记会引用聊天内容。如果有多个 owner，绝不能把 A 的聊天写进给 B 的主动消息。建议 v1 只让 `primary_owner` 的聊天进入总结，其他 owner 只收提醒。
3. **离线补偿**：机器人关机不代表角色「死了」，但也不能凭空编 3 天生活。建议只补最近一天总结，中间留空，且绝不补发积压主动消息。
4. **精力单一事实来源**：现在 `state.py` 用固定睡眠窗口算精力。life 开启后必须用实际睡眠时长/`restedness`，否则会出现「熬夜但满血」的矛盾。
5. **提醒优先级**：提醒和用户承诺不能被「在忙/在睡」吞掉；life 的 `promise` 项也不能替代真实提醒。
6. **回复长短必须由每轮随机 + 状态共同决定**：如果只改 prompt，模型仍会回到 3 行；需要发送端合并概率兜底，否则生活系统反而会让回复更机械。
7. **删除的连锁范围**：删聊天记录是否连带删除由它生成的日记？建议「聊天」范围连带删除当天日记，「全部」清空 life 全部表。
8. **人设包 round-trip**：`dump_persona_yaml` 是硬编码字段，不加 `routine/temperament` 就会在切换人设时丢数据；模板与制作规范也要更新。
9. **计划生成时机与「起晚」的鸡生蛋问题**：wake_at 依赖昨天睡眠，计划又依赖 wake_at。必须先建 `life_days`（算 wake/sleep），再生成 items。
10. **入睡决策只掷一次**：不能每个 tick 都掷「要不要熬夜」，否则概率会累积成必然熬夜。放在 `sleep - 30min` 的固定决策点。
11. **均值回归**：连续熬夜/拖延需要衰减概率，否则长期运行会漂移到极端值。
12. **「找事做」的新颖性**：同一活动 7 天内去重；否则每天都是「打游戏/追番」。
13. **计划/summary 的模型能力**：计划用便宜模型即可；总结要像角色写的，需要 persona 语气。建议 `plan_model` 用 `memory_model`，`summary_model` 可单独配。
14. **Prompt 注入与预算**：生活上下文最多 2 行；作息表压缩成短 bullet；动态上下文增大后，`context_budget` 的 overhead 会增加，需要确认历史预算仍够。
15. **一致性防编造**：对话中只能引用 DB 里存在的计划/日记；允许无害润色，不允许新增「我今天去医院了」这类事实。
16. **「用户问你在干嘛」的处理**：忙碌时回答要短，不能说「我在开会」然后发一大段；这是最容易露馅的地方。
17. **节假日数据维护**：中国节假日有调休，必须支持 `holidays` + `makeup_workdays` 手动表；不要尝试农历推算。建议每年更新一次，缺失时退化为周末规则。
18. **时区**：`datetime.now()` 是服务器本地时间；如果部署在 VPS（UTC），作息会整体错位。建议 `life.timezone` 可选，默认系统时区，并在 `/生活` 显示时区。
19. **重启与 `/重载` 的并发**：计划/总结任务跨越 `/reload` 或 `/人设包 切换` 时，必须用 epoch/persona 校验丢弃过期结果；否则会把 A 角色的计划写到 B 角色。
20. **数据增长**：`life_items` 按 `retention_days` 清理；`life_summaries` 长期保留但可导出/删除；`life_memories` 设上限（如 200 条）。
21. **「拖延/忘事」的可见度**：不要每条回复都道歉或提「我又没做成」；只在相关语境提一次，否则比现在的固定 3 条更假。
22. **命令与调试**：至少要有 `/生活` 和 `/日记`，否则出问题时无法判断是「没触发」还是「触发了没发」。
23. **测试可重复性**：所有随机决策必须走注入的 `random.Random`；所有时间必须走注入的 `now_fn`；否则测试会随机挂。
24. **生活系统故障不能拖垮聊天**：life 后台任务要吞掉非取消异常；现有 `_proactive_loop` 对 `sqlite3.Error` 是重新抛出的，life 不要照抄。
25. **「今天」与「昨天」的边界**：熬夜到 2 点聊天，应算前一天；总结不要在 0 点把对话切成两半。

### 需要你拍板的默认值

| 决策 | 推荐 |
|---|---|
| 是否默认启用 life | 示例配置默认 `false`，验收通过后在你本地 `config.yaml` 设 `true` |
| 睡眠时收到消息 | 立即回复，但语气迷糊、句子短（不做延迟回复） |
| 多主人 | v1 只支持单主人；多主人时只用第一个 owner 的聊天做总结 |
| 删除范围 | 「聊天」连带删当天日记；「全部」清空 life 表 |
| 生活细节出现频率 | 每条回复最多 1 次；非必要不提 |
| 节假日数据 | 手动维护 `holidays/makeup_workdays`，可选附 2026-2027 中国节假日表 |
| 计划/总结模型 | 默认复用 `llm.memory_model`，可单独覆盖 |

---

## 16. 风险清单

- **最大的产品风险不是技术，是「假」**：如果角色频繁播报作息、每次都说「我刚在打游戏」，会比现在更不自然。缓解：上下文只给 1~2 行、规则明确「多数时候不提」、生活细节频率上限。
- **模型编造**：严格 JSON + 时间校验 + 内容边界 + 用户事实优先。
- **成本**：每天 2 次调用；用便宜模型；失败兜底不重试无限次。
- **数据一致性**：所有展示都从 DB 读；禁止多份状态。
- **长期漂移**：熬夜/拖延概率做均值回归与上限。
- **隐私**：日记引用聊天，删除与多主人隔离必须一起设计。
- **测试脆弱**：时钟/RNG 注入是硬性要求。
