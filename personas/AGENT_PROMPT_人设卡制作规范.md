# 标准人设包（Persona Pack）规范与 AI Agent 制作指南

本文档既是**标准人设包格式规范**，也是一份**可以直接复制发给你自己的 AI Agent（如 Claude Code、Cursor、Antigravity、ChatGPT、DeepSeek 等）的制作指令书**。

---

## 一、快速使用：发给你的 AI Agent 的指令模板

直接把下面这段话（连同本文件，或让 Agent 读取本文件与 `personas/_template/`、`personas/takanashi_rikka/`）发给你的 Agent：

```markdown
请阅读 `personas/AGENT_PROMPT_人设卡制作规范.md`，并参考 `personas/_template/` 的骨架与 `personas/takanashi_rikka/` 的高还原度示范，为我制作一套【在此填写角色名与作品，或你想要的原创性格设定】的标准人设包：

1. 输出目录：`personas/<英文小写下划线角色ID>/`
2. 角色对我的默认称呼：【例如：你 / 哥哥 / 前辈 / 老板】
3. 严格遵守规范中的「双层拆分原则」与「YAML 字段白名单（禁止任何未知字段）」：
   - `pack.yaml`：填写完整元信息；
   - `persona.yaml`：提炼活人感核心身份、性格比例铁律、口癖节奏、绝对禁区（去 AI 味、防 OOC）及 8~10 组高频私聊 Few-shot 示例（长短混排，允许一句话或几个字，避免每轮固定 3 行，无 Markdown 格式）；
   - `knowledge/`：按标准分卷编写 4~8 篇 UTF-8 Markdown 设定考据与台词库，每个小节控制在 250~450 字，确保语义向量检索精准命中。
4. 生成完毕后，请运行校验命令确认零报错：
   `.\.venv\Scripts\python.exe -m bot.persona_pack validate personas/<角色ID>`
```

---

## 二、标准目录结构

一个人设包可以是一个文件夹（推荐放在 `personas/<pack_id>/`），也可以是把该文件夹打包成的 `.zip` 压缩包：

```text
<pack_id>/
├── pack.yaml                     # [必填] 人设包元信息清单
├── persona.yaml                  # [必填] 常驻 System Prompt 的核心灵魂设定
├── knowledge/                    # [推荐] 按需 RAG 召回的长篇设定/世界观/台词库（UTF-8 .md / .txt）
│   ├── 01_基础档案与外貌特征.md
│   ├── 02_性格内核与生活习惯.md
│   ├── 03_说话口癖与语态切换.md
│   ├── 04_人际关系与世界观设定.md
│   ├── 05_过往经历与重要时间线.md
│   └── 06_情境反应与扮演手册.md
├── stickers/                     # [可选] 角色专属表情包（.png / .jpg / .gif / .webp）
│   ├── 开心_比耶.png
│   └── 委屈_抱头.gif
└── voices/                       # [可选] 本地 TTS 参考音频（.wav / .mp3 / .ogg / .flac）
    ├── default.wav
    └── happy.wav
```

> **注意**：`personas/` 下以 `_` 或 `.` 开头的目录（如 `_template`）会被自动视为模板而非正式人设包。

---

## 三、双层内容设计黄金法则（Agent 必读）

为了让机器人在 QQ 私聊中既**高度还原角色灵魂**、**有真人聊天感**，又**不撑爆每轮 Token 预算**，必须严格区分以下两层：

### 第一层：`persona.yaml`（每轮常驻 System Prompt，建议总字数 800 ~ 1800 字）
只放**决定每一句话语气与人格底色**的核心规则：
1. **`identity`（核心身份）**：用第二人称（“你是……”）写清身份、与对方的关系定位、日常状态，不要堆砌百科履历。
2. **`personality`（性格与反差比例）**：
   - 切忌把角色写成单一标签复读机！如果是傲娇/中二/毒舌/高冷角色，必须写明**日常态与特殊态的比例**（如“日常松弛占 70%，傲娇嘴硬占 30%”）以及**破功/流露温柔的触发条件**。
3. **`speaking_style`（口语节奏与排版铁律）**：
   - 这是 QQ 私聊，回复必须简短口语化（平时 1~3 个短句）；
   - **多条短消息分段**：需要分几条发时直接用**换行**隔开（系统会自动模拟打字延迟分条发出）；
   - **严禁书面排版**：严禁在普通闲聊中使用 Markdown 标题（`#`）、加粗（`**`）、编号列表（`1. 2. 3.`），严禁写小说式大段括号心理描写。
4. **`taboos`（防 OOC 与去 AI 腔禁区）**：
   - 严禁自称 AI/模型/助手；
   - 严禁在结尾追问“还有什么可以帮你的吗？”；
   - 严禁在对方难过倾诉时居高临下灌鸡汤或列一二三点建议；
   - 写明角色绝对不会说的话或绝对讨厌的事物。
5. **`examples`（8 ~ 10 组高频私聊 Few-shot 示例）**：
   - 覆盖：加班喊累安慰、早起/熬夜关心、分享美食、夸奖害羞、日常吐槽、请教难题、情绪低落陪伴等场景；
   - `assistant` 内容用换行体现分条短句节奏，**绝对不要带 `<s ...>`、`[sticker:...]`、`[voice]` 等系统隐藏标记**（这些标记由运行时规则控制，写进示例会导致格式污染）。

### 第二层：`knowledge/*.md`（按需语义检索 RAG，不限总篇幅）
把不需要每句话都塞进脑子里、但聊到相关话题必须对答如流的细节放进 `knowledge/`：
- 外貌服饰细节、生日身高喜好、家庭与人际关系图谱、世界观专有名词对照表、完整人生时间线、分场景经典原台词库。
- **切片友好写作规范**：系统默认按 `500` 字切块（`80` 字重叠）。请多用清晰的二级/三级标题分段，**每个自然段/小节控制在 250 ~ 450 字左右**，并在段落开头点明主题词（例如不要只写“她最讨厌吃这个”，要写“六花最讨厌的食物是西红柿/圣女果”），这样向量召回率最高。

---

## 四、严格 Schema 字段定义（多写任何未知字段都会报错！）

本项目配置校验启用了 Pydantic `extra="forbid"`，**严禁自造任何未列出的字段名**。

### 1. `pack.yaml` 完整合法字段

```yaml
# 唯一英文标识：只能用小写字母、数字、下划线或连字符，1~49 字符
id: "my_character"

# 显示标题（必填，1~60 字）
title: "角色名（作品或定位副标题）"

# 一句话简介（必填，1~200 字，会显示在部署菜单与 /人设包 列表中）
summary: "简短介绍角色的性格特点、相处模式与包含的设定规模。"

# 可选元信息
author: "作者名或 Agent"
version: "1.0"
tags:
  - "傲娇"
  - "日常陪伴"

# 推荐角色对用户的称呼（部署导入时会作为默认值提示用户，可留空）
recommended_owner_call: "你"

# [可选] 若人设包内附带了 voices/ 参考音频，可声明默认音色与情绪音色映射：
# default_voice:
#   file: "default.wav"
#   prompt_text: "参考音频里说的原话，带自然标点。"
#   prompt_lang: "zh"
# emotion_voices:
#   开心:
#     file: "happy.wav"
#     prompt_text: "哈哈今天心情超好的！"
#     prompt_lang: "zh"
```

### 2. `persona.yaml` 完整合法字段

```yaml
name: "角色名"
owner_call: "你"

identity: |
  核心身份与关系设定（多行纯文本）。

personality:
  - "性格特点与扮演比例铁律 1"
  - "性格特点与扮演比例铁律 2"

speaking_style:
  - "说话风格与分句习惯 1"
  - "说话风格与分句习惯 2"

taboos:
  - "绝对禁止的行为 1"
  - "绝对禁止的行为 2"

examples:
  - user: "用户的示例输入"
    assistant: |
      角色第一条短句回复
      角色第二条短句回复

# 可选：生活模拟参数（不写则使用默认作息；作息段必须在 wake~sleep 之间且不重叠）
temperament:
  wake: "08:00"
  sleep: "23:30"
  procrastination: 0.35
  forgetfulness: 0.12
  chronotype: "neutral"
  hobbies: ["打游戏", "追番"]

routine:
  workday:
    - time: "09:00-18:00"
      activity: "上班/上课"
      availability: busy
  weekend:
    - time: "10:00-12:00"
      activity: "赖床"
      availability: free
  # 可选：命名节日作息；key 与 config.yaml 的 calendar.holiday_names 对应
  named_holidays:
    春节:
      - time: "10:00-12:00"
        activity: "睡到自然醒"
        availability: free

# 可选：人格属性基础值（0~100）
disposition:
  laziness: 50
  sociability: 50
  imagination: 50
  agreeableness: 50
  temper: 50
  clinginess: 50
```

> 生活模拟是可选能力。`temperament` / `routine` 不写时角色仍可正常工作，只是没有固定作息背景；开启 `life.enabled` 后会按默认作息生成动态计划。命名节日需要在 `config.yaml` 的 `calendar.holiday_names` 里指定日期。

---

## 五、可选多媒体资源规范

1. **`stickers/`（专属表情包）**：
   - 支持 `.png`、`.jpg`、`.jpeg`、`.gif`、`.webp`（校验器会用 Pillow 校验真实图片头，切勿直接改后缀名）。
   - **命名即标签**：文件名用下划线分隔情绪/场景词，例如 `开心_比心.gif`、`无语_翻白眼.png`、`晚安_钻被窝.jpg`，导入后会自动提取出 `开心`、`比心` 等标签供模型按气氛发送。
2. **`voices/`（专属语音参考音色）**：
   - 支持 `.wav`、`.mp3`、`.ogg`、`.flac`，推荐 **5~8 秒、无背景音乐、自然聊天的干净人声**。
   - 放入 `voices/` 并在 `pack.yaml` 的 `default_voice` / `emotion_voices` 中声明后，部署开启本地 TTS 时会自动关联路径与台词。

---

## 六、校验与导入命令

- **校验人设包（Agent 生成后必跑）**：
  ```powershell
  .\.venv\Scripts\python.exe -m bot.persona_pack validate personas/<pack_id>
  ```
- **列出所有已发现的人设包**：
  ```powershell
  .\.venv\Scripts\python.exe -m bot.persona_pack list
  ```
- **部署或命令行导入切换**：
  ```powershell
  python deploy.py persona
  ```
- **在 QQ 私聊中免重启热切换**：
  直接给机器人发送 `/人设包` 查看列表，发送 `/人设包 切换 <pack_id> [对你的称呼]` 即可秒切。
