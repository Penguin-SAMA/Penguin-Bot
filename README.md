# 轻量个人 QQ 机器人

一个只供个人私聊使用的轻量 QQ 机器人，融合了 **AstrBot**（简洁的 OneBot v11 接入、OpenAI 兼容模型与知识库 RAG）与 **MaiBot**（拟人化人设、消息防抖聚合、分段打字节奏、情绪状态机、表情包互动、主动消息与持久记忆）的核心设计理念，单进程 + 单 SQLite 文件即可运行。

## 一键部署

### 方式一：新机器远程一键下载 + 部署（PowerShell）

- **已登录 `gh` CLI 的机器**：
  ```powershell
  gh api repos/Penguin-SAMA/Penguin-Bot/contents/install.ps1 -H "Accept: application/vnd.github.raw" | iex
  ```
- **任意 Windows 机器（使用只读 GitHub Token，无需先装 Git）**：
  ```powershell
  $env:GITHUB_TOKEN="你的GitHub只读Token"; irm https://raw.githubusercontent.com/Penguin-SAMA/Penguin-Bot/main/install.ps1 -Headers @{Authorization="Bearer $env:GITHUB_TOKEN"} | iex
  ```
  > 若将来将仓库设为 Public，直接执行 `irm https://raw.githubusercontent.com/Penguin-SAMA/Penguin-Bot/main/install.ps1 | iex` 即可。

### 方式二：已克隆项目后本机一键部署

在装有 Python 3.11 以上版本的 Windows 上执行：

```powershell
python deploy.py setup
```

首次安装只问最基本几项：准备 Python 环境、白名单 QQ 号、对话模型（默认 DeepSeek），以及语音、识图、语义向量检索要不要开；其余参数使用默认值，直接回车即可。重新执行向导会用当前配置作为默认值；想细调温度、Token 预算、限额等参数，直接编辑 `config.yaml`。

1. 执行 `python deploy.py run`，按下文「扫码登录 QQ」完成 LLBot 登录和 OneBot 11 插件配置。已有自管协议端时，在 `setup`、`run` 和 `doctor` 命令后加 `--no-llbot`。
2. 看到 `OneBot 客户端已连接` 后，从白名单 QQ 向机器人发 `/使用菜单`。收到菜单说明 QQ 通路已打通，这一步不请求模型。
3. 再发一条普通文字，例如「你好」。收到生成的回复才算首聊成功。

`python deploy.py doctor` 会区分配置、Bot 监听及 OneBot 连接；检查发现阻断项时返回非零。默认不请求模型；可用 `python deploy.py doctor --probe-model` 单独检查配置的对话模型，这会发起一次可能计费的调用。

首聊成功后仍可单独调整：`python deploy.py model` 补下载本地向量模型；`python deploy.py tts` 单独修改语音方案；停机时可用 `python deploy.py persona` 导入人设包，在线时用 `/人设包 切换`。语音、识图等运行配置修改后可发 `/重载`。使用云端模型时，部署和运行无需安装 Ollama。

### 更新已有配置 / 启用新功能

生活模拟与人格属性默认关闭，避免更新后悄悄增加后台模型调用和聊天行为变化。已经有 `config.yaml` 的用户不需要重跑完整 `setup`。

**最简单：直接在 QQ 里发**：

```text
/功能
/功能 开启 生活
/功能 开启 人格
/功能 开启 全部
```

`/功能` 会显示当前开关；开启/关闭会自动修改 `config.yaml`（保留注释，先备份为 `config.yaml.bak`）并立即生效，不需要命令行。

想用命令行时：

```powershell
python deploy.py features
```

这个向导会把新版本缺失的配置字段补进现有的 `config.yaml`，然后询问是否启用生活模拟与人格属性；选「否」也会补全字段，之后随时可以再运行一次修改。也可以手动在 `config.yaml` 顶层加：

```yaml
life:
  enabled: true

personality:
  enabled: true
```

改完重启机器人，或在 QQ 里发送 `/重载` 后生效。旧数据库会在启动时自动创建新表，不会清空已有的对话、记忆或人设数据。启动日志里如果看到「新功能未启用」，按提示运行 `python deploy.py features` 或发送 `/功能 开启 生活` 即可。

功能开关由 [`bot/features.py`](bot/features.py) 的 `FEATURES` 注册表统一驱动：以后加新功能，只需登记一条 `FeatureSpec`（配置段、显示名、别名、命令、是否需要重启、运行时应用方式），`/功能` 与 `python deploy.py features` 会自动识别，不需要再改命令或部署脚本。

### 自动更新

每次执行 `python deploy.py run`（包括双击桌面快捷方式）或直接运行 `main.py`，都会先检查 GitHub 上的 `Penguin-SAMA/Penguin-Bot` 有没有新提交，然后正常启动。**不需要 GitHub 账号，也不需要安装 git**：

- `git clone` 安装：`git fetch` + `git pull --ff-only`，保留提交历史；要求 `main` 分支、工作区干净、能 fast-forward。
- 压缩包安装（没有 `.git`，例如用 `install.ps1` 一键下载的）：匿名下载 GitHub 上最新的 zip 包，与本地逐文件对比后替换有变化的代码与文档，不需要任何账号。

压缩包更新**只覆盖代码与文档**，以下个人内容永远不动：`config.yaml`、`persona.yaml`、`data/`（数据库、备份）、`knowledge/`、`stickers/`、`personas/`、`.venv/`、`models/`、`llbot/`、`tts_models/`。被替换的旧文件会先备份到 `data/update_backup/<时间>/`。

离线、仓库不可匿名访问（例如以后改成私有）、本地有改动等情况只会打印一行提示，不会阻塞启动；机器人正在运行时不会改动代码。更新后若 `requirements.txt` 有变化会自动补装依赖。想跳过检查可用 `python deploy.py run --no-update` 或设置环境变量 `PENGUIN_BOT_SKIP_UPDATE=1`；想随时手动检查：`python deploy.py update`。如果仓库是私有的，可设置 `GITHUB_TOKEN` 环境变量（只读权限即可）。

### 桌面快捷启动

`setup` 的最后一步会询问是否在桌面创建「启动 Penguin-Bot.bat」，双击它即可运行 `python deploy.py run`，不需要再打开文件夹和终端。脚本里的项目路径取自你本机的实际安装位置（支持带空格、中文的路径），并会检查项目和 `.venv` 是否还在，缺失时窗口保留提示而不是闪退。

- 把整个项目文件夹搬到别处后，下次用任意方式启动一次（例如重新运行 `setup` 或 `deploy.py run`），桌面快捷方式会自动改写成新路径；
- 你手动删掉桌面文件后不会被强行重建；想重建就重新执行一次 `setup`。

也可以手动部署，见下面的章节。

## 功能特点

- **OneBot v11 反向 WebSocket**：对接兼容的 OneBot v11 协议端（部署脚本默认使用 LLBot），仅处理白名单 QQ 号的私聊；每条发送动作等待协议端确认，不等同于最终收件回执。
- **标准人设包（Persona Pack）与热重载**：内置「大肥鱼」与「小鸟游六花」标准人设包，并提供[人设卡制作规范](personas/AGENT_PROMPT_人设卡制作规范.md)。发送 `/人设包 切换 <ID>` 热切换，不覆盖个人笔记与收藏表情包。默认共享已有记录；设置 `memory.persona_scope: isolated` 可让每个角色分别保存对话、长期记忆和成长，原记录保留在共享模式。提醒继续按 QQ 账号保留。音色使用情况见切换回执。
- **双层持久记忆 + 语义向量检索**：
  - 短期记忆按会话切分携带最近多轮对话；长期记忆由后台自动整理、去重与更新，条数不设上限。
  - 语义检索支持两种来源：`provider: "local"` 在进程内用 ONNX 运行 bge-m3（不需要任何接口，也不需要另外装服务），`provider: "openai"` 调用 OpenAI 兼容的 `/embeddings` 接口。未开启时使用关键词检索。
- **本地知识库（RAG）**：把 UTF-8 编码的 `.md` / `.txt` 资料放入 `knowledge/` 目录，启动或发 `/知识库 重载` 自动增量切分建索引，聊到相关话题时自然召回。
- **多模态识图（Vision）**：下载 QQ 图片并校验格式，动图自动取首帧；支持 `direct`（主模型原生识图，如 `deepseek-flash`）和 `caption`（纯文本主模型 + 独立视觉模型转描述）两种模式。
- **情绪状态机**：持久化维护心情、精力、亲近度与内心独白，随作息时间和聊天内容自然起伏，发 `/状态` 可随时查看。
- **自主学习与成长 + 即时人设演进**：后台低频深度反思自动提炼成长特质、学习你们的表达习惯与专属梗，并合并精简长期记忆；聊天中明确提出的人设/互动要求会**即时永久记住并以最高优先级生效**，发 `/成长`、`/人设要求` 查看，用 `/删要求`、`/删成长`、`/删表达` 纠正。
- **前缀缓存友好布局**：System 只包含静态人设与成长档案，当前时间、情绪、召回的记忆与知识库拼接在最新一条消息开头，使「System + 历史对话」在多轮之间保持不变，充分利用接口的 Prompt Caching；短寒暄自动跳过检索，后台整理只对比最相关的 Top-K 条旧记忆。
- **智能表情包互动**：支持自动收藏你发来的表情包（开启识图时自动识别情绪与含义并打语义标签），也可把图片放入 `stickers/` 或发 `/偷图 开心` 手动收藏，聊天时由机器人按气氛精准配图。
- **拟人化主动语音回复（TTS）**：对接本地语音或云端 API，支持按情绪选择参考音频。平时以文字为主；启用后可以说「发语音」请求语音，或用 `/语音 测试` 直接试听。
- **主动发消息**：到点日程提醒（自动从聊天提取或 `/提醒` 手动添加）与生活事件驱动的问候（带免打扰时段、每日次数上限与「不打扰」冷却）；问候会结合角色此刻在做什么，不再只靠固定沉默计时。机器人离线期间错过的提醒在重新连接后汇总成一条消息告知。
- **拟人化生活模拟（可选）**：角色有自己的作息、今日计划和后台睡前日记；会拖延、偶尔忘事、熬夜和起晚，空闲时也会自己找点事做。行为倾向（拖延/忘事/熬夜概率）会从最近两周的实际执行里缓慢学习，但始终受基础人设约束。支持工作日/周末/节假日以及「春节」「国庆」这类命名节日作息，并维护每周愿望清单。开启 `life.deep_sleep_enabled` 后，角色睡着且时间在 `deep_sleep_start`～`deep_sleep_end` 之间（默认 01:00–06:00）时不回复私聊，消息照常记入对话；命令仍可用。计划与日记只保存在本地，不会主动发到对话框；发 `/生活` 查看今天，`/日记` 查看总结，`/愿望` 管理愿望。
- **回复长短更接近真人**：每轮随机选择「一句话 / 短两句 / 自然分条 / 只回几个字」，并会按忙碌、困倦和心情调整；即使模型写了多行，也有概率合并成一条发送，不再固定拆成 3~4 条。
- **人格属性（完整）**：每个角色有 6 个 0~100 的慢变量（懒惰、外向、想象力、温和、脾气、黏人），会随日常行为与聊天缓慢变化，并影响语气、回复长短和生活习惯；`/人格` 查看属性、MBTI、怒气与最近变化。懒惰高时会真的更容易翘课/拖作业、起晚；外向/黏人会提高主动消息概率；每日总结也会小幅调整属性。生气时角色会冷淡、回复变短、暂停主动问候，需要你哄/道歉才会恢复。

## 出错时的行为

无效的启动配置或 SQLite 存储错误会退出并记录错误。运行中，一次模型请求、表情下载、语音合成或发送失败不会让机器人下线。语音合成失败会改发文字；对已经发出但未得到 OneBot 确认的动作，不自动重发。后台整理失败不推进处理进度。

## 手动部署

### 1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置 `config.yaml` 与 `persona.yaml`

`setup` 生成的 `config.yaml` 自带完整注释；也可以直接复制 `config.example.yaml` 为 `config.yaml` 再编辑。`deploy.py` 每次改写配置时都会保留这份注释模板（值会更新，注释不丢），注释的唯一来源是 `config.example.yaml`：
- `onebot.owner_qq`：填入你自己的 QQ 号（必填，至少一个）。
- `llm`：填入大模型的 `api_key`、`base_url`、`model`；`json_mode` 按接口能力选择（DeepSeek 用 `json_object`，OpenAI / Ollama 用 `json_schema`）。
- `embedding`（可选）：启用语义向量检索。用本地模型时设 `provider: "local"` 并先用 `python deploy.py model` 下载模型；用接口时设 `provider: "openai"` 并填入 Embedding 模型。
- `vision`（可选）：主模型支持看图时用 `mode: "direct"`；主模型是纯文本模型时用 `mode: "caption"` 并填入视觉模型。

配置文件中出现未知字段或取值不合法时，程序启动即报错并指出具体字段。

### 3. 准备 QQ 协议端

机器人只对接 OneBot v11，需要自备协议端：

- **LLBot**（推荐，仍在活跃维护，自带 QQ 协议实现，不需要另外装 QQ 客户端）：从 [Releases](https://github.com/LuckyLilliaDev/LuckyLilliaBot/releases) 下载 `LuckyLillia-CLI-win-x64.zip` 解压到 `llbot/`，或直接运行 `python deploy.py setup` 让脚本代劳。
- 其他兼容 OneBot v11 的实现同样可用，按各自文档把反向 WebSocket 指向 `ws://127.0.0.1:8080/onebot/v11/ws`。

### 4. 扫码登录 QQ

1. 启动协议端：`llbot\LuckyLillia.exe --plugin @luckylillia-dev/plugin-nt-protocol --ntqq-mode=direct`
   - `--ntqq-mode=direct` 表示用纯协议登录，不需要安装 QQ 客户端。
2. 首次启动会自动下载 Node.js 与协议端本体，随后在 <http://127.0.0.1:3080> 提供网页控制台。
3. 在控制台填入 Auth Token（在 <https://auth.luckylillia.com> 获取）。
4. 在登录页用手机 QQ 扫描二维码，登录机器人要用的那个 QQ 号。
5. 在「插件」里安装 OneBot 11，添加一条**反向 WebSocket** 连接，地址 `ws://127.0.0.1:8080/onebot/v11/ws`，消息格式选 `array`，Token 与 `config.yaml` 的 `onebot.access_token` 保持一致（未填则留空）。

### 5. 启动机器人

```powershell
.\.venv\Scripts\python.exe main.py
```

直接运行 `main.py` 也会先检查 GitHub 更新；有更新时拉取并自动重启一次。

日志出现 `OneBot 客户端已连接` 后，先发 `/使用菜单` 测试 QQ 通路，再发普通文字测试模型回复。

## 私聊快捷命令（中文为主，兼容英文）

直接发送 `/使用菜单` 即可在 QQ 里查看完整功能列表：

| 分类 | 中文快捷命令 | 兼容英文 | 说明 |
| --- | --- | --- | --- |
| 菜单 | `/使用菜单`（`/菜单` `/帮助`） | `/help` | 列举所有常用功能 |
| 记忆 | `/记忆 [页码]` | `/memory [页码]` | 分页查看长期记忆（含编号与向量状态） |
| 记忆 | `/记住 <内容>` | `/remember <内容>` | 手动添加一条长期记忆 |
| 记忆 | `/忘记 <编号>` | `/forget <编号>` | 删除指定编号的长期记忆 |
| 记忆 | `/整理记忆` | `/summarize` | 立即整理未归档对话与日程 |
| 记忆 | `/清空对话` | `/reset` | 清空短期上下文（未整理的对话仍会进入长期记忆） |
| 数据 | `/删除数据 <历史\|记忆\|全部>` → `/确认删除 <码>` | `/delete-data <chat\|memory\|all>` → `/confirm-delete <码>` | 先预览，再删除当前 QQ、当前记录模式下选中的本地数据 |
| 数据 | `/数据说明` | `/privacy` | 查看本地保存和模型服务接收的数据范围 |
| 状态 | `/状态`（`/心情`） | `/status` | 查看当前心情、精力、亲近度与内心独白 |
| 生活 | `/生活`（`/今天`） | `/life` | 查看角色今天的作息、计划与完成情况；`/生活 重试` 可重置卡住的任务 |
| 生活 | `/日记 [昨天\|YYYY-MM-DD]` | `/diary [yesterday\|date]` | 查看角色睡前写的后台生活总结 |
| 生活 | `/愿望` / `/愿望 加 <内容>` / `/愿望 完成 <编号>` / `/愿望 删 <编号>` | `/wishes [add\|done\|del]` | 查看和管理角色的每周愿望清单 |
| 人格 | `/人格`（`/属性`） / `/人格 重置` | `/personality [reset]` | 查看/重置角色人格属性、MBTI 与最近变化 |
| 功能 | `/功能` / `/功能 开启\|关闭 <功能名或全部>` | `/features` | 查看或开关功能（自动改配置，无需命令行） |
| 成长 | `/成长` | `/growth` | 查看成长特质、学到的表达/梗与最近反思 |
| 成长 | `/反思` | `/reflect` | 立即触发一次深度反思与记忆精简 |
| 成长 | `/删成长 <编号>` / `/删表达 <编号>` | `/ungrowth` / `/unexpr` | 删除指定成长特质或表达习惯 |
| 成长 | `/人设要求` / `/加要求 <内容>` / `/删要求 <编号>` | `/rules` / `/addrule` / `/delrule` | 查看 / 添加 / 撤销用户明确要求的人设调整 |
| 提醒 | `/提醒 <YYYY-MM-DD HH:MM> <内容>` | `/remind` | 手动设定一条日程提醒 |
| 提醒 | `/提醒列表` / `/删提醒 <编号>` | `/reminders` / `/unremind` | 查看 / 删除待触发提醒 |
| 提醒 | `/主动问候 [开启\|关闭]` | `/greetings [on\|off]` | 只控制给当前 QQ 的闲聊问候，不影响提醒 |
| 知识库 | `/知识库` / `/知识库 重载` / `/知识库 搜索 <词>` | `/kb list\|reload\|search` | 查看 / 重新索引 / 测试检索知识库 |
| 表情包 | `/表情包` / `/表情包 扫描` | `/sticker list\|scan` | 查看 / 重新扫描表情包目录 |
| 表情包 | `/偷图 <标签>` | `/steal <标签>` | 将你最近发给机器人的图片收藏为表情包 |
| 语音 | `/语音` / `/语音 测试 [内容]` | `/voice status\|test` | 查看语音配置状态 / 立即合成并试听语音 |
| 系统 | `/人设包` / `/人设包 切换 <ID> [称呼]` | `/pack list\|switch` | 查看可用标准人设包 / 免重启热切换角色与设定库 |
| 系统 | `/重载` | `/reload` | 热重载配置与人设（监听地址、鉴权与数据库路径需重启） |

## Token 用量与上下文预算

普通聊天默认按 6000 / 10000 个估算文本 Token 分配上下文；长消息或识别到的追问使用较大的预算。始终保留人设、本轮输入和可用的最近 3 个历史轮次；分层召回的核心画像和首条命中知识也不因预算被丢弃，但完全重复的文本只保留一份。预算不足时优先收缩更早的历史和次选资料。预算不含图片，是软上限，不改变使用的模型、最大输出长度或后台任务频率。

如果想对照原来行为，在 `config.yaml` 的 `optimization` 下设置 `enable_context_budget: false`，然后发送 `/重载`。这只关闭普通聊天的去重和预算；用量日志仍保留。

在运行日志中搜索 `model_usage`，可按任务查看模型、服务主机名、耗时、请求状态，以及服务返回的输入、输出、缓存命中和推理 Token。日志不包含聊天正文、向量检索原文或密钥。服务没返回的字段是 `null`，不等于零。本地预算不是账单，实际节省还取决于会话、缓存命中和服务计价。

## 数据保留

对话、长期记忆等保存在配置的 SQLite 数据库中。使用远程对话模型时，当前消息、部分历史以及召回的资料会发往该模型服务；启用识图、远程语义检索或云语音后，对应图片或文本会发往配置的服务。

开启生活模拟后，当天计划、聊天摘要会发给所用模型用于生成计划和睡前日记；日记、计划、生活记忆和愿望只保存在本地，不会主动发到对话框。人格属性、变化日志与怒气状态也只保存在本地。`/删除数据 历史` 会清理由聊天生成的生活日记、角色记忆、愿望以及当前用户的怒气状态；`/删除数据 全部` 会清空当前角色的全部生活数据、人格属性与关系状态。

`/清空对话` 只重置会话，不删除文件中的历史。`/删除数据` 会预览当前范围的对话、记忆及随历史保存的反思摘要，确认后删除预览时的本地记录；不删除提醒、成长条目、其他角色的数据、备份、日志或平台副本。只删记忆但保留原始对话，后续可能再次从原文提取相似记忆。

## 测试

无需模型服务即可检查部署及 QQ 运行逻辑：

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_deploy tests.test_updater tests.test_runtime tests.test_persona_activation tests.test_scoped_memory tests.test_life tests.test_life_runtime tests.test_personality tests.test_personality_runtime
```

完整集成测试使用本机 [Ollama](https://ollama.com)、WebSocket 测试协议端、公网测试图片和本地 ONNX 模型。运行前需启动 Ollama 并下载测试模型：

```powershell
ollama pull qwen2.5:3b
ollama pull bge-m3
ollama pull qwen2.5vl:3b
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

测试产生的数据库与文件都写在 `.test_work/` 目录下，不会触碰正式的 `data/` 目录。
