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
python deploy.py
```

脚本会依次完成：

1. 创建虚拟环境并安装依赖。
2. 下载本地向量模型 bge-m3（量化 ONNX，约 560 MB）到 `models/bge-m3-onnx/`。
3. 下载 QQ 协议端 LLBot 到 `llbot/`。
4. **选择或导入标准人设包**（内置「大肥鱼」与「小鸟游六花」完整 RAG 示范包，也支持导入外部目录或 `.zip` 人设包），随后依次询问你的 QQ 号、DeepSeek API Key、JSON 输出方式、是否启用语义检索、识图与主动语音回复（若开启语音，可选择**云端 API** 仅填 API Key，或选择 **Fish-Speech / CosyVoice2 / GPT-SoVITS** 自动从 `hf-mirror` 镜像下载部署到本地 `tts_models/`），写入 `config.yaml`。
5. 检查环境并打印下一步。

之后执行 `python deploy.py run` 启动协议端、本地语音服务（若配置了 `tts.launch_cmd`）和机器人；重复执行不会重复启动已在运行的进程。其他子命令：`persona`（管理/校验/导入人设包）、`tts`（单独配置或切换语音方案）、`doctor`（只检查环境）、`model`（只补下载向量模型）。

只有跑测试才需要另外装 Ollama，部署和运行不需要。

也可以手动部署，见下面的章节。

## 功能特点

- **OneBot v11 反向 WebSocket**：对接任意 OneBot v11 协议端（部署脚本默认使用 LLBot），仅处理白名单 QQ 号的私聊；每条发送动作都等待协议端确认送达。
- **标准人设包（Persona Pack）与热重载**：内置「大肥鱼」与「小鸟游六花（含 9 篇设定考据 RAG）」标准人设包，并提供 [AGENT_PROMPT_人设卡制作规范.md](file:///I:/大肥鱼/personas/AGENT_PROMPT_人设卡制作规范.md) 让你用自己的 AI Agent 按模板定制任意角色（支持附带设定知识库、专属表情包与语音音色）；支持在部署阶段或私聊发送 `/人设包 切换 <ID>` 无损导入切换（隔离在 `_persona/` 子目录，不覆盖个人笔记与收藏表情包）。
- **双层持久记忆 + 语义向量检索**：
  - 短期记忆按会话切分携带最近多轮对话；长期记忆由后台自动整理、去重与更新，条数不设上限。
  - 语义检索支持两种来源：`provider: "local"` 在进程内用 ONNX 运行 bge-m3（不需要任何接口，也不需要另外装服务），`provider: "openai"` 调用 OpenAI 兼容的 `/embeddings` 接口。未开启时使用关键词检索。
- **本地知识库（RAG）**：把 UTF-8 编码的 `.md` / `.txt` 资料放入 `knowledge/` 目录，启动或发 `/知识库 重载` 自动增量切分建索引，聊到相关话题时自然召回。
- **多模态识图（Vision）**：下载 QQ 图片并校验格式，动图自动取首帧；支持 `direct`（主模型原生识图，如 `deepseek-flash`）和 `caption`（纯文本主模型 + 独立视觉模型转描述）两种模式。
- **情绪状态机**：持久化维护心情、精力、亲近度与内心独白，随作息时间和聊天内容自然起伏，发 `/状态` 可随时查看。
- **自主学习与成长 + 即时人设演进**：后台低频深度反思自动提炼成长特质、学习你们的表达习惯与专属梗，并合并精简长期记忆；聊天中明确提出的人设/互动要求会**即时永久记住并以最高优先级生效**，发 `/成长`、`/人设要求` 查看，用 `/删要求`、`/删成长`、`/删表达` 纠正。
- **前缀缓存友好布局**：System 只包含静态人设与成长档案，当前时间、情绪、召回的记忆与知识库拼接在最新一条消息开头，使「System + 历史对话」在多轮之间保持不变，充分利用接口的 Prompt Caching；短寒暄自动跳过检索，后台整理只对比最相关的 Top-K 条旧记忆。
- **智能表情包互动**：支持自动收藏你发来的表情包（开启识图时自动识别情绪与含义并打语义标签），也可把图片放入 `stickers/` 或发 `/偷图 开心` 手动收藏，聊天时由机器人按气氛精准配图。
- **拟人化主动语音回复（本地 TTS）**：对接本地开源语音服务（`GPT-SoVITS`、`Fish-Speech` 或 `CosyVoice2` 等 OpenAI 兼容接口），支持按当前情绪切换不同语气的参考音频；平时以文字为主，在合适气氛或主动问候/提醒时由机器人自主决定发语音，你明确说「发语音」时必发，也可发 `/语音 测试` 直接试听。
- **主动发消息**：到点日程提醒（自动从聊天提取或 `/提醒` 手动添加）与沉默超时问候（带免打扰时段、每日次数上限与「不打扰」冷却）；机器人离线期间错过的提醒在重新连接后汇总成一条消息告知。

## 出错时的行为

程序遇到任何错误（模型接口失败、模型输出不符合约定格式、协议端发送失败、配置错误等）都会立即终止并打印完整错误信息，不做静默降级或重试掩盖。需要长期运行时，请用进程守护工具（如 NSSM、Windows 计划任务或 systemd）在退出后自动重启。

## 手动部署

### 1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置 `config.yaml` 与 `persona.yaml`

复制 `config.example.yaml` 为 `config.yaml` 并编辑：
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

日志出现 `OneBot 客户端已连接` 即表示接通，用白名单里的 QQ 号私聊机器人即可。

## 私聊快捷命令（中文为主，兼容英文）

直接发送 `/使用菜单` 即可在 QQ 里查看完整功能列表：

| 分类 | 中文快捷命令 | 兼容英文 | 说明 |
| --- | --- | --- | --- |
| 菜单 | `/使用菜单`（`/菜单` `/帮助`） | `/help` | 列举所有常用功能 |
| 记忆 | `/记忆` | `/memory` | 查看所有长期记忆（含编号与向量状态） |
| 记忆 | `/记住 <内容>` | `/remember <内容>` | 手动添加一条长期记忆 |
| 记忆 | `/忘记 <编号>` | `/forget <编号>` | 删除指定编号的长期记忆 |
| 记忆 | `/整理记忆` | `/summarize` | 立即整理未归档对话与日程 |
| 记忆 | `/清空对话` | `/reset` | 清空短期上下文（未整理的对话仍会进入长期记忆） |
| 状态 | `/状态`（`/心情`） | `/status` | 查看当前心情、精力、亲近度与内心独白 |
| 成长 | `/成长` | `/growth` | 查看成长特质、学到的表达/梗与最近反思 |
| 成长 | `/反思` | `/reflect` | 立即触发一次深度反思与记忆精简 |
| 成长 | `/删成长 <编号>` / `/删表达 <编号>` | `/ungrowth` / `/unexpr` | 删除指定成长特质或表达习惯 |
| 成长 | `/人设要求` / `/加要求 <内容>` / `/删要求 <编号>` | `/rules` / `/addrule` / `/delrule` | 查看 / 添加 / 撤销用户明确要求的人设调整 |
| 提醒 | `/提醒 <YYYY-MM-DD HH:MM> <内容>` | `/remind` | 手动设定一条日程提醒 |
| 提醒 | `/提醒列表` / `/删提醒 <编号>` | `/reminders` / `/unremind` | 查看 / 删除待触发提醒 |
| 知识库 | `/知识库` / `/知识库 重载` / `/知识库 搜索 <词>` | `/kb list\|reload\|search` | 查看 / 重新索引 / 测试检索知识库 |
| 表情包 | `/表情包` / `/表情包 扫描` | `/sticker list\|scan` | 查看 / 重新扫描表情包目录 |
| 表情包 | `/偷图 <标签>` | `/steal <标签>` | 将你最近发给机器人的图片收藏为表情包 |
| 语音 | `/语音` / `/语音 测试 [内容]` | `/voice status\|test` | 查看语音配置状态 / 立即合成并试听语音 |
| 系统 | `/人设包` / `/人设包 切换 <ID> [称呼]` | `/pack list\|switch` | 查看可用标准人设包 / 免重启热切换角色与设定库 |
| 系统 | `/重载` | `/reload` | 热重载配置与人设（监听地址、鉴权与数据库路径需重启） |

## 测试

测试全部使用真实组件：本机 [Ollama](https://ollama.com) 提供的对话与识图模型、真实的 WebSocket 客户端扮演协议端、真实的 HTTP 图片服务器与公网图片，以及上面下载的本地 ONNX 向量模型。运行前需要启动 Ollama 并下载测试模型：

```powershell
ollama pull qwen2.5:3b
ollama pull bge-m3
ollama pull qwen2.5vl:3b
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

测试产生的数据库与文件都写在 `.test_work/` 目录下，不会触碰正式的 `data/` 目录。
