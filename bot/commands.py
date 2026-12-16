"""QQ command names, help and runtime gate policy share one catalogue."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    name: str
    aliases: tuple[str, ...]  # First alias is the one shown in the menu.
    arguments: str
    help: str
    exclusive: bool = False


GROUPS = (
    ("🧠 记忆管理", (
        Command("/memory", ("/记忆", "/长期记忆"), "[页码]", "分页查看长期记忆"),
        Command("/remember", ("/记住",), "<内容>", "手动记住一条信息"),
        Command("/forget", ("/忘记", "/删记忆"), "<编号>", "删除指定记忆"),
        Command("/summarize", ("/整理记忆", "/总结记忆"), "", "立即总结未归档对话"),
        Command("/reset", ("/清空对话", "/重置对话"), "", "清空短期上下文，未整理的对话仍会进入长期记忆"),
        Command("/delete-data", ("/删除数据",), "<历史|记忆|全部>", "预览本地删除范围"),
        Command("/confirm-delete", ("/确认删除",), "<码>", "确认预览中的删除"),
        Command("/privacy", ("/数据说明",), "", "查看保存及发送到模型的数据范围"),
    )),
    ("🌱 心情与自主成长", (
        Command("/status", ("/状态", "/心情"), "", "查看当前心情、精力与内心独白"),
        Command("/life", ("/生活", "/今天"), "", "查看角色今天的作息、计划与完成情况"),
        Command("/diary", ("/日记",), "[昨天|日期]", "查看睡前写的生活总结"),
        Command("/wishes", ("/愿望", "/愿望清单"), "[加|完成|删 <内容或编号>]", "查看和管理每周愿望清单"),
        Command("/personality", ("/人格", "/属性"), "[重置]", "查看人格属性、MBTI 与最近变化"),
        Command("/features", ("/功能", "/功能开关"), "[开启|关闭 <功能>]", "查看或开关功能", exclusive=True),
        Command("/growth", ("/成长", "/成长档案"), "", "查看成长特质、学到的梗与反思"),
        Command("/reflect", ("/反思", "/深度反思"), "", "立即触发深度反思与记忆精简"),
        Command("/rules", ("/人设要求",), "", "查看当前人设调整"),
        Command("/addrule", ("/加要求",), "<内容>", "添加人设调整"),
        Command("/delrule", ("/删要求",), "<编号>", "删除人设调整"),
        Command("/ungrowth", ("/删成长",), "<编号>", "删除成长条目"),
        Command("/unexpr", ("/删表达", "/删梗"), "<编号>", "删除表达习惯"),
    )),
    ("⏰ 日程提醒", (
        Command("/remind", ("/提醒", "/设提醒"), "<YYYY-MM-DD HH:MM> <内容>", "设定定时提醒"),
        Command("/reminders", ("/提醒列表", "/看提醒"), "", "查看待触发的提醒"),
        Command("/unremind", ("/删提醒", "/取消提醒"), "<编号>", "取消指定提醒"),
        Command("/greetings", ("/主动问候",), "[开启|关闭]", "管理个人闲聊问候，不影响提醒"),
        Command("/proactive-status", ("/主动状态",), "", "查看主动问候条件、冷却和最近结果"),
    )),
    ("📚 知识库、表情包与语音", (
        Command("/kb", ("/知识库",), "[重载|搜索 <词>]", "查看、刷新或搜索已索引文档", exclusive=True),
        Command("/sticker", ("/表情包",), "[扫描]", "查看或刷新可用表情标签"),
        Command("/steal", ("/偷图", "/收藏表情"), "<标签>", "收藏刚发的图片为表情包"),
        Command("/voice", ("/语音",), "[测试 [内容]]", "查看语音状态或试听"),
    )),
    ("⚙️ 系统与人设包", (
        Command("/pack", ("/人设包", "/切换人设"), "[切换 <ID或本地> [称呼]]", "查看或热切换人设包", exclusive=True),
        Command("/persona", ("/人设检查",), "", "校验本地原稿，不切换活动人设"),
        Command("/reload", ("/重载", "/重载配置"), "", "热重载配置与人设", exclusive=True),
        Command("/help", ("/使用菜单", "/菜单", "/帮助"), "", "显示本菜单（同时兼容英文指令）"),
    )),
)

COMMANDS = {cmd.name: cmd for _, group in GROUPS for cmd in group}
COMMAND_ALIASES = {alias: cmd.name for cmd in COMMANDS.values() for alias in cmd.aliases}


def normalize_command(text: str) -> tuple[str, str]:
    parts = text.strip().split(maxsplit=1)
    if not parts:
        return "", ""
    name = parts[0].lower()
    return COMMAND_ALIASES.get(name, name), parts[1] if len(parts) > 1 else ""


def _menu() -> str:
    lines = ["✨【{name} 使用菜单】✨", "━━━━━━━━━━━━━━"]
    for title, commands in GROUPS:
        lines.append(title)
        for cmd in commands:
            usage = " ".join(filter(None, (cmd.aliases[0], cmd.arguments)))
            lines.append(f"  {usage} - {cmd.help}")
    return "\n".join(lines)


HELP_TEXT = _menu()
