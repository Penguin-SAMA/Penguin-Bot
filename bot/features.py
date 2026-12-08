"""功能开关注册表：新增功能只需在这里登记一次。

`/功能` 与 `python deploy.py features` 都会自动读取本文件，不再把功能名写死在
命令或部署脚本里。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import AppConfig


@dataclass(frozen=True)
class FeatureSpec:
    id: str
    section: str
    label: str
    key: str = "enabled"
    aliases: tuple[str, ...] = ()
    description: str = ""
    commands: tuple[str, ...] = ()
    default: bool = False
    # 是否允许用 /功能 开启 全部 批量切换；需要额外配置或重启的功能设为 False
    bulk: bool = True
    # 只能改配置、需要重启才真正生效
    restart_required: bool = False
    # 运行时应用方式；空表示只能重启后生效
    runtime: str = ""


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        id="life",
        section="life",
        label="生活模拟",
        aliases=("生活", "生活模拟", "daily", "life"),
        description="每日计划、拖延/翘课、熬夜、后台日记与愿望清单。",
        commands=("/生活", "/日记", "/愿望"),
        default=False,
        runtime="life",
    ),
    FeatureSpec(
        id="personality",
        section="personality",
        label="人格属性",
        aliases=("人格", "人格属性", "属性", "personality"),
        description="懒惰/外向等长期属性、MBTI、生气与哄。",
        commands=("/人格",),
        default=False,
        runtime="personality",
    ),
    FeatureSpec(
        id="proactive",
        section="proactive",
        label="主动问候",
        aliases=("主动", "主动消息", "主动问候", "proactive", "greetings"),
        description="主动消息总开关，同时控制闲聊问候和到期提醒的发送；只想关闭闲聊请用 /主动问候 关闭。",
        commands=(),
        default=True,
        runtime="proactive",
    ),
    FeatureSpec(
        id="growth",
        section="growth",
        label="自主成长",
        aliases=("成长", "反思", "growth", "reflection"),
        description="成长特质、表达习惯与后台反思。",
        commands=("/成长", "/反思"),
        default=True,
        runtime="growth",
    ),
    FeatureSpec(
        id="emotion",
        section="emotion",
        label="情绪状态",
        aliases=("情绪", "心情", "emotion"),
        description="心情、精力、亲近度与内心独白。",
        commands=("/状态",),
        default=True,
        runtime="emotion",
    ),
    FeatureSpec(
        id="stickers",
        section="stickers",
        label="表情包",
        aliases=("表情包", "表情", "stickers"),
        description="按气氛发送收藏的表情包；开启时会重新扫描目录。",
        commands=("/表情包", "/偷图"),
        default=True,
        runtime="stickers",
    ),
    FeatureSpec(
        id="knowledge",
        section="knowledge",
        label="知识库",
        aliases=("知识库", "知识", "knowledge", "kb"),
        description="从 knowledge/ 目录召回资料；开启时会尝试同步索引。",
        commands=("/知识库",),
        default=True,
        runtime="knowledge",
    ),
    FeatureSpec(
        id="embedding",
        section="embedding",
        label="语义向量检索",
        aliases=("向量", "语义向量", "embedding"),
        description="本地 ONNX 或 OpenAI 兼容向量接口；切换后需要重启。",
        default=False,
        bulk=False,
        restart_required=True,
    ),
    FeatureSpec(
        id="vision",
        section="vision",
        label="识图",
        aliases=("识图", "图片", "vision"),
        description="图片理解；需要先配置视觉模型，切换后需要重启。",
        default=False,
        bulk=False,
        restart_required=True,
    ),
    FeatureSpec(
        id="tts",
        section="tts",
        label="语音回复",
        aliases=("语音", "tts", "voice"),
        description="语音合成；需要先配置语音服务/参考音频，切换后需要重启。",
        commands=("/语音",),
        default=False,
        bulk=False,
        restart_required=True,
    ),
)


def resolve_feature(token: str) -> FeatureSpec | None:
    normalized = token.strip().lower()
    for feature in FEATURES:
        if normalized == feature.id.lower() or normalized == feature.label.lower():
            return feature
        if normalized in {alias.lower() for alias in feature.aliases}:
            return feature
    return None


def bulk_features() -> list[FeatureSpec]:
    return [feature for feature in FEATURES if feature.bulk]


def feature_enabled(config: AppConfig, feature: FeatureSpec) -> bool:
    section = getattr(config, feature.section, None)
    return bool(getattr(section, feature.key, feature.default))


def status_lines(config: AppConfig) -> list[str]:
    lines: list[str] = []
    for feature in FEATURES:
        state = "已开启" if feature_enabled(config, feature) else "已关闭"
        suffix = "（需重启）" if feature.restart_required else ""
        commands = f" {' '.join(feature.commands)}" if feature.commands else ""
        lines.append(f"- {feature.label}：{state}{suffix}{commands}")
    return lines


def usage_text() -> str:
    names = " / ".join(feature.label for feature in bulk_features())
    return f"用法：/功能 [开启|关闭] <{names} / 全部>"


def describe_toggle(feature: FeatureSpec) -> str:
    text = feature.description or feature.label
    if feature.restart_required:
        text += "（切换后需要重启）"
    return text
