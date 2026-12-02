from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import socket
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from PIL import Image

# 视觉接口普遍直接支持的静态格式；其余格式（动图 GIF、WebP 等）转成首帧 PNG
VISION_NATIVE_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png"}


@dataclass
class DownloadedImage:
    data: bytes
    format: str


def validate_image_url(url: str) -> None:
    """只允许访问公网 http/https 地址，防止通过图片链接访问内网服务。"""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"图片链接只能是 http 或 https: {url[:80]}")
    if parsed.username or parsed.password:
        raise ValueError("图片链接不能包含账号密码")

    host = parsed.hostname.rstrip(".").lower()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    addresses = {info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise ValueError(f"图片地址 {host} 解析到非公网地址 {address}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        validate_image_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_sync(url: str, max_bytes: int) -> DownloadedImage:
    validate_image_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; PersonalQQBot/1.0)"})
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    with opener.open(req, timeout=15) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"图片超过大小限制 {max_bytes} 字节")
    with Image.open(io.BytesIO(data)) as img:
        img.verify()
        fmt = img.format
    if fmt is None:
        raise ValueError("无法识别图片格式")
    return DownloadedImage(data=data, format=fmt)


async def download_image(url: str, max_mb: float) -> DownloadedImage:
    """下载图片并用 Pillow 校验内容确实是图片。"""
    return await asyncio.to_thread(_download_sync, url, int(max_mb * 1024 * 1024))


def to_vision_data_url(image: DownloadedImage) -> str:
    """转为视觉模型可接受的 data URL；非 JPEG/PNG 的图片（包括动图）取首帧转成 PNG。"""
    if image.format in VISION_NATIVE_FORMATS:
        mime = VISION_NATIVE_FORMATS[image.format]
        payload = image.data
    else:
        with Image.open(io.BytesIO(image.data)) as img:
            img.seek(0)
            frame = img.convert("RGBA")
        buf = io.BytesIO()
        frame.save(buf, format="PNG")
        mime = "image/png"
        payload = buf.getvalue()
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"
