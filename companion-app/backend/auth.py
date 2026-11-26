import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any

from .config import AUTH_SECRET


def hash_password(password: str) -> str:
    """使用 PBKDF2-SHA256 对密码进行加盐哈希。"""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """校验明文密码与存储的哈希值是否匹配。"""
    try:
        salt_b64, digest_b64 = stored_hash.split("$", 1)
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_access_token(user_id: int, username: str, ttl_seconds: int = 30 * 24 * 3600) -> str:
    """签发轻量 HMAC-SHA256 访问令牌（默认 30 天有效）。"""
    payload = {
        "uid": user_id,
        "usr": username,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    body = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(AUTH_SECRET.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{body}.{sig_b64}"


def decode_access_token(token: str) -> dict[str, Any] | None:
    """验证并解析访问令牌，过期或签名非法返回 None。"""
    try:
        body, sig_b64 = token.strip().split(".", 1)
        expected_sig = hmac.new(
            AUTH_SECRET.encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_b64):
            return None
        padded = body + "=" * ((4 - len(body) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None
