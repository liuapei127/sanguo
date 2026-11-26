import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from typing import Any

from .config import DAILY_DEFAULT_MSG_LIMIT, SQLITE_PATH

_DB_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(SQLITE_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """初始化 SQLite 数据表结构。"""
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    nickname TEXT NOT NULL,
                    avatar TEXT NOT NULL DEFAULT 'preset:me',
                    global_user_persona TEXT NOT NULL DEFAULT '{}',
                    custom_api_key TEXT NOT NULL DEFAULT '',
                    custom_base_url TEXT NOT NULL DEFAULT '',
                    custom_llm_model TEXT NOT NULL DEFAULT '',
                    daily_msg_limit INTEGER NOT NULL DEFAULT 0,
                    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS characters (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    remark TEXT NOT NULL DEFAULT '',
                    avatar TEXT NOT NULL DEFAULT 'preset:warm',
                    gender TEXT NOT NULL DEFAULT '',
                    age TEXT NOT NULL DEFAULT '',
                    identity_bg TEXT NOT NULL DEFAULT '',
                    personality TEXT NOT NULL DEFAULT '',
                    speech_style TEXT NOT NULL DEFAULT '',
                    greeting TEXT NOT NULL DEFAULT '',
                    boundaries TEXT NOT NULL DEFAULT '',
                    user_persona_override TEXT NOT NULL DEFAULT '{}',
                    split_bubbles INTEGER NOT NULL DEFAULT 1,
                    enable_search INTEGER NOT NULL DEFAULT 0,
                    enable_memory INTEGER NOT NULL DEFAULT 1,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    last_message TEXT NOT NULL DEFAULT '',
                    last_message_at REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    character_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(character_id) REFERENCES characters(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_char_time
                    ON messages(user_id, character_id, created_at);

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    character_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    importance INTEGER NOT NULL DEFAULT 3,
                    source TEXT NOT NULL DEFAULT 'auto',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(character_id) REFERENCES characters(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_memories_char
                    ON memories(user_id, character_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS lore_docs (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    character_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(character_id) REFERENCES characters(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    user_id INTEGER NOT NULL,
                    date_str TEXT NOT NULL,
                    msg_count INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, date_str),
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def _parse_json(raw: str | None, default: dict[str, Any]) -> dict[str, Any]:
    if not raw:
        return dict(default)
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else dict(default)
    except Exception:
        return dict(default)


def _format_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["global_user_persona"] = _parse_json(
        d.get("global_user_persona"),
        {"call_me": "", "identity": "", "personality": "", "notes": ""},
    )
    key = d.pop("custom_api_key", "") or ""
    d["has_custom_api_key"] = bool(key)
    d["custom_api_key_masked"] = (
        f"{key[:4]}****{key[-4:]}" if len(key) >= 10 else ("已配置" if key else "")
    )
    d.pop("password_hash", None)
    return d


def _format_character(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["user_persona_override"] = _parse_json(
        d.get("user_persona_override"),
        {"enabled": False, "call_me": "", "identity": "", "relationship": ""},
    )
    d["split_bubbles"] = bool(d.get("split_bubbles", 1))
    d["enable_search"] = bool(d.get("enable_search", 0))
    d["enable_memory"] = bool(d.get("enable_memory", 1))
    d["pinned"] = bool(d.get("pinned", 0))
    return d


def _format_message(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["meta"] = _parse_json(d.pop("meta_json", "{}"), {})
    return d


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def get_user_by_id(user_id: int, include_secret: bool = False) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                return None
            if include_secret:
                d = dict(row)
                d["global_user_persona"] = _parse_json(
                    d.get("global_user_persona"),
                    {"call_me": "", "identity": "", "personality": "", "notes": ""},
                )
                return d
            return _format_user(row)
        finally:
            conn.close()


def create_user(username: str, password_hash: str, nickname: str) -> dict[str, Any]:
    now = time.time()
    default_persona = json.dumps(
        {"call_me": nickname, "identity": "", "personality": "", "notes": ""},
        ensure_ascii=False,
    )
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO users (
                    username, password_hash, nickname, avatar,
                    global_user_persona, daily_msg_limit, created_at
                ) VALUES (?, ?, ?, 'preset:me', ?, ?, ?)
                """,
                (username, password_hash, nickname, default_persona, DAILY_DEFAULT_MSG_LIMIT, now),
            )
            uid = int(cur.lastrowid)
            conn.commit()
        finally:
            conn.close()

    # 为新用户预置一个可直接开聊的示例角色，解决冷启动空白
    starter = create_character(
        user_id=uid,
        data={
            "name": "林晚",
            "remark": "跨城老友",
            "avatar": "preset:warm",
            "gender": "女",
            "age": "24岁",
            "identity_bg": "大学时和你很熟的老朋友，现在在另一个城市做插画师，平时爱喝冰美式、养了一只叫「煤球」的蓝猫，作息有点熬夜。",
            "personality": "外冷内热、幽默有点小吐槽、很护短，真有事时比谁都靠谱，不喜欢说教。",
            "speech_style": "像真人在微信上发消息：简短口语、偶尔用「哈哈」「啊这」「？」和生活化吐槽，一次通常发一两句短话。",
            "greeting": "刚画完一张稿子出来喝水，你今天那边忙不忙？",
            "boundaries": "绝不以 AI、语言模型或助手身份自居；不说空洞鸡汤。",
            "split_bubbles": True,
            "enable_search": False,
            "enable_memory": True,
            "pinned": True,
        },
    )
    user = get_user_by_id(uid)
    assert user is not None
    _ = starter
    return user


def update_user_profile(user_id: int, updates: dict[str, Any]) -> dict[str, Any] | None:
    allowed = {}
    if "nickname" in updates and updates["nickname"] is not None:
        allowed["nickname"] = str(updates["nickname"]).strip()[:40]
    if "avatar" in updates and updates["avatar"] is not None:
        allowed["avatar"] = str(updates["avatar"]).strip()
    if "global_user_persona" in updates and updates["global_user_persona"] is not None:
        allowed["global_user_persona"] = json.dumps(
            updates["global_user_persona"], ensure_ascii=False
        )
    if "custom_api_key" in updates and updates["custom_api_key"] is not None:
        allowed["custom_api_key"] = str(updates["custom_api_key"]).strip()
    if "custom_base_url" in updates and updates["custom_base_url"] is not None:
        allowed["custom_base_url"] = str(updates["custom_base_url"]).strip()
    if "custom_llm_model" in updates and updates["custom_llm_model"] is not None:
        allowed["custom_llm_model"] = str(updates["custom_llm_model"]).strip()

    if not allowed:
        return get_user_by_id(user_id)

    set_clause = ", ".join(f"{k} = ?" for k in allowed)
    params = list(allowed.values()) + [user_id]
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(f"UPDATE users SET {set_clause} WHERE id = ?", params)
            conn.commit()
        finally:
            conn.close()
    return get_user_by_id(user_id)


def list_characters(user_id: int) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM characters
                WHERE user_id = ?
                ORDER BY pinned DESC, last_message_at DESC, updated_at DESC
                """,
                (user_id,),
            ).fetchall()
            return [_format_character(r) for r in rows if r is not None]
        finally:
            conn.close()


def get_character(user_id: int, character_id: str) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM characters WHERE id = ? AND user_id = ?",
                (character_id, user_id),
            ).fetchone()
            return _format_character(row)
        finally:
            conn.close()


def create_character(user_id: int, data: dict[str, Any]) -> dict[str, Any]:
    cid = f"char_{uuid.uuid4().hex[:12]}"
    now = time.time()
    greeting = str(data.get("greeting") or "").strip()
    override = json.dumps(
        data.get("user_persona_override")
        or {"enabled": False, "call_me": "", "identity": "", "relationship": ""},
        ensure_ascii=False,
    )
    last_msg = greeting
    last_at = now if greeting else 0.0

    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO characters (
                    id, user_id, name, remark, avatar, gender, age,
                    identity_bg, personality, speech_style, greeting, boundaries,
                    user_persona_override, split_bubbles, enable_search, enable_memory,
                    pinned, last_message, last_message_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    user_id,
                    str(data.get("name") or "新角色").strip()[:40],
                    str(data.get("remark") or "").strip()[:40],
                    str(data.get("avatar") or "preset:warm").strip(),
                    str(data.get("gender") or "").strip()[:20],
                    str(data.get("age") or "").strip()[:20],
                    str(data.get("identity_bg") or "").strip(),
                    str(data.get("personality") or "").strip(),
                    str(data.get("speech_style") or "").strip(),
                    greeting,
                    str(data.get("boundaries") or "").strip(),
                    override,
                    1 if data.get("split_bubbles", True) else 0,
                    1 if data.get("enable_search", False) else 0,
                    1 if data.get("enable_memory", True) else 0,
                    1 if data.get("pinned", False) else 0,
                    last_msg,
                    last_at,
                    now,
                    now,
                ),
            )
            if greeting:
                conn.execute(
                    """
                    INSERT INTO messages (id, user_id, character_id, role, content, meta_json, created_at)
                    VALUES (?, ?, ?, 'assistant', ?, '{}', ?)
                    """,
                    (f"msg_{uuid.uuid4().hex[:12]}", user_id, cid, greeting, now),
                )
            conn.commit()
        finally:
            conn.close()
    res = get_character(user_id, cid)
    assert res is not None
    return res


def update_character(user_id: int, character_id: str, data: dict[str, Any]) -> dict[str, Any] | None:
    existing = get_character(user_id, character_id)
    if existing is None:
        return None

    fields: dict[str, Any] = {"updated_at": time.time()}
    str_keys = [
        "name",
        "remark",
        "avatar",
        "gender",
        "age",
        "identity_bg",
        "personality",
        "speech_style",
        "greeting",
        "boundaries",
    ]
    for k in str_keys:
        if k in data and data[k] is not None:
            fields[k] = str(data[k]).strip()

    if "user_persona_override" in data and data["user_persona_override"] is not None:
        fields["user_persona_override"] = json.dumps(
            data["user_persona_override"], ensure_ascii=False
        )
    for bk in ("split_bubbles", "enable_search", "enable_memory", "pinned"):
        if bk in data and data[bk] is not None:
            fields[bk] = 1 if data[bk] else 0

    set_clause = ", ".join(f"{k} = ?" for k in fields)
    params = list(fields.values()) + [character_id, user_id]
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                f"UPDATE characters SET {set_clause} WHERE id = ? AND user_id = ?",
                params,
            )
            conn.commit()
        finally:
            conn.close()
    return get_character(user_id, character_id)


def delete_character(user_id: int, character_id: str) -> bool:
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM characters WHERE id = ? AND user_id = ?",
                (character_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def list_messages(user_id: int, character_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages
                    WHERE user_id = ? AND character_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                ) sub
                ORDER BY created_at ASC
                """,
                (user_id, character_id, limit),
            ).fetchall()
            return [_format_message(r) for r in rows]
        finally:
            conn.close()


def add_message(
    user_id: int,
    character_id: str,
    role: str,
    content: str,
    meta: dict[str, Any] | None = None,
    created_at: float | None = None,
) -> dict[str, Any]:
    mid = f"msg_{uuid.uuid4().hex[:12]}"
    ts = created_at or time.time()
    meta_str = json.dumps(meta or {}, ensure_ascii=False)
    preview = content.replace("\n", " ").strip()[:80]
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO messages (id, user_id, character_id, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, user_id, character_id, role, content, meta_str, ts),
            )
            conn.execute(
                """
                UPDATE characters
                SET last_message = ?, last_message_at = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (preview, ts, ts, character_id, user_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
            assert row is not None
            return _format_message(row)
        finally:
            conn.close()


def count_messages(user_id: int, character_id: str) -> int:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE user_id = ? AND character_id = ?",
                (user_id, character_id),
            ).fetchone()
            return int(row["cnt"]) if row else 0
        finally:
            conn.close()


def clear_messages(user_id: int, character_id: str, reseed_greeting: bool = True) -> list[dict[str, Any]]:
    char = get_character(user_id, character_id)
    if char is None:
        return []
    now = time.time()
    greeting = char.get("greeting", "").strip()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                "DELETE FROM messages WHERE user_id = ? AND character_id = ?",
                (user_id, character_id),
            )
            if reseed_greeting and greeting:
                conn.execute(
                    """
                    INSERT INTO messages (id, user_id, character_id, role, content, meta_json, created_at)
                    VALUES (?, ?, ?, 'assistant', ?, '{}', ?)
                    """,
                    (f"msg_{uuid.uuid4().hex[:12]}", user_id, character_id, greeting, now),
                )
                conn.execute(
                    "UPDATE characters SET last_message = ?, last_message_at = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                    (greeting[:80], now, now, character_id, user_id),
                )
            else:
                conn.execute(
                    "UPDATE characters SET last_message = '', last_message_at = 0, updated_at = ? WHERE id = ? AND user_id = ?",
                    (now, character_id, user_id),
                )
            conn.commit()
        finally:
            conn.close()
    return list_messages(user_id, character_id)


def list_memories(user_id: int, character_id: str) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND character_id = ?
                ORDER BY updated_at DESC
                """,
                (user_id, character_id),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def add_memory(
    user_id: int,
    character_id: str,
    content: str,
    category: str = "fact",
    importance: int = 3,
    source: str = "auto",
) -> dict[str, Any]:
    mem_id = f"mem_{uuid.uuid4().hex[:12]}"
    now = time.time()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO memories (id, user_id, character_id, content, category, importance, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mem_id, user_id, character_id, content.strip(), category, importance, source, now, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
            assert row is not None
            return dict(row)
        finally:
            conn.close()


def update_memory(
    user_id: int,
    memory_id: str,
    content: str,
    category: str | None = None,
    importance: int | None = None,
) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            ).fetchone()
            if row is None:
                return None
            new_cat = category if category is not None else row["category"]
            new_imp = importance if importance is not None else row["importance"]
            conn.execute(
                """
                UPDATE memories
                SET content = ?, category = ?, importance = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (content.strip(), new_cat, new_imp, time.time(), memory_id, user_id),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return dict(updated) if updated else None
        finally:
            conn.close()


def delete_memory(user_id: int, memory_id: str) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id))
            conn.commit()
            return dict(row)
        finally:
            conn.close()


def list_lore_docs(user_id: int, character_id: str) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM lore_docs
                WHERE user_id = ? AND character_id = ?
                ORDER BY created_at DESC
                """,
                (user_id, character_id),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def add_lore_doc(
    user_id: int,
    character_id: str,
    doc_id: str,
    filename: str,
    chunk_count: int,
    char_count: int,
) -> dict[str, Any]:
    now = time.time()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO lore_docs (id, user_id, character_id, filename, chunk_count, char_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, user_id, character_id, filename, chunk_count, char_count, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM lore_docs WHERE id = ?", (doc_id,)).fetchone()
            assert row is not None
            return dict(row)
        finally:
            conn.close()


def delete_lore_doc(user_id: int, doc_id: str) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM lore_docs WHERE id = ? AND user_id = ?",
                (doc_id, user_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM lore_docs WHERE id = ? AND user_id = ?", (doc_id, user_id))
            conn.commit()
            return dict(row)
        finally:
            conn.close()


def get_today_usage(user_id: int) -> dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM daily_usage WHERE user_id = ? AND date_str = ?",
                (user_id, today),
            ).fetchone()
            if row is None:
                return {
                    "date_str": today,
                    "msg_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            return dict(row)
        finally:
            conn.close()


def record_usage(
    user_id: int,
    msg_delta: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> None:
    today = datetime.now().strftime("%Y-%m-%d")
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO daily_usage (user_id, date_str, msg_count, prompt_tokens, completion_tokens)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, date_str) DO UPDATE SET
                    msg_count = msg_count + excluded.msg_count,
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = completion_tokens + excluded.completion_tokens
                """,
                (user_id, today, msg_delta, prompt_tokens, completion_tokens),
            )
            if prompt_tokens or completion_tokens:
                conn.execute(
                    """
                    UPDATE users
                    SET total_prompt_tokens = total_prompt_tokens + ?,
                        total_completion_tokens = total_completion_tokens + ?
                    WHERE id = ?
                    """,
                    (prompt_tokens, completion_tokens, user_id),
                )
            conn.commit()
        finally:
            conn.close()
