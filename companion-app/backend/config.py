import os
from pathlib import Path
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APP_DIR.parent

# 先加载 companion-app/.env，再补充加载上级工作区 .env（方便本地直接复用现有配置）
if (APP_DIR / ".env").exists():
    load_dotenv(APP_DIR / ".env", override=False)
if (WORKSPACE_ROOT / ".env").exists():
    load_dotenv(WORKSPACE_ROOT / ".env", override=False)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
).strip()

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.7-plus").strip()
# 记忆提炼默认优先使用更省 Token 的轻量模型；调用失败时自动回退到 LLM_MODEL
MEMORY_LLM_MODEL = os.getenv("MEMORY_LLM_MODEL", "qwen-turbo").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4").strip()
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

MILVUS_URI = (
    os.getenv("COMPANION_MILVUS_URI")
    or os.getenv("MILVUS_URI")
    or "http://127.0.0.1:19530"
).strip()

if not MILVUS_URI.startswith(("http://", "https://")) and "MILVUS_URI" in os.environ:
    os.environ.pop("MILVUS_URI", None)

MILVUS_MEMORY_COLLECTION = os.getenv("MILVUS_MEMORY_COLLECTION", "companion_memories").strip()
MILVUS_LORE_COLLECTION = os.getenv("MILVUS_LORE_COLLECTION", "companion_lore_chunks").strip()

AUTH_SECRET = os.getenv("COMPANION_AUTH_SECRET", "wecompanion-dev-secret-change-in-prod").strip()
INVITE_CODE = os.getenv("COMPANION_INVITE_CODE", "").strip()
DAILY_DEFAULT_MSG_LIMIT = int(os.getenv("DAILY_DEFAULT_MSG_LIMIT", "0"))
SHORT_TERM_LIMIT = int(os.getenv("SHORT_TERM_LIMIT", "14"))
MEMORY_EXTRACT_INTERVAL = int(os.getenv("MEMORY_EXTRACT_INTERVAL", "6"))

DATA_DIR = APP_DIR / "backend" / "data"
UPLOAD_DIR = DATA_DIR / "lore_uploads"
SQLITE_PATH = Path(os.getenv("COMPANION_SQLITE_PATH", str(DATA_DIR / "companion.db")))
FRONTEND_DIST_DIR = APP_DIR / "frontend" / "dist"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
