import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Keep this server-side; an unset or short token disables administrator access.
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
).strip()

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.7-plus").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3").strip()
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

MILVUS_URI = (
    os.getenv("SANGUO_MILVUS_URI")
    or os.getenv("MILVUS_URI")
    or "http://127.0.0.1:19530"
).strip()
# pymilvus 在 import 时会校验环境变量 MILVUS_URI 的 http(s):// 格式，
# 若使用 Milvus Lite 本地 .db 路径需清理环境变量以免 import 阶段报错
if not MILVUS_URI.startswith(("http://", "https://")) and "MILVUS_URI" in os.environ:
    os.environ.pop("MILVUS_URI", None)
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "sanguo_rag_chunks").strip()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
TOP_K = int(os.getenv("TOP_K", "5"))

DATA_DIR = ROOT_DIR / "backend" / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DOCS_META_FILE = DATA_DIR / "documents.json"
CHUNKS_CACHE_FILE = DATA_DIR / "chunks_cache.json"
CONVERSATIONS_FILE = DATA_DIR / "conversations.json"
CONVERSATIONS_DIR = DATA_DIR / "conversations"
DEFAULT_CORPUS_FILE = ROOT_DIR / "三国演义.txt"
HONGLOU_CORPUS_FILE = ROOT_DIR / "红楼梦.txt"
SHUIHU_CORPUS_FILE = ROOT_DIR / "水浒传.txt"
XIYOU_CORPUS_FILE = ROOT_DIR / "西游记.txt"
DEFAULT_CORPORA: list[tuple[str, Path]] = [
    ("d1", DEFAULT_CORPUS_FILE),
    ("d2", HONGLOU_CORPUS_FILE),
    ("d3", SHUIHU_CORPUS_FILE),
    ("d4", XIYOU_CORPUS_FILE),
]

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
