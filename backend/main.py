import json
import time
from typing import Any

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .admin import AdminAuthorizationMiddleware
from .config import ADMIN_TOKEN, TOP_K, UPLOAD_DIR
from .rag_service import ConversationStore, RagService

app = FastAPI(title="名著智库 RAG API", version="1.2.0")

app.add_middleware(AdminAuthorizationMiddleware, token=ADMIN_TOKEN)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RagService()
conv_store = ConversationStore()


class ChatMessage(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    book: str | None = "全部"
    figure: str | None = "全部"
    top_k: int = Field(default=TOP_K, ge=1, le=10)
    history: list[ChatMessage] = Field(default_factory=list)


class ConversationPayload(BaseModel):
    id: str
    title: str
    time: str = "刚刚"
    messages: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)


class PlaygroundChunk(BaseModel):
    id: str
    text: str


class PlaygroundEmbedRequest(BaseModel):
    chunks: list[PlaygroundChunk]
    question: str = ""


class PlaygroundGenerateRequest(BaseModel):
    question: str = Field(..., min_length=1)
    chunks: list[PlaygroundChunk]
    system_prompt: str = ""
    style: str = "strict"


def _sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "milvus_rows": rag_service.store.count(),
        "bm25_chunks": len(rag_service._chunks),
    }


@app.get("/api/stats")
def get_stats() -> dict[str, Any]:
    return rag_service.get_stats()


@app.get("/api/figures")
def get_figures(book: str | None = None) -> dict[str, Any]:
    return rag_service.get_figures_stats(book=book)


@app.get("/api/library")
def get_library() -> dict[str, Any]:
    return rag_service.get_library_info()


@app.get("/api/admin/session")
def check_admin_session() -> dict[str, bool]:
    return {"admin": True}


@app.post("/api/library/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = (file.filename or "untitled.txt").strip()
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in {"txt", "md"}:
        raise HTTPException(
            status_code=400,
            detail="目前仅支持上传 .txt 和 .md 文本文件",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")

    doc_id = f"doc_{int(time.time() * 1000)}"
    save_path = UPLOAD_DIR / f"{doc_id}_{filename}"
    save_path.write_bytes(content)

    try:
        meta = rag_service.ingest_file(
            file_path=save_path,
            doc_id=doc_id,
            doc_name=filename,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档索引失败: {e}") from e

    return {
        "document": meta,
        "library": rag_service.get_library_info(),
    }


@app.get("/api/conversations")
def list_conversations(x_client_id: str | None = Header(default=None, alias="X-Client-Id")) -> dict[str, Any]:
    return {"conversations": conv_store.load_all(x_client_id)}


@app.put("/api/conversations/{conv_id}")
def save_conversation(
    conv_id: str,
    payload: ConversationPayload,
    x_client_id: str | None = Header(default=None, alias="X-Client-Id"),
) -> dict[str, Any]:
    if not conv_store._file_for(x_client_id):
        raise HTTPException(status_code=400, detail="缺少或无效的 X-Client-Id")
    data = payload.model_dump()
    data["id"] = conv_id
    saved = conv_store.upsert(x_client_id, data)
    return {"conversation": saved}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(
    conv_id: str,
    x_client_id: str | None = Header(default=None, alias="X-Client-Id"),
) -> dict[str, Any]:
    conv_store.delete(x_client_id, conv_id)
    return {"ok": True}


@app.get("/api/playground/presets")
def get_playground_presets() -> dict[str, Any]:
    return {"presets": rag_service.get_playground_presets()}


@app.post("/api/playground/embed")
def playground_embed(req: PlaygroundEmbedRequest) -> dict[str, Any]:
    if len(req.chunks) > 40:
        raise HTTPException(status_code=400, detail="实验台单次最多支持 40 个切片向量化")
    try:
        return rag_service.embed_playground(
            chunks=[c.model_dump() for c in req.chunks],
            question=req.question,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"向量化失败: {e}") from e


@app.post("/api/playground/generate")
async def playground_generate(req: PlaygroundGenerateRequest) -> dict[str, Any]:
    if not req.chunks:
        raise HTTPException(status_code=400, detail="请至少选择 1 条上下文切片")
    try:
        return await rag_service.generate_playground(
            question=req.question,
            chunks=[c.model_dump() for c in req.chunks],
            system_prompt=req.system_prompt,
            style=req.style,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成失败: {e}") from e


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    async def event_generator():
        try:
            sources, figures = rag_service.retrieve(
                question=req.question,
                selected_figure=req.figure,
                top_k=req.top_k,
                selected_book=req.book,
            )
            client_sources = [
                {
                    "id": s["id"],
                    "quote": s["quote"],
                    "full_content": s.get("full_content") or s["quote"],
                    "source": s["source"],
                    "book": s.get("book", ""),
                    "figures": s["figures"],
                    "similarity": s["similarity"],
                }
                for s in sources
            ]
            yield _sse(
                "sources",
                {
                    "sources": client_sources,
                    "figures": figures,
                    "active_figure": req.figure if req.figure and req.figure != "全部" else None,
                    "active_book": req.book if req.book and req.book not in ("全部", "全部典籍") else None,
                },
            )

            history_dicts = [m.model_dump() for m in req.history]
            async for piece in rag_service.stream_answer(
                question=req.question,
                sources=sources,
                selected_figure=req.figure,
                history=history_dicts,
                selected_book=req.book,
            ):
                yield _sse("delta", {"content": piece})

            yield _sse("done", {"ok": True})
        except Exception as e:
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
