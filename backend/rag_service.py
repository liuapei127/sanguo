import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator

import jieba
from openai import AsyncOpenAI
from rank_bm25 import BM25Okapi

from .chunker import TextChunk, parse_and_chunk_text
from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_CACHE_FILE,
    CONVERSATIONS_DIR,
    DASHSCOPE_API_KEY,
    DASHSCOPE_BASE_URL,
    DOCS_META_FILE,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MILVUS_COLLECTION,
    TOP_K,
)
from .figures import FIGURE_PROFILE, get_figure_aliases, normalize_figure_name
from .milvus_store import MilvusStore

# 把三国常见人名/典故加入 jieba 词典，避免被切碎
for _term in [
    "诸葛亮", "司马懿", "孙尚香", "夏侯惇", "夏侯渊", "太史慈",
    "草船借箭", "火烧赤壁", "空城计", "连环计", "苦肉计", "美人计",
    "六出祁山", "白帝城", "华容道", "长坂桥", "桃园结义", "三顾茅庐",
    "败走麦城", "失街亭", "七擒孟获", "五丈原", "官渡之战", "夷陵之战",
    "赤壁之战", "出师表", "隆中对", "千里走单骑", "温酒斩华雄", "白衣渡江",
]:
    jieba.add_word(_term)

STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有",
    "看", "好", "自己", "这", "那", "吗", "呢", "啊", "为什么", "为何", "怎么",
    "怎样", "哪些", "什么", "如何", "请问", "介绍一下", "介绍", "三国演义",
}


def tokenize_zh(text: str) -> list[str]:
    tokens = []
    for tok in jieba.lcut(text):
        t = tok.strip()
        if len(t) < 2 and not ("\u4e00" <= t <= "\u9fff"):
            continue
        if not t or t in STOPWORDS or re.fullmatch(r"[\W_]+", t):
            continue
        tokens.append(t)
    return tokens


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, round(size_bytes / 1024))} KB"


class DocumentRegistry:
    """管理本地知识库文档元数据与 BM25 文本缓存。"""

    def __init__(self) -> None:
        self.meta_file = DOCS_META_FILE
        self.cache_file = CHUNKS_CACHE_FILE

    def load_documents(self) -> list[dict[str, Any]]:
        if not self.meta_file.exists():
            return []
        try:
            return json.loads(self.meta_file.read_text(encoding="utf-8"))
        except Exception:
            return []

    def save_documents(self, docs: list[dict[str, Any]]) -> None:
        self.meta_file.write_text(
            json.dumps(docs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def upsert_document_meta(self, meta: dict[str, Any]) -> None:
        docs = self.load_documents()
        docs = [d for d in docs if d.get("id") != meta["id"]]
        docs.insert(0, meta)
        self.save_documents(docs)

    def load_chunks_cache(self) -> list[dict[str, Any]]:
        if not self.cache_file.exists():
            return []
        try:
            return json.loads(self.cache_file.read_text(encoding="utf-8"))
        except Exception:
            return []

    def upsert_chunks_cache(self, doc_id: str, chunks: list[TextChunk]) -> None:
        existing = self.load_chunks_cache()
        kept = [c for c in existing if c.get("doc_id") != doc_id]
        kept.extend(c.to_dict() for c in chunks)
        self.cache_file.write_text(
            json.dumps(kept, ensure_ascii=False),
            encoding="utf-8",
        )


class RagService:
    """基于 Milvus 向量检索 + BM25 关键词混合检索 + 百炼 Qwen 流式生成的 RAG 服务。"""

    def __init__(self) -> None:
        self.store = MilvusStore()
        self.registry = DocumentRegistry()
        self.llm = AsyncOpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL,
            timeout=90.0,
        )
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self.reload_bm25()

    def reload_bm25(self) -> None:
        self._chunks = self.registry.load_chunks_cache()
        if not self._chunks:
            self._bm25 = None
            return
        corpus_tokens = [
            tokenize_zh(f"{c.get('chapter_title', '')} {c.get('content', '')}")
            for c in self._chunks
        ]
        self._bm25 = BM25Okapi(corpus_tokens)

    def _search_bm25(
        self,
        query: str,
        top_k: int = 20,
        figure: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self._bm25 or not self._chunks:
            return []
        tokens = tokenize_zh(query)
        if figure:
            tokens.extend(get_figure_aliases(figure))
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        out: list[dict[str, Any]] = []
        for idx, score in indexed:
            if score <= 0:
                break
            chunk = self._chunks[idx]
            if figure and figure not in (chunk.get("figures") or []):
                continue
            out.append({**chunk, "bm25": float(score)})
            if len(out) >= top_k:
                break
        return out

    def retrieve(
        self,
        question: str,
        selected_figure: str | None = None,
        top_k: int = TOP_K,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """混合检索（Milvus Dense + BM25 + RRF），返回 (sources, related_figures)。"""
        canon_fig = normalize_figure_name(selected_figure)
        query_for_embed = f"{canon_fig} {question}" if canon_fig and canon_fig not in question else question
        query_vec = self.store.embedder.embed_one(query_for_embed)

        dense_hits = self.store.search_dense(query_vec, top_k=20, figure=canon_fig)
        bm25_hits = self._search_bm25(question, top_k=20, figure=canon_fig)

        # 如果限定人物后召回为空，自动放宽人物过滤兜底
        if canon_fig and not dense_hits and not bm25_hits:
            dense_hits = self.store.search_dense(query_vec, top_k=20, figure=None)
            bm25_hits = self._search_bm25(question, top_k=20, figure=None)

        rrf_k = 60.0
        merged: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(dense_hits, start=1):
            cid = item["id"]
            merged[cid] = {
                **item,
                "rrf": 1.35 / (rrf_k + rank),  # 语义检索权重略高
                "cosine": item.get("cosine", 0.0),
            }

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item["id"]
            if cid in merged:
                merged[cid]["rrf"] += 1.0 / (rrf_k + rank)
            else:
                merged[cid] = {
                    **item,
                    "rrf": 1.0 / (rrf_k + rank),
                    "cosine": 0.0,
                }

        ranked = sorted(merged.values(), key=lambda x: x["rrf"], reverse=True)[:top_k]

        sources: list[dict[str, Any]] = []
        figure_counter: dict[str, int] = {}
        if canon_fig:
            figure_counter[canon_fig] = 100

        for idx, item in enumerate(ranked, start=1):
            raw_cos = float(item.get("cosine", 0.0))
            # Milvus COSINE 分数一般在 0.45~0.85；若是纯 BM25 命中则按排序估算
            sim = raw_cos if raw_cos > 0 else max(0.58, 0.80 - 0.04 * (idx - 1))
            sim = round(min(0.99, max(0.35, sim)), 2)

            figs = list(item.get("figures") or [])
            for f in figs:
                figure_counter[f] = figure_counter.get(f, 0) + 1

            quote = item.get("content", "").strip()
            if len(quote) > 280:
                quote = quote[:280].rstrip() + "……"

            sources.append(
                {
                    "id": item["id"],
                    "quote": quote,
                    "full_content": item.get("content", "").strip(),
                    "source": item.get("chapter_title") or item.get("doc_name") or "三国演义",
                    "figures": figs[:4],
                    "similarity": sim,
                }
            )

        related_figures = [
            name
            for name, _ in sorted(
                figure_counter.items(), key=lambda kv: kv[1], reverse=True
            )[:6]
        ]
        return sources, related_figures

    async def stream_answer(
        self,
        question: str,
        sources: list[dict[str, Any]],
        selected_figure: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncGenerator[str, None]:
        canon_fig = normalize_figure_name(selected_figure)

        context_blocks = []
        for idx, src in enumerate(sources, start=1):
            context_blocks.append(
                f"[{idx}] 出处：{src['source']}\n原文：{src.get('full_content') or src['quote']}"
            )
        context_text = "\n\n".join(context_blocks) if context_blocks else "（未检索到直接相关的原著段落）"

        system_prompt = (
            "你是「三国智库」，一位精通《三国演义》原著的严谨学者与问答助手。\n"
            "请严格遵循以下规则：\n"
            "1. 必须基于下面提供的【检索原文】回答用户问题，严禁脱离原著凭空编造情节或张冠李戴。\n"
            "2. 在引用或总结对应原文的观点后，用 [1]、[2] 这样的角标标注引用编号（与检索原文编号一致）。\n"
            "3. 回答结构清晰、语言流畅自然，可用 **加粗** 突出小标题或关键结论，不要使用 Markdown 标题（#）或代码块。\n"
            "4. 若【检索原文】不足以完整回答问题，请如实说明原著检索片段的局限，不要胡编。"
        )
        if canon_fig:
            system_prompt += f"\n5. 用户当前限定了人物「{canon_fig}」，请重点围绕{canon_fig}的相关情节作答。"

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for m in history[-6:]:
                role = m.get("role")
                text = (m.get("text") or m.get("content") or "").strip()
                if role in ("user", "assistant") and text:
                    messages.append({"role": role, "content": text})

        user_prompt = (
            f"【检索原文】\n{context_text}\n\n"
            f"【用户问题】\n{question}"
        )
        messages.append({"role": "user", "content": user_prompt})

        extra_kwargs: dict[str, Any] = {}
        if LLM_MODEL.startswith(("qwen3", "qwen4")):
            extra_kwargs["extra_body"] = {"enable_thinking": False}

        stream = await self.llm.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.3,
            stream=True,
            **extra_kwargs,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def ingest_file(
        self,
        file_path: Path,
        doc_id: str,
        doc_name: str,
        on_progress=None,
    ) -> dict[str, Any]:
        raw_bytes = file_path.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("gb18030", errors="ignore")

        chunks, chapter_count = parse_and_chunk_text(
            text=text,
            doc_id=doc_id,
            doc_name=doc_name,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )
        inserted = self.store.upsert_chunks(doc_id=doc_id, chunks=chunks, on_progress=on_progress)
        self.registry.upsert_chunks_cache(doc_id=doc_id, chunks=chunks)
        self.reload_bm25()

        ext = file_path.suffix.lstrip(".").lower() or "txt"
        meta = {
            "id": doc_id,
            "name": doc_name,
            "size": format_size(len(raw_bytes)),
            "size_bytes": len(raw_bytes),
            "chapters": chapter_count,
            "chunks": inserted,
            "status": "已索引",
            "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "type": ext,
            "active": True,
        }
        self.registry.upsert_document_meta(meta)
        return meta

    def get_library_info(self) -> dict[str, Any]:
        docs = self.registry.load_documents()
        total_chunks = sum(int(d.get("chunks", 0)) for d in docs)
        total_bytes = sum(int(d.get("size_bytes", 0)) for d in docs)
        milvus_count = self.store.count()

        return {
            "documents": docs,
            "summary": {
                "total_docs": len(docs),
                "indexed_docs": sum(1 for d in docs if d.get("status") == "已索引"),
                "total_chunks": total_chunks or milvus_count,
                "milvus_rows": milvus_count,
                "total_size": format_size(total_bytes) if total_bytes else "0 KB",
            },
            "config": [
                {"label": "向量数据库", "value": f"Milvus ({MILVUS_COLLECTION})"},
                {"label": "向量模型", "value": f"百炼 {EMBEDDING_MODEL} ({EMBEDDING_DIM}维)"},
                {"label": "生成模型", "value": f"百炼 {LLM_MODEL}"},
                {"label": "切片策略", "value": f"{CHUNK_SIZE} 字 / 重叠 {CHUNK_OVERLAP} 字"},
                {"label": "检索方式", "value": f"Milvus 向量 + BM25 混合 (Top {TOP_K})"},
            ],
        }

    def get_stats(self) -> dict[str, Any]:
        docs = self.registry.load_documents()
        total_chapters = sum(int(d.get("chapters", 0)) for d in docs)
        total_bytes = sum(int(d.get("size_bytes", 0)) for d in docs)
        milvus_rows = self.store.count()

        unique_figures: set[str] = set()
        for c in self._chunks:
            for f in c.get("figures") or []:
                unique_figures.add(f)

        return {
            "chapters": total_chapters,
            "chunks": milvus_rows or len(self._chunks),
            "figures_count": len(unique_figures),
            "docs_count": len(docs),
            "total_size": format_size(total_bytes) if total_bytes else "0 KB",
            "collection": MILVUS_COLLECTION,
            "llm_model": LLM_MODEL,
        }

    def get_figures_stats(self) -> dict[str, Any]:
        """从真实切片语料统计各人物出场频次、首回出处、共现人物及代表摘录。"""
        mention_counts: Counter[str] = Counter()
        chapter_sets: dict[str, set[int]] = {}
        first_chapter: dict[str, tuple[int, str]] = {}
        co_counts: dict[str, Counter[str]] = {}
        sample_quote: dict[str, str] = {}

        for c in self._chunks:
            figs = c.get("figures") or []
            ch_num = int(c.get("chapter_num") or 0)
            ch_title = c.get("chapter_title") or c.get("doc_name") or "三国演义"
            content = (c.get("content") or "").strip()

            for f in figs:
                mention_counts[f] += 1
                chapter_sets.setdefault(f, set())
                if ch_num > 0:
                    chapter_sets[f].add(ch_num)
                if f not in first_chapter or (ch_num > 0 and (first_chapter[f][0] == 0 or ch_num < first_chapter[f][0])):
                    first_chapter[f] = (ch_num, ch_title)
                if f not in sample_quote and content:
                    snippet = content.replace("\n", " ")
                    sample_quote[f] = snippet[:72] + ("……" if len(snippet) > 72 else "")

                co_counts.setdefault(f, Counter())
                for other in figs:
                    if other != f:
                        co_counts[f][other] += 1

        items: list[dict[str, Any]] = []
        for idx, (name, count) in enumerate(mention_counts.most_common(32), start=1):
            profile = FIGURE_PROFILE.get(
                name,
                {"zi": "—", "kingdom": "其他", "role": "原著登场人物", "mark": name[0]},
            )
            top_co = [other for other, _ in co_counts.get(name, Counter()).most_common(3)]
            ch_count = len(chapter_sets.get(name, set()))
            first_ch_title = first_chapter.get(name, (0, "三国演义"))[1]
            items.append(
                {
                    "id": f"fig_{idx}",
                    "name": name,
                    "zi": profile["zi"],
                    "kingdom": profile["kingdom"],
                    "role": f"{profile['role']} · 出现 {count} 切片 / {ch_count} 回",
                    "mark": profile["mark"],
                    "mentions": count,
                    "chapters_count": ch_count,
                    "desc": sample_quote.get(name, "出自《三国演义》原著。"),
                    "tags": [f"共现·{other}" for other in top_co] or [f"登场 {ch_count} 回"],
                    "chapter": first_ch_title,
                }
            )

        return {
            "kingdoms": ["全部", "蜀汉", "曹魏", "东吴", "其他"],
            "figures": items,
            "total": len(items),
        }

    def get_playground_presets(self) -> list[dict[str, Any]]:
        """从真实《三国演义》已索引切片中提取 3 个经典回目段落作为实验台默认语料。"""
        targets = [
            (
                "beifa",
                "前出师表 · 北伐中原",
                91,
                "诸葛亮为什么要坚持北伐？",
                [
                    "诸葛亮为什么要坚持北伐？",
                    "先帝三顾茅庐对诸葛亮有什么影响？",
                    "南方平定之后诸葛亮打算做什么？",
                ],
                "先帝创业未半",
            ),
            (
                "chibi",
                "赤壁之战 · 借箭火攻",
                46,
                "诸葛亮草船借箭是怎么成功的？",
                [
                    "诸葛亮草船借箭是怎么成功的？",
                    "周瑜为什么让诸葛亮十日造十万支箭？",
                    "鲁肃在借箭过程中帮了什么忙？",
                ],
                "大雾",
            ),
            (
                "kongcheng",
                "空城计 · 智退司马懿",
                95,
                "诸葛亮用空城计为什么能吓退司马懿？",
                [
                    "诸葛亮用空城计为什么能吓退司马懿？",
                    "司马懿看到城楼上的诸葛亮后怎么想的？",
                    "司马昭提出了什么反对意见？",
                ],
                "焚香操琴",
            ),
        ]

        presets: list[dict[str, Any]] = []
        for pid, name, ch_num, question, suggestions, anchor in targets:
            ch_chunks = [c for c in self._chunks if int(c.get("chapter_num") or 0) == ch_num]
            selected = []
            anchor_idx = next(
                (i for i, c in enumerate(ch_chunks) if anchor in (c.get("content") or "")),
                0,
            )
            for c in ch_chunks[anchor_idx : anchor_idx + 2]:
                selected.append((c.get("content") or "").strip())
            if selected:
                chapter_title = ch_chunks[anchor_idx].get("chapter_title") or f"第{ch_num}回"
                presets.append(
                    {
                        "id": pid,
                        "name": name,
                        "chapter": chapter_title,
                        "question": question,
                        "suggestions": suggestions,
                        "text": "\n\n".join(selected),
                    }
                )
        return presets

    @staticmethod
    def _compress_to_12d(vec: list[float]) -> list[float]:
        """将真实 1024 维向量按 12 个均匀分桶计算归一化能量，用于可视化色块。"""
        if not vec:
            return [0.0] * 12
        n = len(vec)
        buckets = []
        for i in range(12):
            start = (i * n) // 12
            end = ((i + 1) * n) // 12
            seg = vec[start:end]
            rms = math.sqrt(sum(v * v for v in seg) / max(1, len(seg)))
            buckets.append(rms)
        hi = max(buckets) or 1.0
        lo = min(buckets)
        span = (hi - lo) or 1.0
        return [round(0.15 + 0.85 * ((b - lo) / span), 2) for b in buckets]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if not na or not nb:
            return 0.0
        return dot / (na * nb)

    def embed_playground(
        self,
        chunks: list[dict[str, str]],
        question: str,
    ) -> dict[str, Any]:
        """对实验台当前切片与问题调用真实百炼 text-embedding-v3 计算向量与余弦相似度。"""
        texts = [c["text"] for c in chunks]
        q_clean = question.strip()
        all_inputs = texts + ([q_clean] if q_clean else [])
        vectors = self.store.embedder.embed_texts(all_inputs) if all_inputs else []

        chunk_vecs = vectors[: len(texts)]
        q_vec = vectors[-1] if q_clean and len(vectors) > len(texts) else []

        chunk_results = []
        for item, vec in zip(chunks, chunk_vecs):
            sim = self._cosine(q_vec, vec) if q_vec else 0.0
            chunk_results.append(
                {
                    "id": item["id"],
                    "vec12": self._compress_to_12d(vec),
                    "head5": [round(v, 4) for v in vec[:5]],
                    "dim": len(vec),
                    "sim": round(max(0.0, min(0.99, sim)), 4),
                }
            )

        return {
            "model": self.store.embedder.model,
            "dim": self.store.embedder.dim,
            "question_vec12": self._compress_to_12d(q_vec) if q_vec else [0.0] * 12,
            "question_head5": [round(v, 4) for v in q_vec[:5]],
            "question_keywords": tokenize_zh(q_clean)[:6],
            "chunks": chunk_results,
        }

    async def generate_playground(
        self,
        question: str,
        chunks: list[dict[str, str]],
        system_prompt: str,
        style: str = "strict",
    ) -> dict[str, Any]:
        """在 RAG 交互实验台第 7 步调用真实百炼 qwen-plus 生成可溯源回答。"""
        context_lines = [f"[{c['id']}] {c['text']}" for c in chunks]
        style_hint = (
            "请以精简要点（2~4 条，每条不超过 50 字）作答，并在每条结尾标注对应的 [切片编号]（如 [C-001]）。"
            if style == "brief"
            else "请条理清晰地分点作答，每条结论后必须用 [切片编号]（如 [C-001]）标明出处。"
        )
        full_system = f"{system_prompt.strip()}\n{style_hint}\n严禁编造上下文中没有的内容，不要使用 Markdown 标题符号（#）。"
        user_msg = (
            "【选中的原文切片】\n"
            + "\n\n".join(context_lines)
            + f"\n\n【用户问题】\n{question}"
        )

        extra_kwargs: dict[str, Any] = {}
        if LLM_MODEL.startswith(("qwen3", "qwen4")):
            extra_kwargs["extra_body"] = {"enable_thinking": False}

        resp = await self.llm.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.25,
            **extra_kwargs,
        )
        answer = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        return {
            "model": LLM_MODEL,
            "answer": answer,
        }


class ConversationStore:
    """按浏览器 client_id 隔离持久化真实历史会话到 backend/data/conversations/<client_id>.json。"""

    _CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

    def __init__(self) -> None:
        self.base_dir = CONVERSATIONS_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _file_for(self, client_id: str | None) -> Path | None:
        cid = (client_id or "").strip()
        if not self._CLIENT_ID_RE.fullmatch(cid):
            return None
        return self.base_dir / f"{cid}.json"

    def load_all(self, client_id: str | None) -> list[dict[str, Any]]:
        target = self._file_for(client_id)
        if not target or not target.exists():
            return []
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def save_all(self, client_id: str | None, convs: list[dict[str, Any]]) -> None:
        target = self._file_for(client_id)
        if not target:
            return
        target.write_text(
            json.dumps(convs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def upsert(self, client_id: str | None, conv: dict[str, Any]) -> dict[str, Any]:
        convs = self.load_all(client_id)
        convs = [c for c in convs if c.get("id") != conv["id"]]
        conv["updated_at"] = datetime.now().strftime("%m-%d %H:%M")
        convs.insert(0, conv)
        self.save_all(client_id, convs[:50])
        return conv

    def delete(self, client_id: str | None, conv_id: str) -> None:
        convs = [c for c in self.load_all(client_id) if c.get("id") != conv_id]
        self.save_all(client_id, convs)

