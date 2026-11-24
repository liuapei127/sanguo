import concurrent.futures
import time
from typing import Any

from openai import OpenAI
from pymilvus import DataType, MilvusClient

from .chunker import TextChunk
from .config import (
    DASHSCOPE_API_KEY,
    DASHSCOPE_BASE_URL,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    MILVUS_COLLECTION,
    MILVUS_URI,
)


class BailianEmbedder:
    """使用阿里云百炼 OpenAI 兼容接口进行文本向量化。"""

    def __init__(self) -> None:
        if not DASHSCOPE_API_KEY:
            raise ValueError("未配置 DASHSCOPE_API_KEY，请检查 .env 文件")
        self.client = OpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL,
            timeout=60.0,
        )
        self.model = EMBEDDING_MODEL
        self.dim = EMBEDDING_DIM

    def embed_one(self, text: str) -> list[float]:
        resp = self.client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=self.dim,
        )
        return resp.data[0].embedding

    def _embed_batch_with_retry(
        self,
        texts: list[str],
        retries: int = 3,
        model: str | None = None,
    ) -> list[list[float]]:
        use_model = model or self.model
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = self.client.embeddings.create(
                    model=use_model,
                    input=texts,
                    dimensions=self.dim,
                )
                ordered = sorted(resp.data, key=lambda x: x.index)
                return [item.embedding for item in ordered]
            except Exception as e:
                last_err = e
                if "Free quota exhausted" in str(e) or "400" in str(e):
                    break
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"百炼 Embedding 调用失败: {last_err}")

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 10,
        max_workers: int = 6,
        on_progress=None,
        model: str | None = None,
    ) -> list[list[float]]:
        """并发分批调用百炼 Embedding（单批最多 10 条）。"""
        batches = [
            (i, texts[i : i + batch_size])
            for i in range(0, len(texts), batch_size)
        ]
        results: dict[int, list[list[float]]] = {}
        done_count = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(self._embed_batch_with_retry, batch, 3, model): start
                for start, batch in batches
            }
            for fut in concurrent.futures.as_completed(future_map):
                start = future_map[fut]
                vecs = fut.result()
                results[start] = vecs
                done_count += len(vecs)
                if on_progress:
                    on_progress(done_count, len(texts))

        ordered_vecs: list[list[float]] = []
        for start, _ in batches:
            ordered_vecs.extend(results[start])
        return ordered_vecs

    def embed_texts_with_fallback(
        self,
        texts: list[str],
        fallback_model: str = "text-embedding-v3",
    ) -> tuple[list[list[float]], str]:
        """主向量模型额度不足时自动降级到备选同维模型（适用于实验台成批向量化）。"""
        if not texts:
            return [], self.model
        try:
            return self.embed_texts(texts, model=self.model), self.model
        except Exception as e:
            if fallback_model and fallback_model != self.model and "quota" in str(e).lower():
                return self.embed_texts(texts, model=fallback_model), fallback_model
            raise


class MilvusStore:
    """Milvus 2.5 向量存储封装。"""

    def __init__(self, uri: str = MILVUS_URI, collection_name: str = MILVUS_COLLECTION) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.client = MilvusClient(uri=uri)
        self.embedder = BailianEmbedder()
        self._loaded = False
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.client.has_collection(self.collection_name):
            try:
                self.client.load_collection(self.collection_name)
                self._loaded = True
            except Exception:
                pass

    def ensure_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            self._ensure_loaded()
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("doc_name", DataType.VARCHAR, max_length=256)
        schema.add_field("chapter_num", DataType.INT64)
        schema.add_field("chapter_title", DataType.VARCHAR, max_length=256)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("content", DataType.VARCHAR, max_length=4096)
        schema.add_field(
            "figures",
            DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=32,
            max_length=64,
        )
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        self._loaded = True

    def count(self) -> int:
        if not self.client.has_collection(self.collection_name):
            return 0
        stats = self.client.get_collection_stats(self.collection_name)
        return int(stats.get("row_count", 0))

    def delete_by_doc_id(self, doc_id: str) -> None:
        if not self.client.has_collection(self.collection_name):
            return
        safe_id = doc_id.replace('"', '\\"')
        self.client.delete(
            collection_name=self.collection_name,
            filter=f'doc_id == "{safe_id}"',
        )

    def upsert_chunks(
        self,
        doc_id: str,
        chunks: list[TextChunk],
        on_progress=None,
    ) -> int:
        self.ensure_collection()
        self.delete_by_doc_id(doc_id)

        if not chunks:
            return 0

        # 拼接回目信息用于向量化，提升“某回/某战役”类问题的召回率
        embed_inputs = [
            f"{c.chapter_title}\n{c.content}" if c.chapter_title else c.content
            for c in chunks
        ]
        vectors = self.embedder.embed_texts(embed_inputs, on_progress=on_progress)

        rows = []
        for chunk, vec in zip(chunks, vectors):
            rows.append(
                {
                    "id": chunk.id,
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "chapter_num": chunk.chapter_num,
                    "chapter_title": chunk.chapter_title[:250],
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content[:4000],
                    "figures": chunk.figures[:32],
                    "embedding": vec,
                }
            )

        insert_batch = 200
        for i in range(0, len(rows), insert_batch):
            self.client.insert(
                collection_name=self.collection_name,
                data=rows[i : i + insert_batch],
            )
        try:
            self.client.flush(self.collection_name)
        except Exception:
            # Milvus Lite 本地文件模式下无需显式 flush
            pass
        return len(rows)

    def search_dense(
        self,
        query_vector: list[float],
        top_k: int = 20,
        figure: str | None = None,
        doc_name: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.client.has_collection(self.collection_name):
            return []
        self._ensure_loaded()

        conditions: list[str] = []
        if doc_name:
            safe_doc = doc_name.replace('"', '\\"')
            conditions.append(f'doc_name == "{safe_doc}"')
        if figure:
            safe_fig = figure.replace('"', '\\"')
            conditions.append(f'ARRAY_CONTAINS(figures, "{safe_fig}")')
        expr = " and ".join(conditions)

        try:
            res = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=top_k,
                filter=expr,
                output_fields=[
                    "id",
                    "doc_id",
                    "doc_name",
                    "chapter_num",
                    "chapter_title",
                    "chunk_index",
                    "content",
                    "figures",
                ],
                search_params={"metric_type": "COSINE"},
            )
        except Exception:
            # 兜底：若集合尚未加载则显式 load 后重试一次
            self._loaded = False
            self.client.load_collection(self.collection_name)
            self._loaded = True
            res = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=top_k,
                filter=expr,
                output_fields=[
                    "id",
                    "doc_id",
                    "doc_name",
                    "chapter_num",
                    "chapter_title",
                    "chunk_index",
                    "content",
                    "figures",
                ],
                search_params={"metric_type": "COSINE"},
            )
        hits = res[0] if res else []
        out: list[dict[str, Any]] = []
        for h in hits:
            entity = h.get("entity", {})
            out.append(
                {
                    "id": entity.get("id", h.get("id")),
                    "doc_id": entity.get("doc_id", ""),
                    "doc_name": entity.get("doc_name", ""),
                    "chapter_num": entity.get("chapter_num", 0),
                    "chapter_title": entity.get("chapter_title", ""),
                    "chunk_index": entity.get("chunk_index", 0),
                    "content": entity.get("content", ""),
                    "figures": list(entity.get("figures", []) or []),
                    "cosine": float(h.get("distance", 0.0)),
                }
            )
        return out
