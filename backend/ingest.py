import argparse
import time

from .config import DEFAULT_CORPORA
from .rag_service import RagService


def main() -> None:
    parser = argparse.ArgumentParser(description="将《三国演义》《红楼梦》《水浒传》《西游记》等默认语料切分并索引到 Milvus")
    parser.add_argument("--force", action="store_true", help="即使已存在也强制重新索引")
    args = parser.parse_args()

    svc = RagService()
    existing_count = svc.store.count()
    existing_docs = svc.registry.load_documents()
    existing_ids = {d.get("id") for d in existing_docs}

    for doc_id, corpus_path in DEFAULT_CORPORA:
        if not corpus_path.exists():
            print(f"未找到语料文件: {corpus_path}，跳过。")
            continue

        if existing_count > 0 and doc_id in existing_ids and not args.force:
            print(f"文档 {doc_id} ({corpus_path.name}) 已在知识库中记录（Milvus 总行数 {existing_count}），跳过索引（如需重建请加 --force）。")
            continue

        print(f"开始解析并索引 [{doc_id}]: {corpus_path.name} ...")
        t0 = time.time()

        def on_progress(done: int, total: int) -> None:
            if done % 100 == 0 or done == total:
                pct = done * 100 / max(1, total)
                print(f"  Embedding 进度: {done}/{total} ({pct:.1f}%)", flush=True)

        meta = svc.ingest_file(
            file_path=corpus_path,
            doc_id=doc_id,
            doc_name=corpus_path.name,
            on_progress=on_progress,
        )
        elapsed = time.time() - t0
        existing_count = svc.store.count()
        print(
            f"索引完成！文档: {meta['name']} | 回目: {meta['chapters']} | "
            f"切片: {meta['chunks']} | 耗时: {elapsed:.1f}s"
        )


if __name__ == "__main__":
    main()
