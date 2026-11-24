import argparse
import sys
import time

from .config import DEFAULT_CORPUS_FILE
from .rag_service import RagService


def main() -> None:
    parser = argparse.ArgumentParser(description="将《三国演义.txt》切分并索引到 Milvus")
    parser.add_argument("--force", action="store_true", help="即使已存在也强制重新索引")
    args = parser.parse_args()

    if not DEFAULT_CORPUS_FILE.exists():
        print(f"未找到语料文件: {DEFAULT_CORPUS_FILE}")
        sys.exit(1)

    svc = RagService()
    existing_count = svc.store.count()
    existing_docs = svc.registry.load_documents()
    has_d1 = any(d.get("id") == "d1" for d in existing_docs)

    if existing_count > 0 and has_d1 and not args.force:
        print(f"Milvus 中已有 {existing_count} 条切片且 d1 已记录，跳过索引（如需重建请加 --force）。")
        return

    print(f"开始解析并索引: {DEFAULT_CORPUS_FILE.name} ...")
    t0 = time.time()

    def on_progress(done: int, total: int) -> None:
        if done % 100 == 0 or done == total:
            pct = done * 100 / max(1, total)
            print(f"  Embedding 进度: {done}/{total} ({pct:.1f}%)", flush=True)

    meta = svc.ingest_file(
        file_path=DEFAULT_CORPUS_FILE,
        doc_id="d1",
        doc_name=DEFAULT_CORPUS_FILE.name,
        on_progress=on_progress,
    )
    elapsed = time.time() - t0
    print(
        f"索引完成！文档: {meta['name']} | 回目: {meta['chapters']} | "
        f"切片: {meta['chunks']} | 耗时: {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
