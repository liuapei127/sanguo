"""Score the live 水浒传 RAG with RAGAS.

The app under test is the public chat API. The judge model is the same
DashScope chat model configured in the project .env. Results are written to
backend/data/evals/, which is gitignored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import (  # noqa: E402
    DASHSCOPE_API_KEY,
    DASHSCOPE_BASE_URL,
    EMBEDDING_MODEL,
    LLM_MODEL,
)

DEFAULT_CASES = Path(__file__).with_name("shuihu_cases.json")
DEFAULT_API = os.getenv("SANGUO_API_BASE", "http://111.230.129.192:8080").rstrip("/")
REPORT_DIR = ROOT / "backend" / "data" / "evals"


def load_cases(path: Path, limit: int | None) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if limit is not None:
        return cases[:limit]
    return cases


def ask(api_base: str, book: str, question: str, top_k: int, timeout: int) -> tuple[str, list[dict]]:
    payload = json.dumps(
        {
            "question": question,
            "book": book,
            "figure": "全部",
            "top_k": top_k,
            "history": [],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{api_base}/api/chat/stream",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"chat API {exc.code}: {detail}") from exc

    answer: list[str] = []
    sources: list[dict] = []
    for block in raw.split("\n\n"):
        event = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if not event or not data:
            continue
        payload_obj = json.loads(data)
        if event == "sources":
            sources = payload_obj.get("sources") or []
        elif event == "delta":
            answer.append(payload_obj.get("content") or "")
        elif event == "error":
            raise RuntimeError(payload_obj.get("message") or "chat stream error")
    return "".join(answer).strip(), sources


def context_text(source: dict, book: str) -> str:
    book = source.get("book") or book
    title = source.get("source") or ""
    body = (source.get("full_content") or source.get("quote") or "").strip()
    return f"出处：《{book}》{title}\n原文：{body}"


def collect(api_base: str, book: str, cases: list[dict], top_k: int, timeout: int) -> list[dict]:
    rows = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] 提问：{case['question']}", flush=True)
        answer, sources = ask(api_base, book, case["question"], top_k, timeout)
        titles = [source.get("source") or "" for source in sources]
        print(f"    召回 {len(sources)} 条：{' | '.join(titles) or '（空）'}", flush=True)
        rows.append(
            {
                "id": case["id"],
                "user_input": case["question"],
                "response": answer,
                "retrieved_contexts": [context_text(source, book) for source in sources],
                "reference": case["reference"],
                "retrieved_chapters": titles,
            }
        )
    return rows


def build_judge():
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    if not DASHSCOPE_API_KEY:
        raise RuntimeError("DASHSCOPE_API_KEY 未配置，无法让 RAGAS 调用裁判模型")

    chat = ChatOpenAI(
        model=LLM_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        temperature=0,
        extra_body={"enable_thinking": False},
    )
    embed = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        check_embedding_ctx_length=False,
        tiktoken_enabled=False,
        dimensions=1024,
    )
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(embed)


def metric_value(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return round(number, 4)


def score(rows: list[dict], llm, embeddings):
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": row["user_input"],
                "response": row["response"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference"],
            }
            for row in rows
        ]
    )
    metrics = [
        Faithfulness(),
        ResponseRelevancy(strictness=1),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]
    return evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)


def main() -> None:
    parser = argparse.ArgumentParser(description="用 RAGAS 评测线上名著问答")
    parser.add_argument("--api", default=DEFAULT_API, help="名著智库 API 根地址")
    parser.add_argument("--book", default="水浒传", help="提问时限定的书名")
    parser.add_argument("--cases", default=str(DEFAULT_CASES), help="题目 JSON")
    parser.add_argument("--report", default="", help="报告文件名，默认按书名生成")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题，便于试跑")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    cases_path = Path(args.cases)
    cases = load_cases(cases_path, args.limit)
    rows = collect(args.api, args.book, cases, args.top_k, args.timeout)
    print("开始 RAGAS 打分……", flush=True)
    llm, embeddings = build_judge()
    result = score(rows, llm, embeddings)

    per_question = []
    for row, record in zip(rows, result.scores):
        per_question.append(
            {
                "id": row["id"],
                "question": row["user_input"],
                "retrieved_chapters": row["retrieved_chapters"],
                "response": row["response"],
                "scores": {key: metric_value(value) for key, value in record.items()},
            }
        )

    summary = {key: metric_value(value) for key, value in result._repr_dict.items()}
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "api": args.api,
        "book": args.book,
        "judge_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "summary": summary,
        "questions": per_question,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_name = args.report or f"{cases_path.stem.replace('_cases', '')}_ragas.json"
    out = REPORT_DIR / report_name
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nRAGAS 平均分")
    for key, value in summary.items():
        shown = "—" if value is None else f"{value:.4f}"
        print(f"  {key}: {shown}")
    print("\n逐题")
    for item in per_question:
        bits = "  ".join(f"{key}={value}" for key, value in item["scores"].items())
        print(f"- {item['id']}: {bits}")
        print(f"  召回：{' | '.join(item['retrieved_chapters']) or '（空）'}")
    print(f"\n报告已写入 {out}")


if __name__ == "__main__":
    main()
