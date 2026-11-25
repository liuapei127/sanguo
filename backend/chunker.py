import re
from dataclasses import dataclass, asdict
from typing import Iterable

from .config import CHUNK_SIZE, CHUNK_OVERLAP
from .figures import extract_figures, infer_book_from_doc

CHAPTER_RE = re.compile(
    r"^\s*第([一二三四五六七八九十百零〇两\d]+)回[\s　]+(.+?)\s*$"
)
PROLOGUE_RE = re.compile(r"^\s*楔子[\s　]+(.+?)\s*$")
BOOK_TITLE_MARKERS = ("三国演义", "红楼梦", "水浒传", "西游记")

CN_NUM_MAP = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def cn_to_int(s: str) -> int:
    s = s.strip()
    if s.isdigit():
        return int(s)
    # 处理“一零零”“一一六”“一二零”等按位书写的中文数字
    if "百" not in s and "十" not in s and len(s) >= 2 and all(c in CN_NUM_MAP for c in s):
        return int("".join(str(CN_NUM_MAP[c]) for c in s))
    total = 0
    if "百" in s:
        left, s = s.split("百", 1)
        total += (CN_NUM_MAP.get(left, 1) if left else 1) * 100
    if "十" in s:
        left, s = s.split("十", 1)
        total += (CN_NUM_MAP.get(left, 1) if left else 1) * 10
    if s:
        # 去掉前导“零”
        s = s.lstrip("零〇")
        if s:
            total += CN_NUM_MAP.get(s[0], 0)
    return total


@dataclass
class TextChunk:
    id: str
    doc_id: str
    doc_name: str
    chapter_num: int
    chapter_title: str
    chunk_index: int
    content: str
    figures: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _split_long_paragraph(para: str, chunk_size: int, overlap: int) -> list[str]:
    """按中文句末标点切分超长段落，并保留重叠。"""
    sentences = re.split(r"(?<=[。！？；”」])\s*", para)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [para[i : i + chunk_size] for i in range(0, len(para), max(1, chunk_size - overlap))]

    pieces: list[str] = []
    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) <= chunk_size:
            buf = (buf + sent) if buf else sent
        else:
            if buf:
                pieces.append(buf)
                tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else buf
                buf = tail + sent
            else:
                # 极少数单句超过 chunk_size，硬切
                step = max(1, chunk_size - overlap)
                for i in range(0, len(sent), step):
                    pieces.append(sent[i : i + chunk_size])
                buf = ""
    if buf:
        pieces.append(buf)
    return pieces


def _chunk_paragraphs(
    paragraphs: Iterable[str], chunk_size: int, overlap: int
) -> list[str]:
    chunks: list[str] = []
    buf = ""

    for raw in paragraphs:
        para = re.sub(r"\s+", " ", raw).strip()
        if not para:
            continue

        if len(para) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(_split_long_paragraph(para, chunk_size, overlap))
            continue

        if not buf:
            buf = para
        elif len(buf) + 1 + len(para) <= chunk_size:
            buf = f"{buf}\n{para}"
        else:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
            # 尽量从句末后开始 overlap，避免截断半个词
            if tail:
                m = re.search(r"[。！？；\n]", tail)
                if m and m.end() < len(tail) - 10:
                    tail = tail[m.end() :].strip()
            buf = f"{tail}\n{para}".strip() if tail else para

    if buf:
        chunks.append(buf)
    return chunks


def parse_and_chunk_text(
    text: str,
    doc_id: str,
    doc_name: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> tuple[list[TextChunk], int]:
    """
    将文本按回目（若存在）与段落切分为 TextChunk 列表。
    返回 (chunks, chapter_count)。
    """
    lines = text.splitlines()
    sections: list[tuple[int, str, list[str]]] = []
    current_num = 0
    current_title = doc_name
    current_paras: list[str] = []
    chapter_count = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        m = CHAPTER_RE.match(stripped)
        prologue = PROLOGUE_RE.match(stripped) if not m else None
        if m or prologue:
            if current_paras:
                sections.append((current_num, current_title, current_paras))
                current_paras = []
            if m:
                cn_num, heading = m.group(1), m.group(2).strip()
                current_num = cn_to_int(cn_num)
                current_title = f"第{cn_num}回 · {heading}"
            else:
                current_num = 0
                current_title = f"楔子 · {prologue.group(1).strip()}"
            chapter_count += 1
        else:
            # 跳过开头纯书名行（如“《三国演义》罗贯中”“《西游记》吴承恩”）
            if (
                chapter_count == 0
                and len(stripped) < 25
                and any(marker in stripped for marker in BOOK_TITLE_MARKERS)
            ):
                continue
            current_paras.append(stripped)

    if current_paras:
        sections.append((current_num, current_title, current_paras))

    book = infer_book_from_doc(doc_name, doc_id)
    all_chunks: list[TextChunk] = []
    global_idx = 0
    for ch_num, ch_title, paras in sections:
        piece_texts = _chunk_paragraphs(paras, chunk_size=chunk_size, overlap=overlap)
        for piece in piece_texts:
            if len(piece.strip()) < 20:
                continue
            global_idx += 1
            cid = f"{doc_id}_{global_idx:05d}"
            figs = extract_figures(piece, book=book)
            all_chunks.append(
                TextChunk(
                    id=cid,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    chapter_num=ch_num,
                    chapter_title=ch_title,
                    chunk_index=global_idx,
                    content=piece,
                    figures=figs,
                )
            )

    return all_chunks, chapter_count
