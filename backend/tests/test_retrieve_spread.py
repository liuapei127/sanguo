"""Selection rules that keep a later scene from being crowded out."""

import json
import unittest
from types import SimpleNamespace

from rank_bm25 import BM25Okapi

from backend.config import CHUNKS_CACHE_FILE
from backend.rag_service import (
    RagService,
    _rare_focus_chunk,
    select_spread,
    split_subquestions,
    tokenize_zh,
)


class SpreadSelectionTests(unittest.TestCase):
    def test_split_keeps_each_ask(self):
        parts = split_subquestions(
            "武松在景阳冈打虎之前，酒店招旗上写着什么？他前后一共喝了多少碗酒？哨棒后来为什么没能用来打虎？"
        )
        self.assertEqual(
            parts,
            [
                "武松在景阳冈打虎之前，酒店招旗上写着什么",
                "他前后一共喝了多少碗酒",
                "哨棒后来为什么没能用来打虎",
            ],
        )
        self.assertEqual(split_subquestions("林冲为什么上梁山？"), [])

    def test_seed_keeps_a_later_chunk_beside_a_high_score_neighbor(self):
        ranked = [
            {"id": "wine", "doc_name": "水浒传.txt", "chapter_num": 22, "chunk_index": 415, "rrf": 0.05},
            {"id": "before", "doc_name": "水浒传.txt", "chapter_num": 22, "chunk_index": 420, "rrf": 0.04},
            {"id": "fight", "doc_name": "水浒传.txt", "chapter_num": 22, "chunk_index": 421, "rrf": 0.01},
            {"id": "tail", "doc_name": "水浒传.txt", "chapter_num": 22, "chunk_index": 428, "rrf": 0.03},
        ]
        chosen = select_spread(ranked, top_k=3, seed_ids=["wine", "fight"])
        self.assertEqual([item["id"] for item in chosen], ["wine", "fight", "tail"])

    def test_different_chapters_stay_in_score_order(self):
        ranked = [
            {"id": "a", "doc_name": "水浒传.txt", "chapter_num": 22, "chunk_index": 415, "rrf": 0.05},
            {"id": "b", "doc_name": "水浒传.txt", "chapter_num": 23, "chunk_index": 430, "rrf": 0.04},
        ]
        chosen = select_spread(ranked, top_k=2)
        self.assertEqual([item["id"] for item in chosen], ["a", "b"])

    def test_a_unique_term_can_sit_just_outside_the_top_ranks(self):
        book = [
            {"id": "a", "doc_name": "红楼梦.txt", "chapter_title": "第二十回", "content": "王熙凤说了一句话"},
            {"id": "b", "doc_name": "红楼梦.txt", "chapter_title": "第二十二回", "content": "王熙凤又说了一句话"},
            {"id": "diaobao", "doc_name": "红楼梦.txt", "chapter_title": "第九十六回", "content": "只有一个掉包的法子"},
        ]
        hits = []
        for index in range(12):
            hits.append({**book[index % 2], "id": f"h{index}", "bm25": 16 - index * 0.3})
        hits.append({**book[2], "bm25": 11.8})
        picked = _rare_focus_chunk("王熙凤的掉包计是怎么说的", book, "红楼梦.txt", hits, [])
        self.assertIsNotNone(picked)
        self.assertEqual(picked["id"], "diaobao")

        stone = {"id": "stone", "doc_name": "西游记.txt", "chapter_title": "第三回", "content": "那块石头很大"}
        other = {"id": "other", "doc_name": "西游记.txt", "chapter_title": "第一回", "content": "石头很大"}
        later = [{**other, "id": f"o{index}", "bm25": 14 - index} for index in range(7)]
        later.append({**stone, "bm25": 9.2})
        self.assertIsNone(
            _rare_focus_chunk("那块石头有多大", [stone, other], "西游记.txt", later, [])
        )


class ShuihuRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CHUNKS_CACHE_FILE.exists():
            raise unittest.SkipTest("local chunk cache is not available")
        chunks = json.loads(CHUNKS_CACHE_FILE.read_text(encoding="utf-8"))
        cls.chunks = [chunk for chunk in chunks if chunk.get("doc_name") == "水浒传.txt"]

    def retrieve(self, question: str, dense_chapters: set[int]):
        service = object.__new__(RagService)
        service._chunks = self.chunks
        service._bm25 = BM25Okapi(
            [
                tokenize_zh(f"{chunk.get('chapter_title', '')} {chunk.get('content', '')}")
                for chunk in self.chunks
            ]
        )
        dense = []
        for chapter in dense_chapters:
            chapter_chunks = sorted(
                (chunk for chunk in self.chunks if int(chunk.get("chapter_num") or 0) == chapter),
                key=lambda chunk: int(chunk.get("chunk_index") or 0),
            )
            # Pretend the vector search only saw the opening of the chapter.
            for offset, chunk in enumerate(chapter_chunks[:8]):
                dense.append({**chunk, "cosine": 0.82 - offset * 0.02})

        def search_dense(query_vec, top_k=20, figure=None, doc_name=None):
            hits = dense
            if doc_name:
                hits = [hit for hit in hits if hit.get("doc_name") == doc_name]
            return hits[:top_k]

        service.store = SimpleNamespace(
            embedder=SimpleNamespace(embed_one=lambda text: [0.0]),
            search_dense=search_dense,
        )
        sources, _figures = service.retrieve(question, selected_book="水浒传", top_k=5)
        return "\n".join(source["full_content"] for source in sources), [source["source"] for source in sources]

    def test_jingyang_reaches_the_fight(self):
        text, titles = self.retrieve(
            "武松在景阳冈打虎之前，酒店招旗上写着什么？他前后一共喝了多少碗酒？哨棒后来为什么没能用来打虎？",
            {22},
        )
        self.assertIn("第二十二回", titles[0])
        self.assertTrue(all("第二十二回" in title for title in titles), titles)
        self.assertIn("三碗不过冈", text)
        self.assertIn("一扑", text)
        self.assertIn("一掀", text)
        self.assertIn("哨棒折", text)

    def test_wudalang_reaches_the_poison(self):
        text, titles = self.retrieve(
            "潘金莲和西门庆是怎样害死武大郎的？出这个主意的人是谁？",
            {24},
        )
        self.assertTrue(any("第二十四回" in title for title in titles), titles)
        self.assertIn("砒霜", text)


class RareTermRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CHUNKS_CACHE_FILE.exists():
            raise unittest.SkipTest("local chunk cache is not available")
        chunks = json.loads(CHUNKS_CACHE_FILE.read_text(encoding="utf-8"))
        cls.books = {}
        cls.indexes = {}
        for doc_name in ("红楼梦.txt", "西游记.txt", "三国演义.txt"):
            book = [chunk for chunk in chunks if chunk.get("doc_name") == doc_name]
            cls.books[doc_name] = book
            cls.indexes[doc_name] = BM25Okapi(
                [
                    tokenize_zh(f"{chunk.get('chapter_title', '')} {chunk.get('content', '')}")
                    for chunk in book
                ]
            )

    def retrieve(self, book_label: str, doc_name: str, question: str, dense_chapters: set[int]):
        chunks = self.books[doc_name]
        service = object.__new__(RagService)
        service._chunks = chunks
        service._bm25 = self.indexes[doc_name]
        dense = []
        for chapter in dense_chapters:
            chapter_chunks = sorted(
                (chunk for chunk in chunks if int(chunk.get("chapter_num") or 0) == chapter),
                key=lambda chunk: int(chunk.get("chunk_index") or 0),
            )
            for offset, chunk in enumerate(chapter_chunks[:8]):
                dense.append({**chunk, "cosine": 0.82 - offset * 0.02})

        def search_dense(query_vec, top_k=20, figure=None, doc_name=None):
            hits = dense
            if doc_name:
                hits = [hit for hit in hits if hit.get("doc_name") == doc_name]
            return hits[:top_k]

        service.store = SimpleNamespace(
            embedder=SimpleNamespace(embed_one=lambda text: [0.0]),
            search_dense=search_dense,
        )
        sources, _figures = service.retrieve(question, selected_book=book_label, top_k=5)
        return "\n".join(source["full_content"] for source in sources), [source["source"] for source in sources]

    def test_diaobao_keeps_the_rare_word(self):
        text, titles = self.retrieve(
            "红楼梦",
            "红楼梦.txt",
            "王熙凤的掉包计是怎么说的？后来黛玉和宝钗各自怎样？",
            {20, 12, 3},
        )
        self.assertTrue(any("第九十六回" in title for title in titles), titles)
        self.assertIn("掉包", text)

    def test_baigu_uses_the_edition_name(self):
        text, titles = self.retrieve(
            "西游记",
            "西游记.txt",
            "白骨精的本相是怎么露出来的？唐僧为什么赶孙悟空走？",
            {31, 57},
        )
        self.assertTrue(any("第二十七回" in title for title in titles), titles)
        self.assertIn("白骨夫人", text)

    def test_bimawen_reaches_the_rank(self):
        text, titles = self.retrieve(
            "西游记",
            "西游记.txt",
            "玉帝封孙悟空做什么官？这个官是几品？悟空为什么不受？",
            {4},
        )
        self.assertTrue(all("第四回" in title for title in titles), titles)
        self.assertIn("未入流", text)

    def test_common_question_words_do_not_leave_the_chapter(self):
        text, titles = self.retrieve(
            "红楼梦",
            "红楼梦.txt",
            "刘姥姥为什么第一次进荣国府？她说谋事在人那句话是在什么情况下说的？",
            {6},
        )
        self.assertTrue(all("第六回" in title for title in titles), titles)
        self.assertIn("谋事在人", text)

        text, titles = self.retrieve(
            "西游记",
            "西游记.txt",
            "孙悟空是怎么出生的？花果山上那块仙石有多大？",
            {1},
        )
        self.assertTrue(all("第一回" in title for title in titles), titles)
        self.assertIn("花果山", text)

        text, titles = self.retrieve(
            "三国演义",
            "三国演义.txt",
            "空城计里诸葛亮手里有多少兵？他在西城城楼上做了什么，司马懿为什么退兵？",
            {95},
        )
        self.assertTrue(all("第九十五回" in title for title in titles), titles)
        self.assertIn("二千五百", text)


if __name__ == "__main__":
    unittest.main()
