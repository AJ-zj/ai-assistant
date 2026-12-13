"""Structural token chunking: abstract integrity, headings, anchors and noise."""

import unittest

from langchain_core.documents import Document

from knowledgebase_server.loader.load import (
    CHUNK_MAX_TOKENS, count_tokens, split_documents,
)

_ABSTRACT = " ".join(
    ["Accurate state-of-health estimation is critical for reliable batteries."] * 80
)
_BODY = " ".join(
    ["The proposed model estimates degradation dynamics with physical constraints."] * 20
)


def _paper() -> list[Document]:
    return [
        Document(
            page_content=(
                "Article\nhttps://doi.org/10.1000/demo\n\n"
                "Physics-informed neural network for batteries\n\n"
                f"{_ABSTRACT}\n\n"
                "In recent years, lithium-ion batteries are widely deployed."
            ),
            metadata={"source": "paper.pdf", "page": 1},
        ),
        Document(
            page_content=(
                f"## Results\n\n{_BODY}\n\n"
                f"## Methods\n\n{_BODY}"
            ),
            metadata={"source": "paper.pdf", "page": 2},
        ),
        Document(
            page_content="## Acknowledgements\n\nWe thank the reviewers.\n\n"
                         "## References\n\n1. Example reference.",
            metadata={"source": "paper.pdf", "page": 3},
        ),
    ]


class StructuralChunkingTest(unittest.TestCase):
    def setUp(self):
        self.chunks = split_documents(_paper())
        self.by_section = {}
        for chunk in self.chunks:
            self.by_section.setdefault(chunk.metadata.get("section"), []).append(chunk)

    def test_abstract_is_one_complete_chunk(self):
        abstract = [chunk for chunk in self.chunks if chunk.metadata.get("abstract")]
        self.assertEqual(len(abstract), 1)
        self.assertEqual(abstract[0].metadata["section"], "Abstract")
        self.assertEqual(abstract[0].metadata["page"], 1)
        self.assertEqual(abstract[0].page_content.count("Accurate state-of-health"), 80)
        self.assertGreater(count_tokens(abstract[0].page_content), CHUNK_MAX_TOKENS)

    def test_headings_produce_section_anchors_with_first_sentence(self):
        anchors = {chunk.metadata["section"]: chunk for chunk in self.chunks if chunk.metadata.get("anchor")}
        self.assertIn("Introduction", anchors)
        self.assertIn("Results", anchors)
        self.assertIn("Methods", anchors)
        self.assertTrue(anchors["Results"].page_content.startswith("Results"))
        self.assertIn("proposed model estimates degradation", anchors["Results"].page_content)
        self.assertEqual(anchors["Results"].metadata["page"], 2)

    def test_normal_chunks_stay_within_token_budget_and_keep_metadata(self):
        normal = [
            chunk for chunk in self.chunks
            if not chunk.metadata.get("abstract") and not chunk.metadata.get("anchor")
        ]
        self.assertTrue(normal)
        for chunk in normal:
            with self.subTest(section=chunk.metadata.get("section")):
                self.assertLessEqual(count_tokens(chunk.page_content), CHUNK_MAX_TOKENS)
                self.assertIn(chunk.metadata.get("page"), (1, 2))
        self.assertEqual([chunk.metadata["chunk_index"] for chunk in self.chunks],
                         list(range(len(self.chunks))))

    def test_references_and_acknowledgements_do_not_reach_the_index(self):
        text = " ".join(chunk.page_content for chunk in self.chunks)
        self.assertNotIn("Example reference", text)
        self.assertNotIn("thank the reviewers", text)

    def test_explicit_character_sizes_keep_legacy_behaviour(self):
        chunks = split_documents(_paper(), 80, 8)
        self.assertTrue(all(len(chunk.page_content) <= 80 for chunk in chunks))
        self.assertTrue(all(not chunk.metadata.get("anchor") for chunk in chunks))

    def test_sparse_pages_keep_separate_chunks(self):
        pages = [
            Document(page_content="First page", metadata={"source": "a.pdf", "page": 1}),
            Document(page_content="Second page", metadata={"source": "a.pdf", "page": 2}),
        ]
        chunks = split_documents(pages)
        self.assertEqual([(c.metadata["page"], c.page_content) for c in chunks],
                         [(1, "First page"), (2, "Second page")])

    def test_parent_heading_without_prose_does_not_emit_heading_only_anchor(self):
        docs = [Document(
            page_content=(
                f"# Abstract\n\n{_ABSTRACT}\n\n"
                "# Introduction\n\nOpening introduction sentence.\n\n"
                "## Results\n\n### Framework overview\n\nMain framework sentence."
            ),
            metadata={"source": "paper.pdf", "page": 1},
        )]
        chunks = split_documents(docs)
        anchors = [chunk.page_content for chunk in chunks if chunk.metadata.get("anchor")]
        self.assertEqual(anchors, [
            "Introduction\nOpening introduction sentence",
            "Framework overview\nMain framework sentence",
        ])


if __name__ == "__main__":
    unittest.main(verbosity=2)
