import numpy as np
import pytest

from search import (
    DB_PATH,
    RERANK_CANDIDATES,
    RERANKER_NAME,
    format_results,
    rerank_chunks,
    search,
    search_with_candidates,
)


# ---------- fakes: small stand-ins so tests need no model and no database ----------

class FakeModel:
    """Pretends to be the embedding model. Remembers what it was asked."""

    def __init__(self):
        self.seen_texts = None

    def encode(self, texts, normalize_embeddings=False):
        self.seen_texts = texts
        return np.array([[0.1, 0.2, 0.3]])  # one fake embedding per text


class FakeCollection:
    """Pretends to be a ChromaDB collection and returns 3 canned chunks."""

    def __init__(self):
        self.last_n_results = None

    def query(self, query_embeddings, n_results):
        self.last_n_results = n_results
        return {
            "ids": [["p5_c0", "p9_c2", "p5_c1"]],
            "documents": [["text A", "text B", "text C"]],
            "metadatas": [[{"page_number": 5}, {"page_number": 9}, {"page_number": 5}]],
            "distances": [[0.1, 0.2, 0.3]],
        }


# ---------- format_results ----------

def test_format_results_keeps_page_numbers_text_and_order():
    raw = FakeCollection().query([[0.0]], 3)
    results = format_results(raw)
    assert [r["page_number"] for r in results] == [5, 9, 5]
    assert [r["text"] for r in results] == ["text A", "text B", "text C"]
    assert [r["chunk_id"] for r in results] == ["p5_c0", "p9_c2", "p5_c1"]
    assert results[0]["distance"] == 0.1


def test_format_results_returns_the_article_number_when_the_index_has_one():
    raw = {
        "ids": [["p9_c0", "p9_c1"]],
        "documents": [["a", "b"]],
        "metadatas": [[{"page_number": 9, "article": 5}, {"page_number": 9}]],
        "distances": [[0.1, 0.2]],
    }
    results = format_results(raw)
    assert results[0]["article"] == 5
    assert results[1]["article"] is None  # an index without Article numbers still works


def test_format_results_with_no_matches_gives_empty_list():
    raw = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    assert format_results(raw) == []


# ---------- search (using the fakes) ----------

def test_search_returns_chunks_with_page_numbers():
    results = search("anything", k=3, model=FakeModel(), collection=FakeCollection())
    assert len(results) == 3
    assert all("page_number" in r for r in results)


def test_search_passes_k_to_the_database():
    collection = FakeCollection()
    search("anything", k=4, model=FakeModel(), collection=collection)
    assert collection.last_n_results == 4


def test_search_embeds_the_question_text():
    model = FakeModel()
    search("What is a controller?", k=2, model=model, collection=FakeCollection())
    assert model.seen_texts == ["What is a controller?"]


def test_search_with_missing_index_folder_raises_clearly(tmp_path):
    missing = tmp_path / "no_such_index"
    with pytest.raises(FileNotFoundError):
        search("anything", k=3, model=FakeModel(), db_path=missing)
    assert not missing.exists()  # and it did not quietly create an empty folder


@pytest.mark.parametrize("bad_k", [0, -1])
def test_search_rejects_bad_k(bad_k):
    with pytest.raises(ValueError):
        search("anything", k=bad_k, model=FakeModel(), collection=FakeCollection())


# ---------- re-ranking (with a fake cross-encoder) ----------

class FakeReranker:
    """Pretends to be a cross-encoder: gives a fixed score to each chunk text."""

    def __init__(self, scores_by_text):
        self.scores_by_text = scores_by_text
        self.seen_pairs = None

    def predict(self, pairs):
        self.seen_pairs = pairs
        return [self.scores_by_text[text] for _question, text in pairs]


class ExplodingReranker:
    """Fails if it is ever used. Proves a code path does NOT re-rank."""

    def predict(self, pairs):
        raise AssertionError("the re-ranker must not be used here")


# FakeCollection returns: text A (page 5), text B (page 9), text C (page 5)
SCORES = {"text A": 0.1, "text B": 0.9, "text C": 0.5}  # best order: B, C, A


def test_reranker_model_name_and_candidate_count():
    assert RERANKER_NAME == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert RERANK_CANDIDATES == 20


def test_rerank_chunks_orders_by_score_and_keeps_k():
    chunks = format_results(FakeCollection().query([[0.0]], 3))
    best = rerank_chunks("q", chunks, FakeReranker(SCORES), k=2)
    assert [c["text"] for c in best] == ["text B", "text C"]
    assert [c["page_number"] for c in best] == [9, 5]


def test_rerank_chunks_adds_score_without_changing_the_input():
    chunks = format_results(FakeCollection().query([[0.0]], 3))
    best = rerank_chunks("q", chunks, FakeReranker(SCORES), k=3)
    assert best[0]["rerank_score"] == 0.9
    assert all("rerank_score" not in c for c in chunks)  # original dicts untouched


def test_rerank_chunks_gives_the_reranker_question_text_pairs():
    chunks = format_results(FakeCollection().query([[0.0]], 3))
    reranker = FakeReranker(SCORES)
    rerank_chunks("my question", chunks, reranker, k=1)
    assert reranker.seen_pairs == [("my question", "text A"), ("my question", "text B"), ("my question", "text C")]


def test_rerank_chunks_with_no_chunks_returns_empty_without_calling_reranker():
    assert rerank_chunks("q", [], ExplodingReranker(), k=5) == []


def test_default_search_does_not_rerank_and_asks_for_k_chunks():
    collection = FakeCollection()
    results = search("q", k=3, model=FakeModel(), collection=collection, reranker=ExplodingReranker())
    assert collection.last_n_results == 3
    assert [r["text"] for r in results] == ["text A", "text B", "text C"]  # original order
    assert all("rerank_score" not in r for r in results)


def test_search_with_rerank_fetches_candidates_then_returns_best_k():
    collection = FakeCollection()
    results = search("q", k=2, model=FakeModel(), collection=collection,
                     rerank=True, reranker=FakeReranker(SCORES))
    assert collection.last_n_results == 20  # it fetched the 20 candidates
    assert [r["text"] for r in results] == ["text B", "text C"]


def test_search_with_candidates_returns_both_lists():
    out = search_with_candidates("q", k=1, candidates=3, model=FakeModel(),
                                 collection=FakeCollection(), reranker=FakeReranker(SCORES))
    assert [r["text"] for r in out["results"]] == ["text B"]
    assert [c["text"] for c in out["candidates"]] == ["text A", "text B", "text C"]  # pre-rerank order


def test_candidates_must_be_at_least_k():
    with pytest.raises(ValueError):
        search_with_candidates("q", k=5, candidates=3, model=FakeModel(),
                               collection=FakeCollection(), reranker=FakeReranker(SCORES))


def test_rerank_search_still_rejects_bad_k():
    with pytest.raises(ValueError):
        search("q", k=0, rerank=True, model=FakeModel(), collection=FakeCollection(),
               reranker=FakeReranker(SCORES))


# ---------- one real test (skipped if the index has not been built yet) ----------

@pytest.mark.skipif(not DB_PATH.exists(), reason="run src/build_index.py first")
def test_real_index_returns_five_results_with_integer_pages():
    results = search("What is the definition of personal data?", k=5)
    assert len(results) == 5
    assert all(isinstance(r["page_number"], int) for r in results)
    assert all(r["text"].strip() for r in results)
