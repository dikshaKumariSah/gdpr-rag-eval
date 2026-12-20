import numpy as np
import pytest

from search import DB_PATH, format_results, search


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


# ---------- one real test (skipped if the index has not been built yet) ----------

@pytest.mark.skipif(not DB_PATH.exists(), reason="run src/build_index.py first")
def test_real_index_returns_five_results_with_integer_pages():
    results = search("What is the definition of personal data?", k=5)
    assert len(results) == 5
    assert all(isinstance(r["page_number"], int) for r in results)
    assert all(r["text"].strip() for r in results)
