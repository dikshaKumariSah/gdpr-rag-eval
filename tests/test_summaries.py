import json

import pytest

from build_index import check_summaries_option, parse_args, select_pages
from chunking import chunk_pages_by_article
from search import DB_PATH, PROJECT_ROOT
from build_index import check_safe_target
from summaries import SUMMARIES_PATH, embedding_text, load_summaries, texts_to_embed

CHUNKS = [
    {"chunk_id": "p1_c0", "page_number": 1, "text": "ORIGINAL ONE"},
    {"chunk_id": "p1_c1", "page_number": 1, "text": "ORIGINAL TWO"},
]


def test_summary_comes_first_then_original_text():
    assert embedding_text("SUMMARY", "ORIGINAL") == "SUMMARY\n\nORIGINAL"


def test_texts_to_embed_uses_summary_plus_text_and_leaves_chunks_unchanged():
    out = texts_to_embed(CHUNKS, {"p1_c0": "s0", "p1_c1": "s1"})
    assert out == ["s0\n\nORIGINAL ONE", "s1\n\nORIGINAL TWO"]
    assert CHUNKS[0]["text"] == "ORIGINAL ONE"  # what gets stored is still the original


def test_missing_summary_is_an_error():
    with pytest.raises(ValueError):
        texts_to_embed(CHUNKS, {"p1_c0": "s0"})


def test_load_summaries_reads_the_summaries_key(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"_note": "x", "summaries": {"a": "b"}}), encoding="utf-8")
    assert load_summaries(f) == {"a": "b"}


def test_real_summary_file_covers_exactly_the_article_chunks_from_page_32():
    pages = json.load(open(PROJECT_ROOT / "data" / "pages.json", encoding="utf-8"))
    chunks = chunk_pages_by_article(select_pages(pages, 32))
    summaries = load_summaries()
    assert set(summaries) == {c["chunk_id"] for c in chunks}
    assert len(chunks) == 148
    assert all(s.strip() for s in summaries.values())


def test_summary_file_says_it_was_written_by_claude():
    note = json.load(open(SUMMARIES_PATH, encoding="utf-8"))["_note"]
    assert "Claude" in note


def test_with_summaries_option_defaults_to_off():
    assert parse_args([]).with_summaries is False
    assert parse_args(["--with-summaries"]).with_summaries is True


def test_with_summaries_only_for_article_chunking_from_page_32():
    check_summaries_option(True, 32, "article")  # fine
    check_summaries_option(False, 1, "fixed")  # off: anything goes
    for first_page, chunking in [(1, "article"), (32, "fixed"), (32, "article-capped")]:
        with pytest.raises(ValueError):
            check_summaries_option(True, first_page, chunking)


def test_summary_index_cannot_go_into_the_default_folder():
    with pytest.raises(ValueError):
        check_safe_target(32, DB_PATH, 800, "article")
