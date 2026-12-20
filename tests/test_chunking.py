import pytest

import json
from pathlib import Path

from chunking import (
    ARTICLE_HEADING,
    ARTICLE_MAX_CHARS,
    chunk_pages,
    chunk_pages_by_article,
    chunk_pages_by_article_capped,
    split_at_article_headings,
    split_at_article_headings_numbered,
    split_long_text,
    split_text,
)


# ---------- split_text: basic behaviour ----------

def test_no_overlap_cuts_into_equal_pieces():
    assert split_text("abcdefghij", chunk_size=4, overlap=0) == ["abcd", "efgh", "ij"]


def test_no_overlap_pieces_rebuild_the_original_text():
    text = "abcdefghijklmnopqrstuvwxyz"
    assert "".join(split_text(text, chunk_size=5, overlap=0)) == text


def test_overlap_gives_expected_chunks():
    # step = 4 - 2 = 2, so chunks start at 0, 2, 4, 6
    assert split_text("abcdefghij", chunk_size=4, overlap=2) == [
        "abcd", "cdef", "efgh", "ghij",
    ]


def test_overlap_is_really_shared_between_neighbours():
    chunks = split_text("abcdefghijklmnopqrst", chunk_size=6, overlap=2)
    for left, right in zip(chunks, chunks[1:]):
        assert left[-2:] == right[:2]


def test_no_chunk_is_longer_than_chunk_size():
    chunks = split_text("x" * 103, chunk_size=10, overlap=3)
    assert all(len(c) <= 10 for c in chunks)


# ---------- split_text: no empty chunks ----------

def test_no_empty_chunks_with_lots_of_whitespace():
    text = "abc" + " " * 30 + "def" + "\n" * 20 + "ghi"
    chunks = split_text(text, chunk_size=5, overlap=1)
    assert chunks  # something came out
    assert all(c.strip() != "" for c in chunks)


def test_empty_text_gives_no_chunks():
    assert split_text("", chunk_size=10, overlap=2) == []


def test_whitespace_only_text_gives_no_chunks():
    assert split_text("   \n\n\t  ", chunk_size=4, overlap=1) == []


# ---------- split_text: edge cases ----------

def test_text_shorter_than_chunk_size_gives_one_chunk():
    assert split_text("hello", chunk_size=100, overlap=10) == ["hello"]


def test_text_exactly_chunk_size_gives_one_chunk():
    assert split_text("abcd", chunk_size=4, overlap=2) == ["abcd"]


def test_overlap_of_chunk_size_minus_one_still_finishes():
    # step = 1, the slowest possible walk. Must stop, not loop forever.
    assert split_text("abcde", chunk_size=3, overlap=2) == ["abc", "bcd", "cde"]


def test_chunk_size_of_one():
    assert split_text("abc", chunk_size=1, overlap=0) == ["a", "b", "c"]


def test_overlap_default_is_zero():
    assert split_text("abcdef", chunk_size=3) == ["abc", "def"]


@pytest.mark.parametrize("size, overlap", [
    (0, 0),    # chunk_size must be > 0
    (-5, 0),   # negative size
    (5, -1),   # negative overlap
    (5, 5),    # overlap equal to size
    (5, 9),    # overlap bigger than size
])
def test_bad_settings_raise_value_error(size, overlap):
    with pytest.raises(ValueError):
        split_text("some text here", chunk_size=size, overlap=overlap)


# ---------- chunk_pages: page numbers and ids ----------

PAGES = [
    {"page_number": 1, "text": "abcdefghij"},
    {"page_number": 2, "text": ""},            # empty page
    {"page_number": 3, "text": "klmnopqrst"},
]


def test_every_chunk_keeps_its_page_number():
    chunks = chunk_pages(PAGES, chunk_size=4, overlap=0)
    page1_text = [c["text"] for c in chunks if c["page_number"] == 1]
    page3_text = [c["text"] for c in chunks if c["page_number"] == 3]
    assert page1_text == ["abcd", "efgh", "ij"]
    assert page3_text == ["klmn", "opqr", "st"]


def test_empty_page_produces_no_chunks_and_not_page_2():
    chunks = chunk_pages(PAGES, chunk_size=4, overlap=0)
    assert 2 not in {c["page_number"] for c in chunks}


def test_chunks_do_not_cross_page_boundaries():
    chunks = chunk_pages(PAGES, chunk_size=4, overlap=2)
    for c in chunks:
        original = next(p for p in PAGES if p["page_number"] == c["page_number"])
        assert c["text"] in original["text"]


def test_chunk_ids_are_unique_and_readable():
    chunks = chunk_pages(PAGES, chunk_size=4, overlap=0)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "p1_c0"
    assert ids[1] == "p1_c1"
    assert "p3_c0" in ids


def test_every_chunk_has_the_three_expected_fields():
    chunks = chunk_pages(PAGES, chunk_size=4, overlap=1)
    for c in chunks:
        assert set(c) == {"chunk_id", "page_number", "text"}


def test_chunk_pages_with_no_pages():
    assert chunk_pages([], chunk_size=10, overlap=2) == []


# ---------- cutting at Article headings ----------

PAGE_TEXT = (
    "end of the previous article. \n"
    "Article 5 \n"
    "Principles \n"
    "1. text of five \n"
    "Article 6 \n"
    "Lawfulness \n"
    "1. text of six, see Article 9(1) \n"
)


def test_split_starts_a_new_piece_at_each_heading():
    pieces = split_at_article_headings(PAGE_TEXT)
    assert len(pieces) == 3
    assert pieces[0] == "end of the previous article."          # continuation piece
    assert pieces[1].startswith("Article 5") and "text of five" in pieces[1]
    assert pieces[2].startswith("Article 6") and "text of six" in pieces[2]


def test_split_does_not_cut_at_references_inside_sentences():
    # Only lines that are exactly "Article <number>" are headings. A line that merely
    # ends with "Article 6", or contains "Article 89(1)", must not cut the text.
    text = "Article 5\nsee Article 6\nand pursuant to Article 89(1) here\nArticle 7\nmore"
    pieces = split_at_article_headings(text)
    assert len(pieces) == 2
    assert pieces[0] == "Article 5\nsee Article 6\nand pursuant to Article 89(1) here"
    assert pieces[1] == "Article 7\nmore"


def test_split_heading_at_the_very_start_gives_no_empty_first_piece():
    pieces = split_at_article_headings("Article 1\nfirst\nArticle 2\nsecond")
    assert [p.split("\n")[0] for p in pieces] == ["Article 1", "Article 2"]


def test_split_page_without_headings_is_one_piece():
    assert split_at_article_headings("just some text\nmore text") == ["just some text\nmore text"]


def test_split_empty_or_blank_page_gives_no_pieces():
    assert split_at_article_headings("") == []
    assert split_at_article_headings("  \n \n") == []


def test_chunk_pages_by_article_keeps_page_numbers_and_makes_unique_ids():
    pages = [
        {"page_number": 7, "text": PAGE_TEXT},
        {"page_number": 8, "text": "Article 7\nbody"},
        {"page_number": 9, "text": ""},
    ]
    chunks = chunk_pages_by_article(pages)
    assert [c["page_number"] for c in chunks] == [7, 7, 7, 8]
    ids = [c["chunk_id"] for c in chunks]
    assert ids == ["p7_c0", "p7_c1", "p7_c2", "p8_c0"]
    assert all(c["text"].strip() for c in chunks)
    assert all(set(c) == {"chunk_id", "page_number", "text"} for c in chunks)


def test_chunk_pages_by_article_with_no_pages():
    assert chunk_pages_by_article([]) == []


PAGES_JSON = Path(__file__).resolve().parent.parent / "data" / "pages.json"


def test_real_gdpr_pages_have_headings_for_articles_1_to_99_in_order():
    pages = json.loads(PAGES_JSON.read_text(encoding="utf-8"))
    numbers = [int(n) for p in pages for n in ARTICLE_HEADING.findall(p["text"])]
    assert numbers == list(range(1, 100))


def test_real_gdpr_every_article_heading_starts_a_chunk():
    pages = json.loads(PAGES_JSON.read_text(encoding="utf-8"))
    chunks = chunk_pages_by_article([p for p in pages if p["page_number"] >= 32])
    starting_with_heading = [c for c in chunks if ARTICLE_HEADING.match(c["text"])]
    assert len(starting_with_heading) == 99
    assert all(c["page_number"] >= 32 for c in chunks)


# ---------- splitting a long text between lines ----------

def test_default_cap_is_1000_characters():
    assert ARTICLE_MAX_CHARS == 1000


def test_split_long_text_short_text_is_one_piece():
    assert split_long_text("line one\nline two", 100) == ["line one\nline two"]


def test_split_long_text_packs_whole_lines_under_the_cap():
    text = "\n".join(["aaaa"] * 6)  # six lines of 4 characters
    pieces = split_long_text(text, 10)  # two lines fit (9 chars), three do not (14)
    assert pieces == ["aaaa\naaaa", "aaaa\naaaa", "aaaa\naaaa"]


def test_split_long_text_never_cuts_inside_a_line_that_fits():
    lines = [f"line number {i:02d}" for i in range(30)]
    pieces = split_long_text("\n".join(lines), 80)
    assert len(pieces) > 1
    assert all(len(p) <= 80 for p in pieces)
    assert all(line in lines for p in pieces for line in p.split("\n"))


def test_split_long_text_cuts_a_single_overlong_line_by_characters():
    assert split_long_text("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


def test_split_long_text_loses_no_text():
    text = "\n".join(f"some words on line {i}" for i in range(40))
    pieces = split_long_text(text, 120)
    assert "".join("".join(p.split()) for p in pieces) == "".join(text.split())


def test_split_long_text_blank_text_gives_no_pieces():
    assert split_long_text("", 10) == []
    assert split_long_text("  \n \n", 10) == []


@pytest.mark.parametrize("bad", [0, -5])
def test_split_long_text_bad_cap_raises(bad):
    with pytest.raises(ValueError):
        split_long_text("text", bad)


# ---------- numbered pieces and capped Article chunks ----------

def test_numbered_split_gives_article_numbers_and_none_for_the_continuation():
    pairs = split_at_article_headings_numbered("tail\nArticle 5\nbody five\nArticle 6\nbody six")
    assert [n for n, _ in pairs] == [None, 5, 6]
    assert pairs[1][1] == "Article 5\nbody five"


CAPPED_PAGES = [
    {"page_number": 3, "text": "intro before any article\nArticle 1\nline a\nline b\n"},
    {"page_number": 4, "text": "line c, still Article 1\nArticle 2\nline d\n"},
]


def test_capped_every_piece_keeps_its_page_and_article_number():
    chunks = chunk_pages_by_article_capped(CAPPED_PAGES, max_chars=1000)
    assert [(c["page_number"], c["article"]) for c in chunks] == [(3, None), (3, 1), (4, 1), (4, 2)]
    assert [c["chunk_id"] for c in chunks] == ["p3_c0", "p3_c1", "p4_c0", "p4_c1"]
    assert all(set(c) == {"chunk_id", "page_number", "article", "text"} for c in chunks)


def test_capped_long_article_is_split_and_every_part_keeps_page_and_article():
    body = "\n".join(f"line number {i:02d}" for i in range(30))
    pages = [{"page_number": 5, "text": "Article 7\n" + body}]
    chunks = chunk_pages_by_article_capped(pages, max_chars=100)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 100 for c in chunks)
    assert all(c["page_number"] == 5 and c["article"] == 7 for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert chunks[0]["text"].startswith("Article 7")


def test_capped_with_no_pages_or_blank_pages():
    assert chunk_pages_by_article_capped([]) == []
    assert chunk_pages_by_article_capped([{"page_number": 1, "text": "  \n"}]) == []


def _real_pages_from_32():
    pages = json.loads(PAGES_JSON.read_text(encoding="utf-8"))
    return [p for p in pages if p["page_number"] >= 32]


def test_real_gdpr_capped_chunks_respect_the_cap_and_keep_numbers():
    chunks = chunk_pages_by_article_capped(_real_pages_from_32(), max_chars=1000)
    assert all(len(c["text"]) <= 1000 for c in chunks)
    assert {c["article"] for c in chunks if c["article"] is not None} == set(range(1, 100))
    # Only the text before "Article 1" (on page 32) has no Article number.
    assert [c["page_number"] for c in chunks if c["article"] is None] == [32]
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_real_gdpr_capped_chunks_lose_no_text():
    pages = _real_pages_from_32()
    chunks = chunk_pages_by_article_capped(pages, max_chars=1000)
    for page in pages:
        kept = "".join("".join(c["text"].split()) for c in chunks if c["page_number"] == page["page_number"])
        assert kept == "".join(page["text"].split())
