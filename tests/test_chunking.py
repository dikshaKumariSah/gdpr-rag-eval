import pytest

from chunking import chunk_pages, split_text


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
