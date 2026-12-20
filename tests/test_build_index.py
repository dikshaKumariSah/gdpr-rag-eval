import pytest

from build_index import (
    CHUNK_SIZE,
    FIRST_PAGE,
    OVERLAP,
    check_safe_target,
    chunk_metadata,
    describe_chunk_lengths,
    parse_args,
    select_pages,
)
from search import DB_PATH, PROJECT_ROOT, resolve_db_path

PAGES = [{"page_number": n, "text": f"text {n}"} for n in range(1, 6)]  # pages 1..5


# ---------- select_pages ----------

def test_first_page_default_is_one():
    assert FIRST_PAGE == 1
    assert parse_args([]).first_page == 1


def test_first_page_one_keeps_every_page():
    assert [p["page_number"] for p in select_pages(PAGES, 1)] == [1, 2, 3, 4, 5]


def test_first_page_skips_earlier_pages():
    assert [p["page_number"] for p in select_pages(PAGES, 3)] == [3, 4, 5]


def test_page_numbers_and_text_are_not_changed():
    assert select_pages(PAGES, 4)[0] == {"page_number": 4, "text": "text 4"}


def test_first_page_past_the_end_raises():
    with pytest.raises(ValueError):
        select_pages(PAGES, 6)


@pytest.mark.parametrize("bad", [0, -3])
def test_first_page_below_one_raises(bad):
    with pytest.raises(ValueError):
        select_pages(PAGES, bad)


# ---------- protecting the baseline index ----------

def test_partial_index_into_default_folder_is_refused():
    with pytest.raises(ValueError):
        check_safe_target(32, DB_PATH)


def test_full_index_into_default_folder_is_allowed():
    check_safe_target(1, DB_PATH)  # no error


def test_partial_index_into_a_new_folder_is_allowed():
    check_safe_target(32, PROJECT_ROOT / "chroma_db_from_article1")  # no error


# ---------- chunk size setting ----------

def test_chunk_size_default_is_800_and_overlap_is_100():
    assert CHUNK_SIZE == 800
    assert OVERLAP == 100
    assert parse_args([]).chunk_size == 800


def test_chunk_size_can_be_set_on_the_command_line():
    assert parse_args(["--chunk-size", "400"]).chunk_size == 400


def test_other_chunk_size_into_default_folder_is_refused():
    with pytest.raises(ValueError):
        check_safe_target(1, DB_PATH, 400)


def test_other_chunk_size_into_a_new_folder_is_allowed():
    check_safe_target(32, PROJECT_ROOT / "chroma_db_from_article1_chunk400", 400)  # no error


def test_default_chunk_size_into_default_folder_is_still_allowed():
    check_safe_target(1, DB_PATH, 800)  # no error


# ---------- chunking option ----------

def test_chunking_defaults_to_fixed():
    assert parse_args([]).chunking == "fixed"


def test_chunking_article_can_be_chosen():
    assert parse_args(["--chunking", "article"]).chunking == "article"


def test_unknown_chunking_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--chunking", "semantic"])


def test_article_chunking_into_default_folder_is_refused():
    with pytest.raises(ValueError):
        check_safe_target(1, DB_PATH, 800, "article")


def test_article_chunking_into_a_new_folder_is_allowed():
    check_safe_target(32, PROJECT_ROOT / "chroma_db_by_article", 800, "article")  # no error


def test_article_capped_chunking_and_cap_options():
    assert parse_args(["--chunking", "article-capped"]).chunking == "article-capped"
    assert parse_args([]).max_chars == 1000
    assert parse_args(["--max-chars", "600"]).max_chars == 600


def test_article_capped_chunking_into_default_folder_is_refused():
    with pytest.raises(ValueError):
        check_safe_target(1, DB_PATH, 800, "article-capped")


def test_chunk_metadata_keeps_page_and_article():
    chunk = {"chunk_id": "p9_c0", "page_number": 9, "article": 5, "text": "x"}
    assert chunk_metadata(chunk) == {"page_number": 9, "article": 5}


def test_chunk_metadata_leaves_out_a_missing_article():
    # ChromaDB cannot store None, so the key must be absent.
    assert chunk_metadata({"page_number": 9, "article": None}) == {"page_number": 9}
    assert chunk_metadata({"page_number": 9}) == {"page_number": 9}


def test_describe_chunk_lengths():
    chunks = [{"text": "a" * n} for n in (10, 20, 30, 1500)]
    shortest, median, longest, too_long = describe_chunk_lengths(chunks)
    assert (shortest, median, longest, too_long) == (10, 25.0, 1500, 1)


def test_describe_chunk_lengths_odd_count():
    chunks = [{"text": "a" * n} for n in (5, 7, 100)]
    assert describe_chunk_lengths(chunks) == (5, 7, 100, 0)


# ---------- command line / folder helpers ----------

def test_command_line_options():
    args = parse_args(["--first-page", "32", "--db-path", "chroma_db_from_article1"])
    assert args.first_page == 32
    assert args.db_path == "chroma_db_from_article1"


def test_resolve_db_path_default_relative_and_absolute(tmp_path):
    assert resolve_db_path(None) == DB_PATH
    assert resolve_db_path("my_index") == PROJECT_ROOT / "my_index"
    assert resolve_db_path(tmp_path) == tmp_path
