import sys
from pathlib import Path

import pytest

# run_eval.py lives in eval/, which is not on pytest's path, so add it here.
EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import json  # noqa: E402

from run_eval import (  # noqa: E402
    average_seconds,
    calculate_hit_rate,
    evaluate,
    is_hit,
    is_lenient_hit,
    load_questions,
    parse_args,
    run,
    select_split,
)


# ---------- is_hit ----------

def test_is_hit_true_when_page_is_in_results():
    assert is_hit(33, [12, 33, 40]) is True


def test_is_hit_false_when_page_is_missing():
    assert is_hit(33, [12, 34, 40]) is False


def test_is_hit_false_for_empty_results():
    assert is_hit(33, []) is False


# ---------- is_lenient_hit ----------

def test_lenient_hit_exact_page_counts():
    assert is_lenient_hit(33, [12, 33, 40]) is True


def test_lenient_hit_page_before_and_after_count():
    assert is_lenient_hit(33, [32]) is True
    assert is_lenient_hit(33, [34]) is True


def test_lenient_hit_two_pages_away_does_not_count():
    assert is_lenient_hit(33, [31, 35]) is False


def test_lenient_hit_false_for_empty_results():
    assert is_lenient_hit(33, []) is False


def test_lenient_hit_tolerance_can_be_changed():
    assert is_lenient_hit(33, [35], tolerance=2) is True
    assert is_lenient_hit(33, [34], tolerance=0) is False


def test_strict_hit_always_implies_lenient_hit():
    for pages in ([10], [9, 10], [1, 2, 10, 50], [10, 10]):
        assert is_hit(10, pages) is True
        assert is_lenient_hit(10, pages) is True


# ---------- calculate_hit_rate ----------

def test_hit_rate_three_out_of_four():
    results = [{"hit": True}, {"hit": True}, {"hit": False}, {"hit": True}]
    assert calculate_hit_rate(results) == 0.75


def test_hit_rate_all_hits_is_one():
    assert calculate_hit_rate([{"hit": True}, {"hit": True}]) == 1.0


def test_hit_rate_no_hits_is_zero():
    assert calculate_hit_rate([{"hit": False}, {"hit": False}]) == 0.0


def test_hit_rate_can_score_the_lenient_key():
    results = [
        {"hit": False, "lenient_hit": True},
        {"hit": True, "lenient_hit": True},
        {"hit": False, "lenient_hit": False},
        {"hit": False, "lenient_hit": True},
    ]
    assert calculate_hit_rate(results) == 0.25
    assert calculate_hit_rate(results, "lenient_hit") == 0.75


def test_hit_rate_with_no_results_raises():
    with pytest.raises(ValueError):
        calculate_hit_rate([])


# ---------- evaluate (with a fake search function) ----------

def fake_search(question, k):
    # "Q1" finds page 10 among its results, "Q2" does not.
    pages = {"Q1": [3, 10, 7], "Q2": [1, 2, 4]}[question]
    return [{"page_number": p} for p in pages][:k]


QUESTIONS = [
    {"id": "a", "question": "Q1", "source_page": 10},
    {"id": "b", "question": "Q2", "source_page": 10},
]


def test_evaluate_marks_hits_and_misses():
    results = evaluate(QUESTIONS, fake_search, k=3)
    assert [r["hit"] for r in results] == [True, False]
    assert results[0]["retrieved_pages"] == [3, 10, 7]


def test_evaluate_records_strict_and_lenient_hits():
    def near_search(question, k):
        # Page 9 is next to the correct page 10 for "N"; "Z" is far away.
        return [{"page_number": p} for p in {"N": [9, 30], "Z": [1, 2]}[question]]

    questions = [
        {"id": "n", "question": "N", "source_page": 10},
        {"id": "z", "question": "Z", "source_page": 10},
    ]
    results = evaluate(questions, near_search, k=2)
    assert [r["hit"] for r in results] == [False, False]
    assert [r["lenient_hit"] for r in results] == [True, False]
    assert calculate_hit_rate(results) == 0.0
    assert calculate_hit_rate(results, "lenient_hit") == 0.5


def test_evaluate_records_the_time_of_each_search():
    results = evaluate(QUESTIONS, fake_search, k=3)
    assert all(r["seconds"] >= 0 for r in results)


def test_average_seconds():
    assert average_seconds([{"seconds": 1.0}, {"seconds": 3.0}]) == 2.0


def test_average_seconds_with_no_results_raises():
    with pytest.raises(ValueError):
        average_seconds([])


def test_plain_search_results_have_no_candidate_fields():
    results = evaluate(QUESTIONS, fake_search, k=3)
    assert all("candidate_hit" not in r for r in results)


def test_evaluate_records_whether_right_page_was_in_the_candidates():
    def reranking_search(question, k):
        # Page 10 was among the 20 candidates, but the re-ranker kept pages 1 and 2.
        return {
            "results": [{"page_number": 1}, {"page_number": 2}],
            "candidates": [{"page_number": p} for p in (1, 2, 10, 40)],
        }

    results = evaluate([{"id": "a", "question": "Q", "source_page": 10}], reranking_search, k=2)
    assert results[0]["hit"] is False                 # not in the final top 2
    assert results[0]["candidate_hit"] is True        # but it was in the candidate pool
    assert results[0]["candidate_pages"] == [1, 2, 10, 40]
    assert results[0]["retrieved_pages"] == [1, 2]


def test_rerank_option_defaults_to_off():
    assert parse_args([]).rerank is False
    assert parse_args(["--rerank"]).rerank is True


def test_evaluate_passes_k_to_search():
    results = evaluate(QUESTIONS, fake_search, k=2)
    assert all(len(r["retrieved_pages"]) == 2 for r in results)


def test_evaluate_then_hit_rate():
    assert calculate_hit_rate(evaluate(QUESTIONS, fake_search, k=3)) == 0.5


# ---------- load_questions ----------

def test_load_questions_skips_blank_lines(tmp_path):
    file = tmp_path / "q.jsonl"
    file.write_text('{"id": "a"}\n\n{"id": "b"}\n   \n', encoding="utf-8")
    assert [q["id"] for q in load_questions(file)] == ["a", "b"]


def test_real_questions_file_has_required_fields():
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    assert len(questions) > 0
    for q in questions:
        assert {"id", "question", "expected_answer", "source_page", "source_article", "split"} <= set(q)
        assert isinstance(q["source_page"], int)
        assert q["split"] in ("tune", "locked", "locked2")


def test_real_questions_file_split_layout():
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    split_of = {q["id"]: q["split"] for q in questions}
    assert len(questions) == 40
    assert all(split_of[f"d{i:03d}"] == "tune" for i in range(1, 21))
    assert all(split_of[f"d{i:03d}"] == "locked" for i in range(21, 31))
    assert all(split_of[f"d{i:03d}"] == "locked2" for i in range(31, 41))


def test_locked2_questions_use_new_articles_and_everyday_words():
    questions = [q for q in load_questions(EVAL_DIR / "questions.jsonl") if q["split"] == "locked2"]
    assert len(questions) == 10
    seen = {"Article 17", "Article 19", "Article 25", "Article 27", "Article 28", "Article 33", "Article 83"}
    assert not {q["source_article"] for q in questions} & seen
    for q in questions:
        for term in ("controller", "processor", "supervisory authority", "data subject"):
            assert term not in q["question"].lower()


# ---------- the --split option ----------

def test_split_defaults_to_tune():
    assert parse_args([]).split == "tune"


def test_split_locked_must_be_asked_for():
    assert parse_args(["--split", "locked"]).split == "locked"
    assert parse_args(["--split", "locked2"]).split == "locked2"


def test_db_path_defaults_to_none_and_can_be_set():
    assert parse_args([]).db_path is None
    assert parse_args(["--db-path", "chroma_db_from_article1"]).db_path == "chroma_db_from_article1"


def test_unknown_split_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--split", "test"])


MIXED = [
    {"id": "a", "question": "QA", "source_page": 1, "split": "tune"},
    {"id": "b", "question": "QB", "source_page": 2, "split": "locked"},
    {"id": "c", "question": "QC", "source_page": 3, "split": "tune"},
    {"id": "d", "question": "QD", "source_page": 4, "split": "locked2"},
]


def test_select_split_keeps_only_that_split():
    assert [q["id"] for q in select_split(MIXED, "tune")] == ["a", "c"]
    assert [q["id"] for q in select_split(MIXED, "locked")] == ["b"]
    assert [q["id"] for q in select_split(MIXED, "locked2")] == ["d"]


def test_select_split_rejects_question_without_split():
    with pytest.raises(ValueError):
        select_split([{"id": "x", "question": "Q"}], "tune")


def test_select_split_rejects_unknown_split_value():
    with pytest.raises(ValueError):
        select_split([{"id": "x", "question": "Q", "split": "test"}], "tune")


def test_select_split_rejects_unknown_split_argument():
    with pytest.raises(ValueError):
        select_split(MIXED, "test")


def _mixed_file(tmp_path):
    file = tmp_path / "q.jsonl"
    file.write_text("\n".join(json.dumps(q) for q in MIXED) + "\n", encoding="utf-8")
    return file


def test_default_run_never_searches_locked_questions(tmp_path):
    searched = []

    def spy(question, k):
        searched.append(question)
        return [{"page_number": 1}]

    run("tune", spy, questions_path=_mixed_file(tmp_path))
    assert searched == ["QA", "QC"]  # QB (locked) and QD (locked2) were never searched


def test_locked_run_searches_only_locked_questions(tmp_path):
    searched = []

    def spy(question, k):
        searched.append(question)
        return [{"page_number": 2}]

    results = run("locked", spy, questions_path=_mixed_file(tmp_path))
    assert searched == ["QB"]
    assert results[0]["hit"] is True
