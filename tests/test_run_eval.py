import sys
from pathlib import Path

import pytest

# run_eval.py lives in eval/, which is not on pytest's path, so add it here.
EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import json  # noqa: E402

from run_eval import (  # noqa: E402
    calculate_hit_rate,
    evaluate,
    is_hit,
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


# ---------- calculate_hit_rate ----------

def test_hit_rate_three_out_of_four():
    results = [{"hit": True}, {"hit": True}, {"hit": False}, {"hit": True}]
    assert calculate_hit_rate(results) == 0.75


def test_hit_rate_all_hits_is_one():
    assert calculate_hit_rate([{"hit": True}, {"hit": True}]) == 1.0


def test_hit_rate_no_hits_is_zero():
    assert calculate_hit_rate([{"hit": False}, {"hit": False}]) == 0.0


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
        assert q["split"] in ("tune", "locked")


def test_real_questions_file_split_layout():
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    split_of = {q["id"]: q["split"] for q in questions}
    assert len(questions) == 30
    assert all(split_of[f"d{i:03d}"] == "tune" for i in range(1, 21))
    assert all(split_of[f"d{i:03d}"] == "locked" for i in range(21, 31))


# ---------- the --split option ----------

def test_split_defaults_to_tune():
    assert parse_args([]).split == "tune"


def test_split_locked_must_be_asked_for():
    assert parse_args(["--split", "locked"]).split == "locked"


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
]


def test_select_split_keeps_only_that_split():
    assert [q["id"] for q in select_split(MIXED, "tune")] == ["a", "c"]
    assert [q["id"] for q in select_split(MIXED, "locked")] == ["b"]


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
    assert searched == ["QA", "QC"]  # QB is locked and was never searched


def test_locked_run_searches_only_locked_questions(tmp_path):
    searched = []

    def spy(question, k):
        searched.append(question)
        return [{"page_number": 2}]

    results = run("locked", spy, questions_path=_mixed_file(tmp_path))
    assert searched == ["QB"]
    assert results[0]["hit"] is True
