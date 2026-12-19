import sys
from pathlib import Path

import pytest

# run_eval.py lives in eval/, which is not on pytest's path, so add it here.
EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

from run_eval import calculate_hit_rate, evaluate, is_hit, load_questions  # noqa: E402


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
        assert {"id", "question", "expected_answer", "source_page", "source_article"} <= set(q)
        assert isinstance(q["source_page"], int)
