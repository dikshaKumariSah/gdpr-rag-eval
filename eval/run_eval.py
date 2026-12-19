"""Measure retrieval quality: is the right page among the top 5 results?

Run it from the project root (after building the index):
    python eval/run_eval.py

For each question in eval/questions.jsonl we call search(), then check whether
the question's source_page is one of the pages of the top 5 chunks.
    hit rate = (questions where the page was found) / (all questions)
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so "from search import ..." works

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
TOP_K = 5


def load_questions(path):
    """Read a .jsonl file: one JSON object per line. Blank lines are skipped."""
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    return questions


def is_hit(source_page, retrieved_pages):
    """True if the correct page is among the pages we retrieved."""
    return source_page in retrieved_pages


def calculate_hit_rate(results):
    """results: list of dicts that each have a "hit" key (True/False).

    Returns a number between 0.0 and 1.0.
    """
    if not results:
        raise ValueError("no results to score")  # avoid dividing by zero
    hits = sum(1 for r in results if r["hit"])
    return hits / len(results)


def evaluate(questions, search_fn, k=TOP_K):
    """Run search_fn(question, k) for every question and record hit or miss."""
    results = []
    for q in questions:
        chunks = search_fn(q["question"], k)
        retrieved_pages = [c["page_number"] for c in chunks]
        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "source_page": q["source_page"],
                "retrieved_pages": retrieved_pages,
                "hit": is_hit(q["source_page"], retrieved_pages),
            }
        )
    return results


def main():
    from search import search  # loaded here so tests can import this file quickly

    questions = load_questions(QUESTIONS_PATH)
    results = evaluate(questions, lambda text, k: search(text, k=k), k=TOP_K)

    hit_rate = calculate_hit_rate(results)
    hits = sum(1 for r in results if r["hit"])
    print(f"Hit rate @{TOP_K}: {hits}/{len(results)} = {hit_rate:.1%}")

    missed = [r for r in results if not r["hit"]]
    if missed:
        print("\nMissed questions:")
        for r in missed:
            print(f"  {r['id']}: {r['question']}")
            print(f"      expected page {r['source_page']}, got pages {r['retrieved_pages']}")
    else:
        print("No missed questions.")


if __name__ == "__main__":
    main()
