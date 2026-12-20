"""Measure retrieval quality: is the right page among the top 5 results?

Run it from the project root (after building the index):
    python eval/run_eval.py                  # the "tune" questions (default)
    python eval/run_eval.py --split locked   # the "locked" questions

The "locked" questions are a final exam. Do not look at them while tuning:
they only run when you pass --split locked yourself.

For each question in eval/questions.jsonl we call search(), then check whether
the question's source_page is one of the pages of the top 5 chunks.
    hit rate = (questions where the page was found) / (all questions)
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so "from search import ..." works

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
TOP_K = 5
SPLITS = ("tune", "locked")
DEFAULT_SPLIT = "tune"  # the locked split must always be asked for explicitly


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


def parse_args(argv=None):
    """Read the command line. --split is optional and defaults to "tune"."""
    parser = argparse.ArgumentParser(description="Measure retrieval hit rate.")
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=DEFAULT_SPLIT,
        help="which questions to run (default: tune). 'locked' is the final exam.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="index folder to search (default: chroma_db), e.g. chroma_db_from_article1",
    )
    return parser.parse_args(argv)


def select_split(questions, split):
    """Keep only the questions whose "split" field equals `split`."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    for q in questions:
        if q.get("split") not in SPLITS:
            raise ValueError(f"question {q.get('id')} has a missing or unknown split: {q.get('split')!r}")
    return [q for q in questions if q["split"] == split]


def run(split, search_fn, questions_path=QUESTIONS_PATH, k=TOP_K):
    """Pick the questions of one split FIRST, then search only for those."""
    questions = select_split(load_questions(questions_path), split)
    return evaluate(questions, search_fn, k=k)


def main(argv=None):
    args = parse_args(argv)
    from search import search  # loaded here so tests can import this file quickly

    results = run(args.split, lambda text, k: search(text, k=k, db_path=args.db_path))

    print(f"Split: {args.split}   Index: {args.db_path or 'chroma_db (default)'}")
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
