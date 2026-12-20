"""Measure retrieval quality: is the right page among the top 5 results?

Run it from the project root (after building the index):
    python eval/run_eval.py                  # the "tune" questions (default)
    python eval/run_eval.py --split locked   # the "locked" questions
    python eval/run_eval.py --split locked2  # the second locked set (plain-language, d031-d040)

The "locked" questions are a final exam. Do not look at them while tuning:
they only run when you pass --split locked yourself. The same goes for "locked2".

For each question in eval/questions.jsonl we call search(), then check whether
the question's source_page is one of the pages of the top 5 chunks.
    hit rate = (questions where the page was found) / (all questions)
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so "from search import ..." works

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
TOP_K = 5
SPLITS = ("tune", "locked", "locked2")
DEFAULT_SPLIT = "tune"  # the locked splits must always be asked for explicitly
LENIENT_TOLERANCE = 1  # lenient hit: a retrieved page within 1 page of source_page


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


def is_lenient_hit(source_page, retrieved_pages, tolerance=LENIENT_TOLERANCE):
    """True if any retrieved page is within `tolerance` pages of the correct page.

    Answers often sit next to a page break, so a neighbouring page counts here.
    An exact match is always a lenient hit too (distance 0).
    """
    return any(abs(page - source_page) <= tolerance for page in retrieved_pages)


def calculate_hit_rate(results, key="hit"):
    """results: list of dicts that each have a True/False value under `key`.

    key="hit" is the strict metric, key="lenient_hit" is the lenient one.
    Returns a number between 0.0 and 1.0.
    """
    if not results:
        raise ValueError("no results to score")  # avoid dividing by zero
    hits = sum(1 for r in results if r[key])
    return hits / len(results)


def average_seconds(results):
    """Average of the "seconds" value of each result."""
    if not results:
        raise ValueError("no results to average")
    return sum(r["seconds"] for r in results) / len(results)


def evaluate(questions, search_fn, k=TOP_K):
    """Run search_fn(question, k) for every question and record hit or miss.

    search_fn returns either a list of chunks, or a dict
    {"results": [...], "candidates": [...]} when a re-ranker is used.
    In the second case we also record whether the right page was anywhere
    among the candidates (before re-ranking). Every call is timed.
    """
    results = []
    for q in questions:
        start = time.perf_counter()
        output = search_fn(q["question"], k)
        seconds = time.perf_counter() - start

        if isinstance(output, dict):
            chunks, candidates = output["results"], output["candidates"]
        else:
            chunks, candidates = output, None

        retrieved_pages = [c["page_number"] for c in chunks]
        result = {
            "id": q["id"],
            "question": q["question"],
            "source_page": q["source_page"],
            "retrieved_pages": retrieved_pages,
            "hit": is_hit(q["source_page"], retrieved_pages),
            "lenient_hit": is_lenient_hit(q["source_page"], retrieved_pages),
            "seconds": seconds,
        }
        if candidates is not None:
            candidate_pages = [c["page_number"] for c in candidates]
            result["candidate_pages"] = candidate_pages
            result["candidate_hit"] = is_hit(q["source_page"], candidate_pages)
        results.append(result)
    return results


def parse_args(argv=None):
    """Read the command line. --split is optional and defaults to "tune"."""
    parser = argparse.ArgumentParser(description="Measure retrieval hit rate.")
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=DEFAULT_SPLIT,
        help="which questions to run (default: tune). 'locked' and 'locked2' are final exams.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="fetch the top 20 chunks, re-rank them with a cross-encoder, keep the best 5",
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
    from search import RERANK_CANDIDATES, search, search_with_candidates  # loaded here so tests import this file quickly

    if args.rerank:
        def search_fn(text, k):
            return search_with_candidates(text, k=k, candidates=RERANK_CANDIDATES, db_path=args.db_path)
    else:
        def search_fn(text, k):
            return search(text, k=k, db_path=args.db_path)

    # The first search loads the models, which is slow. Do it once up front,
    # so the timing below measures only normal searches.
    search_fn("warm-up question", TOP_K)

    results = run(args.split, search_fn)

    mode = f"top {RERANK_CANDIDATES} + re-ranker -> top {TOP_K}" if args.rerank else "normal search"
    print(f"Split: {args.split}   Index: {args.db_path or 'chroma_db (default)'}   Mode: {mode}")
    total = len(results)
    strict_hits = sum(1 for r in results if r["hit"])
    lenient_hits = sum(1 for r in results if r["lenient_hit"])
    print(f"Strict  hit rate @{TOP_K}: {strict_hits}/{total} = {calculate_hit_rate(results):.1%}")
    print(
        f"Lenient hit rate @{TOP_K}: {lenient_hits}/{total} = "
        f"{calculate_hit_rate(results, 'lenient_hit'):.1%}  (a retrieved page within {LENIENT_TOLERANCE} page of source_page)"
    )

    if args.rerank:
        pool_hits = sum(1 for r in results if r["candidate_hit"])
        print(
            f"Right page anywhere in the top {RERANK_CANDIDATES} (before re-ranking): "
            f"{pool_hits}/{total} = {pool_hits / total:.1%}"
        )
    print(f"Average time per question: {average_seconds(results):.3f} seconds ({total} questions, after warm-up)")

    missed = [r for r in results if not r["hit"]]  # strict misses
    if missed:
        print("\nStrict misses:")
        for r in missed:
            note = "  [lenient hit]" if r["lenient_hit"] else ""
            print(f"  {r['id']}: {r['question']}{note}")
            print(f"      expected page {r['source_page']}, got pages {r['retrieved_pages']}")
    else:
        print("No missed questions.")


if __name__ == "__main__":
    main()
