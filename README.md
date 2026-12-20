# gdpr-rag-eval

## Summary

This project answers questions about the GDPR (Regulation (EU) 2016/679) using only text retrieved
from the law itself. Every claim in an answer is cited with an Article number and a page number,
and when the retrieved text does not cover the question, the program says "not found" instead of
guessing. It also measures how often the search step finds the right page. It is written in Python
and uses sentence-transformers (embeddings), ChromaDB (vector search) and the Gemini API free tier
(answers). Built with AI assistance (Claude Code). This is not legal advice.

## How to run it

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Put the PDF at data/gdpr_regulation_2016_679.pdf, then extract its pages
python src/ingest.py

# 2. Build the search index (split at Article headings, from page 32)
python src/build_index.py --first-page 32 --chunking article --db-path chroma_db_by_article

# 3. Get a free key at https://aistudio.google.com/apikey and set it for this window only
$env:GEMINI_API_KEY = "your-key-here"

# 4. Ask a question (run from the project root)
python -m src.answer "What fine can a company get?"

# Optional: run the tests (they use a fake model, no network, no key)
pytest
```

The key is read from the `GEMINI_API_KEY` environment variable only. It is never written to a file,
and `.env` files are in `.gitignore`. The default model is `gemini-3.5-flash-lite`; choose another
with `--model` or the `GEMINI_MODEL` environment variable. On a rate limit (HTTP 429) the program
waits 5 seconds and retries once. On the free tier, Google may use your prompts to improve its
products, so do not send private data.

## How it works

PDF -> split by Article -> embed -> search top 5 -> Gemini answers from those chunks -> citation check

1. **PDF and split.** `src/ingest.py` reads the PDF page by page. `src/build_index.py` cuts each
   page at lines that are exactly "Article N" (148 chunks from page 32 onwards). Chunks never cross
   a page.
2. **Embed.** Each chunk is embedded with `all-MiniLM-L6-v2` and stored in ChromaDB.
3. **Search.** The question is embedded and the 5 closest chunks are returned. There is no re-ranker.
   The index stores page numbers only, so each chunk's Article number is worked out from the
   "Article N" headings: a chunk without a heading continues the Article before it.
4. **Answer.** Gemini gets the question and the 5 chunks, each labelled `[Article N, page P]`. It is
   told to use only those chunks, to cite every claim as `[Article N, page P]`, and to reply
   `NOT_FOUND` if the chunks do not contain the answer. The program then prints "Not found in the
   retrieved text."
5. **Citation check.** The code finds every `[Article N, page P]` in the answer. Each pair must match
   one of the 5 retrieved chunks. If a cited pair was not retrieved, or the answer has no citations,
   the answer is marked **UNVERIFIED**.

## Results

These scores come from `python eval/run_eval.py` (top 5 chunks, embedding model `all-MiniLM-L6-v2`).
**They measure whether the right page was retrieved. They do not measure whether the written answer
is correct.**

- **Strict hit:** the question's `source_page` is among the pages of the 5 retrieved chunks.
- **Lenient hit:** at least one of the 5 retrieved pages is within 1 page of `source_page`
  (answers often sit next to a page break). Every strict hit is also a lenient hit.

The questions are in `eval/questions.jsonl`, in three sets:

- **tune** (20 questions, d001-d020): used while trying ideas. 10 of them reuse the law's wording.
- **locked** (10 questions, d021-d030): run once, at the end, on the Article-split index.
- **locked2** (10 questions, d031-d040): fresh plain-language questions (everyday words, Articles not
  seen in earlier tests), run once on each of the two indexes it was scored on.

| Experiment | Question set | Questions | Chunks | Strict hits | Strict @5 | Lenient hits | Lenient @5 |
|---|---|---|---|---|---|---|---|
| Baseline: 800 chars, overlap 100, all pages | tune | 20 | 543 | 10 | 50.0% | 13 | 65.0% |
| Exp. 1: skip recitals (from page 32) | tune | 20 | 302 | 12 | 60.0% | 17 | 85.0% |
| Exp. 2: chunk size 400 | tune | 20 | 674 | 12 | 60.0% | 16 | 80.0% |
| Exp. 2: chunk size 1200 | tune | 20 | 205 | 10 | 50.0% | 16 | 80.0% |
| Exp. 3: re-ranker on the Exp. 1 index (top 20 -> top 5) | tune | 20 | 302 | 15 | 75.0% | 16 | 80.0% |
| Exp. 4: split at Article headings (the index used for answering) | tune | 20 | 148 | 14 | 70.0% | 17 | 85.0% |
| Exp. 4 + re-ranker (top 20 -> top 5) | tune | 20 | 148 | 13 | 65.0% | 15 | 75.0% |
| Exp. 5: Article split, cut to at most 1000 chars | tune | 20 | 283 | 12 | 60.0% | 16 | 80.0% |
| Exp. 6: Article split + plain summaries | tune | 20 | 148 | 15 | 75.0% | 17 | 85.0% |
| Final: Article split, no re-ranker, run once | locked | 10 | 148 | 7 | 70.0% | 8 | 80.0% |
| Final 2: Article split, no summaries, run once | locked2 | 10 | 148 | 5 | 50.0% | 8 | 80.0% |
| Final 2: Article split + summaries, run once | locked2 | 10 | 148 | 5 | 50.0% | 7 | 70.0% |

With 20 questions, one question moves a score by 5 percentage points. With 10 questions, it moves
a score by 10 points. Treat the numbers as rough estimates.

The locked and locked2 rows were each run once, and nothing was changed afterwards because of the
result. Strict misses on locked: d022 (page 48), d024 (page 48), d025 (page 49; a lenient hit).
Strict misses on locked2, no summaries: d033, d035, d036, d037, d040. With summaries: d035, d036,
d037, d039, d040.

## What didn't work

Nothing here clearly helped. All differences are one or two questions.

- **Re-ranker** (cross-encoder `ms-marco-MiniLM-L-6-v2`, top 20 -> top 5). On the fixed-size index it
  raised strict from 12/20 to 15/20, but only up to the 16/20 ceiling set by how often the right
  page was in the top 20. On the Article-split index it made things worse: strict 13/20 against
  14/20 without it, lenient 15/20 against 17/20. It is also much slower (roughly 1 to 12 seconds per
  question against about 0.02 to 0.06 seconds; timings depend on the machine and vary between runs).
  It is not used.
- **Capped chunks** (Article split, then cut to at most 1000 characters, 283 chunks). Strict fell
  from 14/20 to 12/20 and lenient from 17/20 to 16/20 on the tune set. Not used.
- **Plain-language summaries** (a 1-2 sentence summary embedded together with each chunk's text). On
  the tune set it was one question better on strict (15/20 against 14/20; lenient the same, 17/20).
  On the fresh locked2 set it was no better: strict 5/10 on both, lenient 7/10 with summaries
  against 8/10 without. The summaries fixed d033 but lost d039. A one-question difference is within
  noise, so this shows neither that summaries help nor that they hurt. Not used for answering.
- **Chunk size.** 400 and 1200 characters did not beat 800 (strict 12/20 and 10/20 against 12/20).
  Skipping the recitals (pages before Article 1) was the one early change that clearly helped
  (strict 10/20 to 12/20, lenient 13/20 to 17/20).

## Known limitations

- **Plain-language questions can miss the right Article.** On the fresh locked2 set, strict was only
  5/10. For example, a question about a non-EU business missed Article 27, so the system said "not
  found" when the GDPR does answer it.
- **An answer can pass the citation check and still be incomplete or wrong.** The check only shows
  that the cited Article and page were among the retrieved chunks, not that the chunk says what the
  answer claims. In one stress test, an answer to a two-part question was true to its chunk but
  covered only half the question (it cited Article 17(2) where Article 19 was needed), and the check
  could not catch that. Read the cited text before relying on an answer.
- **Answer quality is not measured.** The scores above only say whether the right page was
  retrieved. I also ran six hand-picked stress-test questions once each and checked the answers by
  hand: no cited chunk was missing from the retrieved set and every claim I checked was in the cited
  text, but six questions say nothing about how often the system is right. "Not found" also does not
  correct a false premise (for a question about prison sentences, the user only learns "not found",
  not "the GDPR does not do this").
- **The question set was drafted with AI help** and each question was checked against the official
  GDPR text (each `expected_answer` appears word for word on its `source_page`).
- **The summaries were written by Claude**, not by a person, by reading each chunk. They may contain
  mistakes: only 5 were spot-checked, and one overstated claim was found and fixed.
- **The test sets are small** (20, 10 and 10 questions), and the tune set was used to choose
  between ideas, so its scores are optimistic. The locked and locked2 questions are the fairer
  estimate, and they are also the less favourable ones.
- The model's wording varies from run to run, so the same question can get a different answer.
- The embedding model reads at most 256 tokens per chunk, so the end of the longest Article chunks
  (73 of 148 are over 1000 characters) may not be embedded.

## Future work

- **Query rewriting:** turn an everyday-language question into the law's wording before searching,
  to reduce plain-language misses.
- **Answer-quality evaluation:** score whether the written answers are correct and complete, not
  only whether the right page was retrieved.
- **A bigger, independently written question set:** more questions, written by people who did not
  build the system, so the scores are less noisy and less biased.

## Reproduce the scores

```powershell
python eval/run_eval.py --db-path chroma_db_by_article                    # tune split
python eval/run_eval.py --db-path chroma_db_by_article --rerank           # with re-ranker
python eval/run_eval.py --split locked --db-path chroma_db_by_article     # locked: run once only
python eval/run_eval.py --split locked2 --db-path chroma_db_by_article    # locked2: run once only
```

The other indexes are built with `src/build_index.py`: `--first-page 32` (Exp. 1), `--chunk-size`
(Exp. 2), `--chunking article-capped --max-chars 1000` (Exp. 5) and `--chunking article
--with-summaries` (Exp. 6, uses `data/summaries.json`). Run `python src/build_index.py --help` for
the exact options.
