# gdpr-rag-eval

A RAG project that answers questions about the GDPR (Regulation (EU) 2016/679)
using only retrieved chunks, cites the source page/article, and measures
retrieval quality on a question set that was drafted with AI help and checked against the official GDPR text.

Built with AI assistance (Claude Code). Evaluation questions were drafted with AI help and checked against the official GDPR text. All scores come from the scripts in this repo.

**Status: search and evaluation are done (PDF ingestion, chunking, embeddings, ChromaDB search and a retrieval hit-rate evaluation). Answering with the Gemini API (free tier) is added, with citation checking; answer quality is not measured yet.**

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

1. Put the PDF at `data/gdpr_regulation_2016_679.pdf`.
2. `python src/ingest.py` -> creates `data/pages.json`.
3. `pytest` -> runs the chunker tests.

## How answering works

`python -m src.answer "your question"` (from the project root, after building `chroma_db_by_article`):

1. **Retrieve.** The top 5 chunks come from the Article-split index (`chroma_db_by_article`,
   Experiment 4, no re-ranker). That index stores only page numbers, so each chunk's Article number
   is worked out from the "Article N" headings: a chunk without a heading continues the Article before it.
2. **Answer.** Gemini gets the question and the 5 chunks, each labelled `[Article N, page P]`. It is told
   to use only those chunks and to write two parts: one or two plain-English sentences, then a short exact
   quote from the law in quotes, each with its `[Article N, page P]` citation. It replies `NOT_FOUND`
   if the chunks do not contain the answer. In that case the program prints "Not found in the retrieved text."
3. **Check citations and quotes.** The code finds every `[Article N, page P]` in the answer. Each pair must
   match one of the 5 retrieved chunks, and each quote must appear word for word in the chunk it cites
   (case, line breaks and curly quotes are ignored). If a cited pair was not retrieved, a quote is not
   in its chunk, or the answer has no citation or no quote, the answer is marked **UNVERIFIED**.

Example output (the answer comes first, then the check and the retrieved chunks):

```
Answer:
A personal data breach must be reported to the supervisory authority without undue delay and, if possible, within 72 hours of becoming aware of it, unless it is unlikely to risk people's rights and freedoms [Article 33, page 52].

"In the case of a personal data breach, the controller shall without undue delay and, where feasible, not later than 72 hours after having become aware of it, notify the personal data breach to the supervisory authority competent in accordance with Article 55, unless the personal data breach is unlikely to result in a risk to the rights and freedoms of natural persons." [Article 33, page 52]

Check: Verified: every citation is a retrieved chunk and every quote appears in the chunk it cites.
Retrieved: Article 33 p52, Article 34 p52, Article 34 p53, Article 15 p43, Article 70 p77
```

The "Loading weights" progress bar is hidden in normal runs; add `--verbose` to show it.
The Hugging Face "unauthenticated requests" warning is not suppressed.

   <img width="1234" height="681" alt="image" src="https://github.com/user-attachments/assets/94838fe4-1be8-4690-9fb0-4204630682ff" />


Setup: get a free key at https://aistudio.google.com/apikey and set it for the current PowerShell
window only (`$env:GEMINI_API_KEY = "your-key"`). The key is read from the `GEMINI_API_KEY`
environment variable only. It is never written to a file, and `.env` files are in `.gitignore`.
The default model is `gemini-3.5-flash-lite`. Google's docs (checked 2026-12-20) list it as stable
and free of charge on the free tier, and `gemini-2.5-flash` as deprecated. You can choose another
model with `--model` or the `GEMINI_MODEL` environment variable. Free-tier limits are per project and
are shown in Google AI Studio. On a rate limit (HTTP 429) the program waits 5 seconds and retries
once. Missing keys, rate limits, network errors and empty responses each give a clear message.
On the free tier, Google may use your prompts to improve its products, so do not send private data.

`pytest` tests the answer step with a fake model: no network and no real key.

**Demo script.** `.\demo.ps1` (from the project root, in PowerShell) asks three fixed questions with the `.venv` Python, pausing for Enter before each one. Set `$env:GEMINI_API_KEY` first; the script only checks that it is set and never prints it.

**Limitations.**
- An answer can still be wrong even when every citation passes the check. The check only shows
  that the cited Article and page were among the retrieved chunks. It does not show that the
  chunk says what the answer claims. Read the cited text before relying on an answer.
- The model can misread the chunks or leave things out. If the right chunk was not retrieved, it
  may say "not found" when the GDPR does answer the question.
- Retrieval is the weak point. The scores in Results below are page-level only (is the right page
  among the 5 chunks?), with 7/10 strict on the locked split and 5/10 strict on the locked2 split (10 plain-language questions). They do not measure whether answers
  are correct. Answer quality has not been evaluated.
- The model's wording varies from run to run, so the same question can get a different answer.
- This is not legal advice.

### Observed behaviour (not a score)

On 2026-12-20 I ran six hand-picked stress-test questions once each with `gemini-3.5-flash-lite`,
then checked each answer by hand against the chunk text. Six questions say nothing about how often
the system is right. This section only describes what happened.

| # | Question (short) | Result | Citations match retrieved chunks? | Claims beyond the chunks? |
|---|---|---|---|---|
| 1 | Non-EU business offering goods: what must it do in writing? | "Not found" | none given | no |
| 2 | Deleting data, and other companies it was shared with | Answered, Article 17 | yes | no, but only half answered (see below) |
| 3 | Maximum prison sentence for a data breach (false premise) | "Not found" | none given | no |
| 4 | What fine can a company get? | Answered, Article 83 (10M EUR / 2% and 20M EUR / 4%) | yes | no |
| 5 | "My boss read my personal emails. Can I sue him?" | "Not found" | none given | no |
| 6 | Capital of France | "Not found" | none given | no |

What worked:
- **No made-up facts.** No answer cited a chunk that was not retrieved, and every claim I checked is in the cited chunk's text.
- **Fines (4).** Both fine levels and both percentages are correct and on the right pages.
- **Outside question (6).** It said "not found" instead of answering "Paris" from its own knowledge.
- **False premise (3).** It did not invent a prison sentence.
- **Legal advice (5).** It did not give personal legal advice.

What failed or was weak:
- **Retrieval misses become "not found" (1).** The answer is in Article 27 (a representative named
  in writing, page 48), but search did not retrieve that page, so the system said "not found" when
  the GDPR does answer it. This plain-language question was also missed in the search evaluation.
- **Half an answer that looks complete (2).** The right to erasure part is correct. But the "other
  companies" part quotes Article 17(2), which covers data the company *made public*. The rule about
  telling recipients the data was *shared with* is Article 19 (page 45), which was not retrieved. The
  answer is true to its chunk, but it does not really answer the second half of the question, and
  the citation check cannot catch that.
- **"Not found" does not correct a false premise (3).** The GDPR has no prison sentences: Article 84
  leaves other penalties to Member States. A reader only learns "not found", not "the GDPR does not do this".
- **Too cautious when part of an answer was there (5).** Article 77 (the right to complain to a
  supervisory authority) was retrieved but not mentioned. The articles on going to court and on
  compensation (Articles 79 and 82, pages 80-81) were not retrieved.
- **Answer (4) leaves out Article 84** (Member States set other penalties), even though that chunk was retrieved.

## Evaluation questions

`eval/questions.jsonl` holds one JSON object per line, with these fields:

| field | meaning |
|---|---|
| `id` | unique id, e.g. `q001` |
| `question` | the question text |
| `expected_answer` | the correct answer, copied from the PDF text |
| `source_page` | PDF page where the answer is found |
| `source_article` | GDPR article number, e.g. `Article 5` |
| `split` | `tune` (d001-d020, used while tuning), `locked` (d021-d030, run once) or `locked2` (d031-d040, 10 questions, run once on each index: no summaries 5/10 strict and 8/10 lenient; with summaries 5/10 strict and 7/10 lenient; I keep the Article split without summaries as the main index) |

`locked2` is a second held-out set of 10 plain-language questions. The questions use everyday words,
avoid terms like "controller" or "data subject", and avoid Articles already seen in tests
(17, 19, 25, 27, 28, 33, 83). Each `expected_answer` was checked to appear word for word on its
`source_page` in `data/pages.json`, ignoring line breaks. As with `locked`, it is never run by default:
only `--split locked2` runs it. d032 was first an Article 13 question, but its expected text also
appears in Article 14 on page 42, so it was swapped for an Article 88 question before any run. Its
answer text appears only on page 84.

## Results

Measured with `python eval/run_eval.py` on the **tune** split (20 questions),
top 5 chunks, model `all-MiniLM-L6-v2`. Every row is the tune split except the last one,
which is the locked split, run once at the end.

- **Strict hit:** the question's `source_page` is among the pages of the 5 retrieved chunks.
- **Lenient hit:** at least one of the 5 retrieved pages is within 1 page of `source_page`
  (answers often sit next to a page break). Every strict hit is also a lenient hit.

| Experiment | Chunk size | Overlap | Pages indexed | Chunks | Questions | Strict hits | Strict @5 | Lenient hits | Lenient @5 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 800 | 100 | all (1-88) | 543 | 20 | 10 | 50.0% | 13 | 65.0% |
| Experiment 1: skip recitals | 800 | 100 | from page 32 (Article 1) onwards | 302 | 20 | 12 | 60.0% | 17 | 85.0% |
| Experiment 2: chunk size 400 | 400 | 100 | from page 32 (Article 1) onwards | 674 | 20 | 12 | 60.0% | 16 | 80.0% |
| Experiment 2: chunk size 1200 | 1200 | 100 | from page 32 (Article 1) onwards | 205 | 20 | 10 | 50.0% | 16 | 80.0% |
| Experiment 3: re-ranker (top 20 -> top 5) | 800 | 100 | from page 32 (Article 1) onwards | 302 | 20 | 15 | 75.0% | 16 | 80.0% |
| Experiment 4: split at Article headings | by Article (median 955 chars) | none | from page 32 (Article 1) onwards | 148 | 20 | 14 | 70.0% | 17 | 85.0% |
| Experiment 4 + re-ranker (top 20 -> top 5) | by Article (median 955 chars) | none | from page 32 (Article 1) onwards | 148 | 20 | 13 | 65.0% | 15 | 75.0% |
| Experiment 5: Article headings, cut to at most 1000 chars | by Article, max 1000 chars (median 884) | none | from page 32 (Article 1) onwards | 283 | 20 | 12 | 60.0% | 16 | 80.0% |
| Experiment 6: Article split + plain-language summaries (embed summary + text, no re-ranker) | by Article (median 955 chars) | none | from page 32 (Article 1) onwards | 148 | 20 | 15 | 75.0% | 17 | 85.0% |
| Final: locked, 10 questions, run once (Article split from Experiment 4, no re-ranker) | by Article (median 955 chars) | none | from page 32 (Article 1) onwards | 148 | 10 | 7 | 70.0% | 8 | 80.0% |
| Final 2: locked2, 10 plain-language questions, run once (Article split, no summaries, no re-ranker) | by Article (median 955 chars) | none | from page 32 (Article 1) onwards | 148 | 10 | 5 | 50.0% | 8 | 80.0% |
| Final 2: locked2, 10 plain-language questions, run once (Article split + summaries, no re-ranker) | by Article (median 955 chars) | none | from page 32 (Article 1) onwards | 148 | 10 | 5 | 50.0% | 7 | 70.0% |

With only 20 questions, one question moves a score by 5 percentage points. The tune scores are somewhat optimistic, because I used the tune set to choose between ideas.
The Experiment 2 rows change only the chunk size (everything else as in Experiment 1).
The embedding model reads at most 256 tokens per chunk, so the end of the longest
chunks may not be embedded.

Experiment 3 uses the Experiment 1 index (chunk size 800). It fetches the top 20 chunks,
re-ranks them with the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, and keeps the best 5
(`python eval/run_eval.py --db-path chroma_db_from_article1 --rerank`). Before re-ranking, the right
page was somewhere in the top 20 for 16 of 20 questions (80.0%), so 16/20 is the most the
re-ranker can reach on the strict metric with this index.

**Latency note.** Average time per question on this machine (CPU only, 20 tune questions,
models already loaded): roughly 0.02 to 0.06 s per question without the re-ranker and roughly 1 to 4 s
with it. Earlier runs gave higher numbers that did not reproduce, so treat these as a rough range.
Timings depend on the machine.

Experiment 4 cuts each page at lines that are exactly "Article N" instead of every N characters
(`python src/build_index.py --first-page 32 --chunking article --db-path chroma_db_by_article`).
Chunks never cross a page, so an Article that runs over a page break is cut there too, and the
text before the first heading on a page is its own chunk. It makes 148 chunks from pages 32 onwards.
Chunk length varies a lot: shortest 60 characters, median 955, longest 4949, and 73 of the 148
chunks are longer than 1000 characters. The embedding model reads at most 256 tokens, so the
end of those long chunks is not embedded. Before re-ranking, the right page was somewhere in the
top 20 for 19 of 20 questions (95.0%), against 16 of 20 for the fixed-size index. With this index
the re-ranker scored lower than plain search (13/20 vs 14/20 strict). Average time per question was
roughly 0.02 to 0.03 s without and roughly 4 s with the re-ranker (earlier runs gave higher numbers
that did not reproduce). Timings depend on the machine.

Experiment 5 starts from the Experiment 4 split and then cuts every long Article into pieces of at
most 1000 characters, only between lines and with no overlap
(`python src/build_index.py --first-page 32 --chunking article-capped --max-chars 1000 --db-path chroma_db_by_article_capped1000`).
Every piece keeps its page number and its Article number (stored in the index; the first piece
on page 32, before "Article 1", has no Article number). It makes 283 chunks, shortest 39,
median 884, longest 999 characters, none over 1000. It was scored without the re-ranker only.
Strict dropped from 14/20 (Experiment 4) to 12/20 and lenient from 17/20 to 16/20, so capping
the length did not help on these 20 questions; it matches the fixed-size 800 result on strict.

Experiment 6 adds a 1-2 sentence plain-language summary to each of the 148 Article-split chunks
(`data/summaries.json`). **The summaries were written by Claude (an AI) by reading each chunk, not
by a person and not through an API, and they may contain mistakes** (one overstated claim was found
and fixed when 5 random summaries were checked). They were written without looking at the `locked2`
questions. Each chunk is embedded as "summary + original text" (summary first), but the index stores
and returns the original text, page and Article number
(`python src/build_index.py --first-page 32 --chunking article --with-summaries --db-path chroma_db_by_article_summaries`).
On the tune split without the re-ranker: strict 15/20 (Experiment 4: 14/20), lenient 17/20 (same),
right page in the top 20 for 19/20 (same). That is one more question on strict, on 20 questions,
so it is not strong evidence of an improvement.

**Final measurement (locked split, run once).** After the experiments above, the 10 locked
questions (d021 to d030) were run a single time with the Experiment 4 index (Article split, not
capped, no re-ranker; `python eval/run_eval.py --split locked --db-path chroma_db_by_article`).
Strict 7/10 (70.0%), lenient 8/10 (80.0%). Strict misses: d022 (page 48), d024 (page 48) and
d025 (page 49, a lenient hit because page 50 was retrieved). No code, chunking or setting was
changed after seeing this result. With only 10 questions, one question is 10 percentage points, so
treat this as a rough estimate, not a precise one. This is not the whole picture: the fresh plain-language
`locked2` set, run on the same index, scored lower (strict 5/10, lenient 8/10, see below). The locked questions are all in the
differently-worded style, so they are not directly comparable with the tune split, which also
contains 10 questions that reuse the law's wording.

**Second final measurement (locked2, run once on each index).** The 10 plain-language `locked2`
questions (d031 to d040) were run exactly once on each index, without the re-ranker
(`python eval/run_eval.py --split locked2 --db-path chroma_db_by_article` and
`... --db-path chroma_db_by_article_summaries`). Nothing was changed afterwards because of the result.

- **Article split, no summaries:** strict 5/10, lenient 8/10. Strict misses: d033 (page 42), d035 (page 51),
  d036 (page 51), d037 (page 56), d040 (page 87). All but d037 and d040 are lenient hits.
- **Article split + summaries:** strict 5/10, lenient 7/10. Strict misses: d035 (page 51), d036 (page 51),
  d037 (page 56), d039 (page 81), d040 (page 87). d035 and d036 are lenient hits.

Which index won: **the old index (without summaries) did slightly better**: same strict score (5/10),
one more lenient hit (8/10 against 7/10). The summaries fixed d033 but lost d039, so they did not help on
this set, even though they gained one question on the tune split (15/20 against 14/20). Caveats: the
summaries were written by Claude, not by a person, and may contain mistakes; the question set is
small (10 questions, so one question is 10 percentage points), and a one-question difference in either
direction is within noise. This does not show that summaries help, or that they hurt.

Reproduce:

```powershell
python src/build_index.py
python src/build_index.py --first-page 32 --db-path chroma_db_from_article1
python eval/run_eval.py
python eval/run_eval.py --db-path chroma_db_from_article1
```
