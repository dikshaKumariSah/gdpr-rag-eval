# gdpr-rag-eval

A RAG project that answers questions about the GDPR (Regulation (EU) 2016/679)
using only retrieved chunks, cites the source page/article, and measures
retrieval quality on a hand-written question set.

**Status: Phase 1 only (data + chunking). No embeddings or LLM yet.**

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

## Evaluation questions

`eval/questions.jsonl` holds one JSON object per line, with these fields:

| field | meaning |
|---|---|
| `id` | unique id, e.g. `q001` |
| `question` | the question text |
| `expected_answer` | the correct answer, written by hand from the PDF |
| `source_page` | PDF page where the answer is found |
| `source_article` | GDPR article number, e.g. `Article 5` |

## Results

Measured with `python eval/run_eval.py` on the **tune** split (20 questions),
top 5 chunks, model `all-MiniLM-L6-v2`. A question is a hit if its `source_page`
is among the pages of the 5 retrieved chunks. The locked split has not been run.

| Experiment | Chunk size | Overlap | Pages indexed | Chunks | Questions | Hits @5 | Hit rate @5 |
|---|---|---|---|---|---|---|---|
| Baseline | 800 | 100 | all (1-88) | 543 | 20 | 10 | 50.0% |
| Experiment 1: skip recitals | 800 | 100 | from page 32 (Article 1) onwards | 302 | 20 | 12 | 60.0% |

With only 20 questions, one question moves the score by 5 percentage points.

Reproduce:

```powershell
python src/build_index.py
python src/build_index.py --first-page 32 --db-path chroma_db_from_article1
python eval/run_eval.py
python eval/run_eval.py --db-path chroma_db_from_article1
```
