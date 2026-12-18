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

_To be filled with real measured numbers after the evaluation phases._
