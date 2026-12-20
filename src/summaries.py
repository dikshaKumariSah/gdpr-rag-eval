"""Plain-language summaries of the chunks (data/summaries.json, written by Claude).

For the summary index, each chunk is embedded as "summary + original text" (summary
first). Only the embedding uses the summary: what is stored and returned is the
original chunk text.
"""

import json

from search import PROJECT_ROOT

SUMMARIES_PATH = PROJECT_ROOT / "data" / "summaries.json"


def load_summaries(path=SUMMARIES_PATH):
    """Read the file and return {chunk_id: summary}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["summaries"]


def embedding_text(summary, text):
    """The text that gets embedded: the summary first, then the original chunk text."""
    return f"{summary}\n\n{text}"


def texts_to_embed(chunks, summaries):
    """One string to embed per chunk. A chunk with no summary is an error, not a silent skip."""
    missing = [c["chunk_id"] for c in chunks if c["chunk_id"] not in summaries]
    if missing:
        raise ValueError(f"no summary for {len(missing)} chunks, e.g. {missing[:3]}. "
                         "The summaries only fit the article chunking from page 32.")
    return [embedding_text(summaries[c["chunk_id"]], c["text"]) for c in chunks]
