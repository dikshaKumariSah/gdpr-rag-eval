"""Answer a GDPR question with Gemini, using ONLY the retrieved chunks.

How it works (simple version):
  1. search() fetches the top 5 chunks from the Article-split index
     (chroma_db_by_article, no re-ranker). Each chunk has a page number and an
     Article number.
  2. Gemini gets the question plus those 5 chunks and is told to answer only
     from them in two parts: one or two plain-English sentences, then a short
     exact quote from the law in "quotes", each followed by [Article N, page P].
     If the chunks do not cover it, it replies NOT_FOUND.
  3. The code then checks every citation: each (Article, page) pair must belong
     to one of the 5 retrieved chunks, and each quote must really appear in the
     chunk it cites. If not, the answer is flagged as UNVERIFIED.

Try it from the project root:
    python -m src.answer "What is personal data?"

The API key is read from the GEMINI_API_KEY environment variable only.
The model can be changed with --model or the GEMINI_MODEL environment variable.
The model-loading progress bar is hidden unless --verbose.
"""

import argparse
import os
import re
import sys
import time

try:  # pytest puts src/ on the path ("from search import ...")
    from chunking import ARTICLE_HEADING
    from search import _get_collection, search
except ImportError:  # python -m src.answer (run from the project root)
    from src.chunking import ARTICLE_HEADING
    from src.search import _get_collection, search

# ---------- settings ----------

# Checked against Google's docs on 2026-12-20: gemini-2.5-flash is deprecated and
# now routes to gemini-3.5-flash-lite, which is stable, has no shutdown date and
# is "Free of charge" on the free tier.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DB_PATH = "chroma_db_by_article"  # Experiment 4 index (the one used for the locked run)
TOP_K = 5
RETRY_WAIT_SECONDS = 5  # one retry after this wait when the API says 429 (rate limit)
NOT_FOUND_TOKEN = "NOT_FOUND"

NOT_FOUND_MESSAGE = "Not found in the retrieved text."
MISSING_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey and set it "
    'for this terminal, e.g. in PowerShell:  $env:GEMINI_API_KEY = "your-key"'
)
RATE_LIMIT_MESSAGE = (
    "Gemini rate limit reached (HTTP 429), even after one retry. Free-tier limits are per "
    "minute and per day; wait a minute and try again."
)
NETWORK_MESSAGE = "Could not reach the Gemini API (network error or timeout). Check your connection."
EMPTY_MESSAGE = "Gemini returned an empty response. Try again, or rephrase the question."

# A citation looks like [Article 6, page 36]. Lenient about spaces, case and "p." / "pages".
CITATION = re.compile(r"\[\s*Article\s+(\d+)\s*,\s*(?:page|p\.)\s*(\d+)\s*\]", re.IGNORECASE)


# ---------- Article numbers for the chunks ----------

def _chunk_order(chunk_id):
    """'p12_c3' -> (12, 3), so chunks can be sorted in document order."""
    page, index = chunk_id[1:].split("_c")
    return int(page), int(index)


def article_numbers(ids, documents):
    """Work out which Article each chunk belongs to, from the Article headings.

    The Article-split index stores only page numbers. A chunk that starts with an
    "Article N" heading belongs to Article N; a chunk without a heading continues
    the Article before it (e.g. the rest of an Article on the next page). Text
    before the first heading gets None. Returns {chunk_id: article or None}.
    """
    numbers = {}
    current = None
    for chunk_id, text in sorted(zip(ids, documents), key=lambda pair: _chunk_order(pair[0])):
        match = ARTICLE_HEADING.match(text.strip())
        if match:
            current = int(match.group(1))
        numbers[chunk_id] = current
    return numbers


_article_lookup = None


def _get_article_lookup(db_path=DB_PATH):
    global _article_lookup
    if _article_lookup is None:
        everything = _get_collection(db_path).get(include=["documents"])
        _article_lookup = article_numbers(everything["ids"], everything["documents"])
    return _article_lookup


def retrieve(question, k=TOP_K, db_path=DB_PATH):
    """Top k chunks (no re-ranker), each with its page and Article number filled in."""
    chunks = search(question, k=k, db_path=db_path)
    lookup = _get_article_lookup(db_path)
    return [dict(c, article=c.get("article") or lookup.get(c["chunk_id"])) for c in chunks]


# ---------- the prompt ----------

def build_prompt(question, chunks):
    sources = []
    for i, c in enumerate(chunks, start=1):
        article = c.get("article")
        label = f"Article {article}, page {c['page_number']}" if article else f"no Article, page {c['page_number']}"
        sources.append(f"--- Source {i}: [{label}] ---\n{c['text']}")
    return (
        "You answer questions about the GDPR (Regulation (EU) 2016/679).\n"
        "Use ONLY the sources below. Do not use outside knowledge.\n"
        "Write the answer in two parts, in this order:\n"
        "1. One or two sentences in plain, everyday English that a non-lawyer understands. "
        "Avoid legal jargon.\n"
        "2. A short exact quote copied word for word from one source, inside double quotes. "
        "Use single quotes for any quote inside it. Do not use ... inside the quote.\n"
        "Put the citation of the source it comes from, exactly like [Article 6, page 36], "
        "after the plain-English sentences and again right after the quote, using the Article and "
        "page given in that source's label.\n"
        f"If the sources do not contain the answer, reply with exactly {NOT_FOUND_TOKEN} and nothing else.\n"
        "Keep it short.\n\n"
        + "\n\n".join(sources)
        + f"\n\nQuestion: {question}\nAnswer:"
    )


# ---------- citation checking ----------

def find_citations(text):
    """All [Article N, page P] citations in the text, as (article, page) pairs, in order, no repeats."""
    seen = []
    for article, page in CITATION.findall(text):
        pair = (int(article), int(page))
        if pair not in seen:
            seen.append(pair)
    return seen


def check_citations(text, chunks):
    """Return (valid, invalid) citation lists. A citation is valid only if some
    retrieved chunk has exactly that Article AND that page."""
    allowed = {(c.get("article"), c["page_number"]) for c in chunks}
    cited = find_citations(text)
    return [p for p in cited if p in allowed], [p for p in cited if p not in allowed]


# A quote: text in straight or curly double quotes, followed (optionally after a space) by a citation.
QUOTE = re.compile(r"[\"\u201c]([^\"\u201c\u201d]{4,}?)[\"\u201d]\s*(?=\[\s*Article\s+\d+\s*,\s*(?:page|p\.)\s*\d+\s*\])",
                   re.IGNORECASE)


def _normalise(text):
    """Lower-case, unify quote marks and dashes, collapse whitespace, so PDF line breaks don't matter."""
    text = (text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-").replace("\u00ad", ""))
    text = re.sub(r"-\s*\n\s*", "-", text)  # a hyphen at a line end
    return re.sub(r"\s+", " ", text).strip().lower()


def check_quotes(text, chunks):
    """Return (found, missing): each quote followed by a citation is looked up in the chunk(s) it cites.

    A quote counts as found only if every part of it (split at "..." or an ellipsis)
    appears word for word in a retrieved chunk with the cited Article and page.
    """
    found, missing = [], []
    for match in QUOTE.finditer(text):
        quote = match.group(1).strip()
        cite = CITATION.match(text, match.end())
        article, page = int(cite.group(1)), int(cite.group(2))
        haystacks = [_normalise(c["text"]) for c in chunks
                     if c.get("article") == article and c["page_number"] == page]
        parts = [_normalise(p) for p in re.split(r"\.\.\.|\u2026", quote) if p.strip(" .,;")]
        ok = bool(haystacks) and bool(parts) and all(any(p in h for h in haystacks) for p in parts)
        (found if ok else missing).append(quote)
    return found, missing


# ---------- talking to Gemini ----------

def _status_code(exc):
    """HTTP status of an API error, if it has one (google-genai uses either name)."""
    for name in ("status_code", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    return None


def _is_network_error(exc):
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {"APIConnectionError", "APITimeoutError", "TransportError", "TimeoutException"})


def gemini_generate(model):
    """Return a function prompt -> text that calls the real Gemini API.

    The key is read from GEMINI_API_KEY and passed straight to the client;
    it is never printed or saved.
    """
    from google import genai  # imported late on purpose (tests never need it)

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def generate(prompt):
        interaction = client.interactions.create(model=model, input=prompt)
        return interaction.output_text

    return generate


def _call_with_retry(generate, prompt, sleep):
    """Call the model; on a 429 wait RETRY_WAIT_SECONDS and try exactly once more."""
    try:
        return generate(prompt)
    except Exception as exc:
        if _status_code(exc) != 429:
            raise
    sleep(RETRY_WAIT_SECONDS)
    return generate(prompt)


def _result(status, message, chunks, answer_text="", valid=(), invalid=(), quotes_ok=(), quotes_bad=()):
    return {
        "status": status,            # "answered", "not_found" or "error"
        "answer": answer_text,
        "message": message,
        "verified": status == "answered" and not invalid and bool(valid) and not quotes_bad and bool(quotes_ok),
        "quotes_found": list(quotes_ok),
        "quotes_missing": list(quotes_bad),
        "citations": list(valid),
        "invalid_citations": list(invalid),
        "chunks": chunks,
    }


def answer(question, generate=None, chunks=None, model=None, sleep=time.sleep):
    """Answer a question from the top 5 retrieved chunks.

    generate: optional function prompt -> text (tests pass a fake one). Without it
              the real Gemini API is used, which needs GEMINI_API_KEY.
    chunks:   optional pre-retrieved chunks (tests pass these to skip the index).
    Returns a dict, see _result(). It never raises for API problems.
    """
    if generate is None:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            return _result("error", MISSING_KEY_MESSAGE, chunks or [])
        generate = gemini_generate(model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL)
    if chunks is None:
        chunks = retrieve(question)
    if not chunks:
        return _result("not_found", NOT_FOUND_MESSAGE, chunks)

    try:
        text = _call_with_retry(generate, build_prompt(question, chunks), sleep)
    except Exception as exc:
        status = _status_code(exc)
        if status == 429:
            return _result("error", RATE_LIMIT_MESSAGE, chunks)
        if _is_network_error(exc):
            return _result("error", NETWORK_MESSAGE, chunks)
        if status is not None:
            hint = " Check that GEMINI_API_KEY is valid." if status in (400, 401, 403) else ""
            hint = hint or (" Check the model name (--model / GEMINI_MODEL)." if status == 404 else "")
            return _result("error", f"Gemini API error (HTTP {status}).{hint}", chunks)
        return _result("error", f"Unexpected error while calling Gemini: {type(exc).__name__}", chunks)

    text = (text or "").strip()
    if not text:
        return _result("error", EMPTY_MESSAGE, chunks)
    if text.strip(" .`'\"").upper() == NOT_FOUND_TOKEN:
        return _result("not_found", NOT_FOUND_MESSAGE, chunks)

    valid, invalid = check_citations(text, chunks)
    quotes_ok, quotes_bad = check_quotes(text, chunks)
    if invalid:
        bad = ", ".join(f"Article {a}, page {p}" for a, p in invalid)
        message = f"UNVERIFIED: cites a source that was not retrieved ({bad})."
    elif not valid:
        message = "UNVERIFIED: the answer has no citations."
    elif quotes_bad:
        message = "UNVERIFIED: a quote does not appear word for word in the chunk it cites."
    elif not quotes_ok:
        message = "UNVERIFIED: the answer has no quote from the law to check."
    else:
        message = "Verified: every citation is a retrieved chunk and every quote appears in the chunk it cites."
    return _result("answered", message, chunks, text, valid, invalid, quotes_ok, quotes_bad)


# ---------- command line ----------

def quiet_model_loading():
    """Hide the "Loading weights" progress bar. Only output is silenced: no security or
    network settings are changed. (The Hugging Face unauthenticated-request warning is left as it is.)"""
    import logging

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    for name in ("huggingface_hub", "transformers", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass


def format_output(result):
    """The text the command line prints: the answer first, then a short check and the chunks."""
    lines = []
    if result["status"] == "answered":
        lines += ["Answer:", result["answer"].strip()]
    else:
        lines += ["Answer:", result["message"]]
    lines.append("")
    if result["status"] == "answered":
        lines.append("Check: " + result["message"])
    chunks = ", ".join(
        f"{'Article ' + str(c['article']) if c.get('article') else 'no Article'} p{c['page_number']}"
        for c in result["chunks"])
    lines.append("Retrieved: " + chunks)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Answer a GDPR question with Gemini from retrieved chunks.")
    parser.add_argument("question", nargs="+", help="the question (quote it)")
    parser.add_argument("--model", default=None,
                        help=f"Gemini model (default: GEMINI_MODEL env var, else {DEFAULT_MODEL})")
    parser.add_argument("--verbose", action="store_true",
                        help="show the model-loading progress bar")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # PDF text has curly quotes etc.
    if not args.verbose:
        quiet_model_loading()

    try:
        result = answer(" ".join(args.question), model=args.model)
    except FileNotFoundError as exc:  # index not built
        print(exc)
        return 1

    if result["status"] == "error":
        print(result["message"])
        return 1
    print(format_output(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
