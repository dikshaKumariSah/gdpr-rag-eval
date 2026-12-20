"""Build the search index: pages.json -> chunks -> embeddings -> ChromaDB.

Run it from the project root (takes a little while the first time):
    python src/build_index.py                      # baseline: all pages -> chroma_db
    python src/build_index.py --first-page 32 --db-path chroma_db_from_article1

--first-page: the first PDF page to index (default 1 = every page).
--chunk-size: characters per chunk (default 800). The overlap stays at 100.
--chunking:   "fixed" (default) cuts every N characters; "article" cuts at Article
              headings; "article-capped" cuts at Article headings and then splits long
              Articles into pieces of at most --max-chars (--chunk-size is not used).
--max-chars:  the cap for "article-capped" (default 1000).
--db-path:    the folder to save the index in (default chroma_db).
--with-summaries: embed "plain summary + original text" for each chunk (summaries from
              data/summaries.json). Only the embedding changes: the original text is stored.
              Needs --chunking article --first-page 32 (the chunks the summaries were written for).

Running it again deletes the old index in that folder and builds a new one.
"""

import argparse
import json

from chunking import ARTICLE_MAX_CHARS, chunk_pages, chunk_pages_by_article, chunk_pages_by_article_capped
from summaries import load_summaries, texts_to_embed
from search import COLLECTION_NAME, DB_PATH, MODEL_NAME, PROJECT_ROOT, resolve_db_path

PAGES_PATH = PROJECT_ROOT / "data" / "pages.json"
CHUNK_SIZE = 800
OVERLAP = 100
FIRST_PAGE = 1  # default: index every page
CHUNKINGS = ("fixed", "article", "article-capped")
DEFAULT_CHUNKING = "fixed"
BATCH_SIZE = 500  # add to the database in small groups, not all at once


def select_pages(pages, first_page):
    """Keep only the pages whose page_number is first_page or higher."""
    if first_page < 1:
        raise ValueError("first_page must be 1 or more")
    selected = [p for p in pages if p["page_number"] >= first_page]
    if not selected:
        raise ValueError(f"no pages left: first_page {first_page} is past the last page")
    return selected


def check_safe_target(first_page, db_path, chunk_size=CHUNK_SIZE, chunking=DEFAULT_CHUNKING):
    """Refuse to put a non-baseline index into the default folder (it holds the baseline)."""
    is_baseline = first_page == FIRST_PAGE and chunk_size == CHUNK_SIZE and chunking == DEFAULT_CHUNKING
    if not is_baseline and db_path == DB_PATH:
        raise ValueError(
            "Refusing to build a non-default index (different first page, chunk size or "
            "chunking) into the default folder chroma_db (that would overwrite the baseline). "
            "Use --db-path with a new folder."
        )


def check_summaries_option(with_summaries, first_page, chunking):
    """The summaries were written for the Article split from page 32; refuse anything else."""
    if with_summaries and (chunking != "article" or first_page != 32):
        raise ValueError("--with-summaries needs --chunking article and --first-page 32, "
                         "the chunks the summaries were written for.")


def chunk_metadata(chunk):
    """What we store next to each chunk in ChromaDB. ChromaDB cannot store None,
    so the article number is only included when the chunk has one."""
    metadata = {"page_number": chunk["page_number"]}
    if chunk.get("article") is not None:
        metadata["article"] = chunk["article"]
    return metadata


def describe_chunk_lengths(chunks, limit=1000):
    """Return (shortest, median, longest, how many are longer than `limit`) in characters."""
    lengths = sorted(len(c["text"]) for c in chunks)
    middle = len(lengths) // 2
    median = lengths[middle] if len(lengths) % 2 else (lengths[middle - 1] + lengths[middle]) / 2
    return lengths[0], median, lengths[-1], sum(1 for n in lengths if n > limit)


def main(first_page=FIRST_PAGE, db_path=DB_PATH, chunk_size=CHUNK_SIZE, chunking=DEFAULT_CHUNKING,
         max_chars=ARTICLE_MAX_CHARS, with_summaries=False):
    # These two imports are slow, so they happen here and not at the top of the file.
    import chromadb
    from sentence_transformers import SentenceTransformer

    check_safe_target(first_page, db_path, chunk_size, chunking)
    check_summaries_option(with_summaries, first_page, chunking)

    # Step 1: load the pages, keep the ones we want, and cut them into chunks.
    with open(PAGES_PATH, encoding="utf-8") as f:
        pages = json.load(f)
    pages = select_pages(pages, first_page)
    if chunking == "article":
        chunks = chunk_pages_by_article(pages)
        how = "split at Article headings"
    elif chunking == "article-capped":
        chunks = chunk_pages_by_article_capped(pages, max_chars=max_chars)
        how = f"split at Article headings, long Articles cut to at most {max_chars} characters"
    else:
        chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=OVERLAP)
        how = f"size {chunk_size}, overlap {OVERLAP}"
    print(f"{len(pages)} pages (from page {first_page}) -> {len(chunks)} chunks ({how})")
    shortest, median, longest, too_long = describe_chunk_lengths(chunks)
    print(f"Chunk length in characters: shortest {shortest}, median {median}, longest {longest}; "
          f"{too_long} chunks are longer than 1000")

    # Step 2: turn every chunk's text into an embedding.
    # The first run downloads the model from the internet (needs a connection).
    model = SentenceTransformer(MODEL_NAME)
    # With summaries, the embedded text is "summary + original text"; the stored text stays the original.
    texts = texts_to_embed(chunks, load_summaries()) if with_summaries else [c["text"] for c in chunks]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

    # Step 3: save chunks + embeddings in ChromaDB (a folder on disk).
    client = chromadb.PersistentClient(path=str(db_path))
    try:
        client.delete_collection(COLLECTION_NAME)  # start fresh
    except Exception:
        pass  # nothing to delete the first time
    # "cosine" tells Chroma to compare embeddings by angle (right for this model).
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[start:start + BATCH_SIZE].tolist(),
            metadatas=[chunk_metadata(c) for c in batch],
        )

    print(f"Saved {collection.count()} chunks to {db_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the ChromaDB search index.")
    parser.add_argument("--first-page", type=int, default=FIRST_PAGE,
                        help="first PDF page to index (default: 1 = all pages)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="characters per chunk (default: 800); overlap stays at 100")
    parser.add_argument("--chunking", choices=CHUNKINGS, default=DEFAULT_CHUNKING,
                        help="fixed (default) = every N characters; article = cut at Article headings; "
                             "article-capped = Article headings, then long Articles cut to --max-chars")
    parser.add_argument("--max-chars", type=int, default=ARTICLE_MAX_CHARS,
                        help="cap per chunk for article-capped (default: 1000)")
    parser.add_argument("--with-summaries", action="store_true",
                        help="embed 'summary + original text' (needs --chunking article --first-page 32)")
    parser.add_argument("--db-path", default=None,
                        help="folder for the index (default: chroma_db)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(first_page=args.first_page, db_path=resolve_db_path(args.db_path),
         chunk_size=args.chunk_size, chunking=args.chunking, max_chars=args.max_chars,
         with_summaries=args.with_summaries)
