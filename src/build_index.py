"""Build the search index: pages.json -> chunks -> embeddings -> ChromaDB.

Run it from the project root (takes a little while the first time):
    python src/build_index.py                      # baseline: all pages -> chroma_db
    python src/build_index.py --first-page 32 --db-path chroma_db_from_article1

--first-page: the first PDF page to index (default 1 = every page).
--chunk-size: characters per chunk (default 800). The overlap stays at 100.
--db-path:    the folder to save the index in (default chroma_db).

Running it again deletes the old index in that folder and builds a new one.
"""

import argparse
import json

from chunking import chunk_pages
from search import COLLECTION_NAME, DB_PATH, MODEL_NAME, PROJECT_ROOT, resolve_db_path

PAGES_PATH = PROJECT_ROOT / "data" / "pages.json"
CHUNK_SIZE = 800
OVERLAP = 100
FIRST_PAGE = 1  # default: index every page
BATCH_SIZE = 500  # add to the database in small groups, not all at once


def select_pages(pages, first_page):
    """Keep only the pages whose page_number is first_page or higher."""
    if first_page < 1:
        raise ValueError("first_page must be 1 or more")
    selected = [p for p in pages if p["page_number"] >= first_page]
    if not selected:
        raise ValueError(f"no pages left: first_page {first_page} is past the last page")
    return selected


def check_safe_target(first_page, db_path, chunk_size=CHUNK_SIZE):
    """Refuse to put a non-baseline index into the default folder (it holds the baseline)."""
    if (first_page != FIRST_PAGE or chunk_size != CHUNK_SIZE) and db_path == DB_PATH:
        raise ValueError(
            "Refusing to build a non-default index (different first page or chunk size) "
            "into the default folder chroma_db (that would overwrite the baseline). "
            "Use --db-path with a new folder."
        )


def main(first_page=FIRST_PAGE, db_path=DB_PATH, chunk_size=CHUNK_SIZE):
    # These two imports are slow, so they happen here and not at the top of the file.
    import chromadb
    from sentence_transformers import SentenceTransformer

    check_safe_target(first_page, db_path, chunk_size)

    # Step 1: load the pages, keep the ones we want, and cut them into chunks.
    with open(PAGES_PATH, encoding="utf-8") as f:
        pages = json.load(f)
    pages = select_pages(pages, first_page)
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=OVERLAP)
    print(
        f"{len(pages)} pages (from page {first_page}) -> {len(chunks)} chunks "
        f"(size {chunk_size}, overlap {OVERLAP})"
    )

    # Step 2: turn every chunk's text into an embedding.
    # The first run downloads the model from the internet (needs a connection).
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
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
            metadatas=[{"page_number": c["page_number"]} for c in batch],
        )

    print(f"Saved {collection.count()} chunks to {db_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the ChromaDB search index.")
    parser.add_argument("--first-page", type=int, default=FIRST_PAGE,
                        help="first PDF page to index (default: 1 = all pages)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="characters per chunk (default: 800); overlap stays at 100")
    parser.add_argument("--db-path", default=None,
                        help="folder for the index (default: chroma_db)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(first_page=args.first_page, db_path=resolve_db_path(args.db_path), chunk_size=args.chunk_size)
