"""Build the search index: pages.json -> chunks -> embeddings -> ChromaDB.

Run it from the project root (takes a little while the first time):
    python src/build_index.py

It can be run again at any time. It deletes the old index and builds a new one.
"""

import json

import chromadb
from sentence_transformers import SentenceTransformer

from chunking import chunk_pages
from search import COLLECTION_NAME, DB_PATH, MODEL_NAME, PROJECT_ROOT

PAGES_PATH = PROJECT_ROOT / "data" / "pages.json"
CHUNK_SIZE = 800
OVERLAP = 100
BATCH_SIZE = 500  # add to the database in small groups, not all at once


def main():
    # Step 1: load the pages and cut them into chunks.
    with open(PAGES_PATH, encoding="utf-8") as f:
        pages = json.load(f)
    chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
    print(f"{len(pages)} pages -> {len(chunks)} chunks (size {CHUNK_SIZE}, overlap {OVERLAP})")

    # Step 2: turn every chunk's text into an embedding.
    # The first run downloads the model from the internet (needs a connection).
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

    # Step 3: save chunks + embeddings in ChromaDB (a folder on disk).
    client = chromadb.PersistentClient(path=str(DB_PATH))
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

    print(f"Saved {collection.count()} chunks to {DB_PATH}")


if __name__ == "__main__":
    main()
