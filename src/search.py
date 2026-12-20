"""Search: given a question, return the k most similar chunks from ChromaDB.

How it works (simple version):
  1. The question is turned into an embedding (a list of numbers) by the SAME
     model that was used to embed the chunks.
  2. ChromaDB finds the stored chunk embeddings that are closest to it.
  3. We return those chunks together with their page numbers.
"""

from pathlib import Path

# Settings shared with build_index.py (so both files always agree).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "gdpr_chunks"
MODEL_NAME = "all-MiniLM-L6-v2"

# Loading the model is slow, so we load it once and reuse it.
_model = None
_collections = {}  # one opened collection per database folder


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # imported late on purpose

        _model = SentenceTransformer(MODEL_NAME)
    return _model


def resolve_db_path(db_path=None):
    """Which database folder to use. None means the default (chroma_db).

    A relative folder name is understood as relative to the project root.
    """
    if db_path is None:
        return DB_PATH
    db_path = Path(db_path)
    return db_path if db_path.is_absolute() else PROJECT_ROOT / db_path


def _get_collection(db_path=None):
    path = resolve_db_path(db_path)
    if not path.exists():
        # Without this check, ChromaDB would quietly create an empty folder.
        raise FileNotFoundError(f"No index found at {path}. Run src/build_index.py first.")
    if path not in _collections:
        import chromadb  # imported late on purpose

        client = chromadb.PersistentClient(path=str(path))
        _collections[path] = client.get_collection(COLLECTION_NAME)
    return _collections[path]


def format_results(raw):
    """Turn ChromaDB's raw answer into a simple list of dicts.

    ChromaDB returns lists inside lists (one inner list per question we asked).
    We only ask one question at a time, so we take the first inner list [0].
    """
    ids = raw["ids"][0]
    documents = raw["documents"][0]
    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    results = []
    for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
        results.append(
            {
                "chunk_id": chunk_id,
                "page_number": meta["page_number"],
                "text": text,
                "distance": distance,  # smaller = more similar
            }
        )
    return results


def search(question, k=5, model=None, collection=None, db_path=None):
    """Return the top k chunks for a question, best match first.

    model and collection are optional. Normally you leave them out and the real
    ones are loaded. The tests pass in small fake ones instead.
    db_path picks which index folder to search (default: chroma_db).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")

    if model is None:
        model = _get_model()
    if collection is None:
        collection = _get_collection(db_path)

    # normalize_embeddings=True must match what build_index.py did.
    question_embedding = model.encode([question], normalize_embeddings=True).tolist()
    raw = collection.query(query_embeddings=question_embedding, n_results=k)
    return format_results(raw)


if __name__ == "__main__":
    # Quick manual try:  python src/search.py "your question here"
    import sys

    question = " ".join(sys.argv[1:]) or "What is personal data?"
    for rank, hit in enumerate(search(question), start=1):
        print(f"{rank}. page {hit['page_number']}  ({hit['chunk_id']})  distance={hit['distance']:.3f}")
        print("   " + hit["text"][:150].replace("\n", " "))
