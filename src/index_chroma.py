import json
from pathlib import Path
import chromadb

EMBEDDINGS_PATH = Path("data/embeddings/embeddings.jsonl")
CHROMA_DIR = ".chroma_db"
COLLECTION_NAME = "aikass_docs"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path.resolve()}")

    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    records = load_jsonl(EMBEDDINGS_PATH)
    print(f"Loaded {len(records)} records from {EMBEDDINGS_PATH}")

    # 1. Connect to a local persistent database on disk
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # 2. Get or create a collection configured for cosine distance
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # 3. Prepare parallel lists required by ChromaDB
    ids = [r["chunk_id"] for r in records]
    embeddings = [r["embedding"] for r in records]
    documents = [r["text"] for r in records]
    metadatas = [{"source": "sample.pdf"} for _ in records]

    # 4. Upsert (insert new or update existing by ID — avoids duplicates)
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"Indexed {collection.count()} chunks into collection '{COLLECTION_NAME}' at {CHROMA_DIR}")


if __name__ == "__main__":
    main()
