from pathlib import Path
import json
from sentence_transformers import SentenceTransformer

CHUNKS_DIR = Path("data/chunks")
OUT_PATH = Path("data/embeddings/embeddings.jsonl")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_chunks(chunks_dir : Path) -> list[tuple[str,str]]:
    if not chunks_dir.exists():
        raise FileNotFoundError(f"Chunks dir not found: {chunks_dir.resolve()}")
    
    chunk_files = sorted(chunks_dir.glob("chunks_*.txt"))
    chunks : list[tuple[str, str]] = []

    for file_path in chunk_files:
        text = file_path.read_text(encoding="utf-8").strip();
        if text:
            chunks.append((file_path.name, text))

    return chunks

def main() -> None:

    chunks = load_chunks(CHUNKS_DIR)
    print(f"Loaded {len(chunks)} chunks")
    model = SentenceTransformer(MODEL_NAME)
    texts = [text for _,text in chunks]

    embeddings = model.encode(
            texts,
            normalize_embeddings = True,
            show_progress_bar = False,
            )
    
    print(f"Embedding type: {type(embeddings)}")
    print(f"Embedding shape: {embeddings.shape}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


    with OUT_PATH.open("w", encoding="utf-8") as f:
        for (fname, text), vector in zip(chunks, embeddings):
            record = {
                    "chunk_id": fname,
                    "text": text,
                    "embeddings": vector.tolist()
                    }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")



    print("Saved Embedding models to:", OUT_PATH.resolve())

if __name__ == "__main__":
    main()


