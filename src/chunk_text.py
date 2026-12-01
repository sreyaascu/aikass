from pathlib import Path

INPUT_PATH = Path("data/extracted/sample.txt")
OUT_DIR = Path("data/chunks")
""
C_SIZE = 900
OL = 150

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be > 0")
    elif overlap < 0:
        raise ValueError("Ovelap must be > 0")

    elif overlap >= chunk_size :
        raise ValueError("Overlap must be smaller than chunk size")


    chunks : list[str] = []
    step = chunk_size - overlap
    start = 0

    while start <= len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def main() -> None:
    if not INPUT_PATH:
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH.resolve()}")

    text = INPUT_PATH.read_text(encoding="utf-8")
    chunks = chunk_text(text,C_SIZE,OL)
    
    print(f"Input chars length: {len(text)}")
    print(f"Number of chunks: {len(chunks)}")
    print("Chunk Size: ",C_SIZE)
    print("Overlap: ",OL)

    for i, c in enumerate(chunks[:2], start=1):
        preview = c[:250].replace("\n"," ")
        print(f"\n------------ Chunk {i} Preview ------------------\n")
        print(preview)


    OUT_DIR.mkdir(parents=True, exist_ok=True) 
    for idx, c in enumerate(chunks, start=1):
        (OUT_DIR / f"chunk_{idx:04d}.txt").write_text(c,encoding="utf-8")

    print("\n\nSaved Chunks to: ", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
    













