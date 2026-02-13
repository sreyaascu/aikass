from pypdf import PdfReader
from pathlib import Path

P_PATH = Path("data/pdfs/sample.pdf")


def main() -> None:
    if not P_PATH.exists():
        raise FileNotFoundError(f"PDF not found in the location {P_PATH.resolve()}")

    reader = PdfReader(str(P_PATH))
    print("PDF path: ",P_PATH)
    print("Pages: ",len(reader.pages))
    
    all_texts = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pview = text[:300].replace("\n"," ")
        print(f"Page {i:02d} preview: {pview!r}")
        print("\n")
        all_texts.append(text)

    joined = "\n".join(all_texts)
    print("char length: ",len(joined))

    out_path = Path("data/extracted")
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "sample.txt").write_text(joined, encoding="utf-8")
    print("Saved extracted text to: ",(out_path / "sample.txt").resolve())


if __name__ == "__main__":
    main()


