"""Step 1 of the pipeline: read the GDPR PDF page by page and save it as JSON.

Run it from the project root:
    python src/ingest.py

Input : data/gdpr_regulation_2016_679.pdf   (you put this file here yourself)
Output: data/pages.json  -> a list like [{"page_number": 1, "text": "..."}, ...]
"""

import json
from pathlib import Path

from pypdf import PdfReader

# Path(__file__) is this file. .parent is src/. .parent again is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_ROOT / "data" / "gdpr_regulation_2016_679.pdf"
OUTPUT_PATH = PROJECT_ROOT / "data" / "pages.json"


def read_pdf_pages(pdf_path):
    """Return a list of {"page_number": int, "text": str}, one item per PDF page.

    page_number starts at 1 and counts physical pages in the PDF file.
    (This may differ from a page number printed on the page itself.)
    """
    reader = PdfReader(str(pdf_path))
    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""  # extract_text can return None/empty
        pages.append({"page_number": index + 1, "text": text})
    return pages


def main():
    if not PDF_PATH.exists():
        raise SystemExit(f"PDF not found. Please put it here: {PDF_PATH}")

    pages = read_pdf_pages(PDF_PATH)

    # ensure_ascii=False keeps characters like "é" readable in the JSON file.
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    empty_pages = [p["page_number"] for p in pages if not p["text"].strip()]
    print(f"Read {len(pages)} pages. Saved to {OUTPUT_PATH}")
    if empty_pages:
        print(f"Warning: no text found on pages {empty_pages} (maybe scanned images?)")


if __name__ == "__main__":
    main()
