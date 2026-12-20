"""Fixed-size chunking: cut page text into pieces of `chunk_size` characters.

Each new chunk starts `chunk_size - overlap` characters after the previous one,
so neighbouring chunks share `overlap` characters. Chunks never cross a page
boundary, so every chunk keeps exactly one page number.
"""


import re

# A line that is exactly "Article 12" (nothing else on the line) starts a new Article.
# References inside sentences, like "Article 6(1)", do not match.
ARTICLE_HEADING = re.compile(r"(?m)^Article (\d+)\s*$")


def split_text(text, chunk_size, overlap=0):
    """Split one string into a list of strings (no empty ones).

    chunk_size: max characters per chunk (must be > 0).
    overlap:    characters shared by two neighbouring chunks
                (must be >= 0 and smaller than chunk_size).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    step = chunk_size - overlap  # how far we move forward each time
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()  # strip() removes spaces/newlines at the edges
        if piece:  # skip chunks that are empty or only whitespace
            chunks.append(piece)
        if end >= len(text):
            break  # this chunk reached the end of the text; stop here
        start += step
    return chunks


def chunk_pages(pages, chunk_size, overlap=0):
    """Chunk a list of pages.

    pages: list of {"page_number": int, "text": str}  (what ingest.py saves).
    Returns a list of {"chunk_id": str, "page_number": int, "text": str}.
    chunk_id looks like "p12_c0" = page 12, first chunk on that page.
    """
    all_chunks = []
    for page in pages:
        pieces = split_text(page["text"], chunk_size, overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "chunk_id": f"p{page['page_number']}_c{i}",
                    "page_number": page["page_number"],
                    "text": piece,
                }
            )
    return all_chunks


def split_at_article_headings(text):
    """Cut ONE page's text into pieces, starting a new piece at every Article heading.

    Text before the first heading on the page (the end of an Article that began
    on an earlier page) becomes its own piece. Empty pieces are dropped.
    """
    starts = [m.start() for m in ARTICLE_HEADING.finditer(text)]
    cut_points = starts if starts and starts[0] == 0 else [0] + starts
    pieces = []
    for begin, end in zip(cut_points, cut_points[1:] + [len(text)]):
        piece = text[begin:end].strip()
        if piece:
            pieces.append(piece)
    return pieces


ARTICLE_MAX_CHARS = 1000  # default cap for the capped Article chunker


def split_at_article_headings_numbered(text):
    """Like split_at_article_headings, but returns (article_number, piece) pairs.

    article_number is the number in the heading that starts the piece. For the
    text before the first heading on the page it is None (the caller knows which
    Article that text continues).
    """
    matches = list(ARTICLE_HEADING.finditer(text))
    cut_points = [m.start() for m in matches]
    numbers = [int(m.group(1)) for m in matches]
    if not matches or cut_points[0] != 0:
        cut_points = [0] + cut_points
        numbers = [None] + numbers
    ends = cut_points[1:] + [len(text)]
    pairs = []
    for number, begin, end in zip(numbers, cut_points, ends):
        piece = text[begin:end].strip()
        if piece:
            pairs.append((number, piece))
    return pairs


def split_long_text(text, max_chars=ARTICLE_MAX_CHARS):
    """Cut a long text into pieces of at most max_chars, only between lines.

    Lines are packed together until adding the next line would go over max_chars.
    A single line that is itself longer than max_chars is cut by characters.
    Nothing is lost and no empty pieces are returned.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than 0")

    lines = []
    for line in text.split("\n"):
        if len(line) > max_chars:
            lines.extend(split_text(line, max_chars, 0))
        else:
            lines.append(line)

    pieces = []
    current = ""
    for line in lines:
        candidate = line if not current else current + "\n" + line
        if len(candidate) > max_chars and current:
            pieces.append(current.strip())  # current is full: close it, start a new one
            current = line
        else:
            current = candidate
    if current.strip():
        pieces.append(current.strip())
    return [p for p in pieces if p]


def chunk_pages_by_article_capped(pages, max_chars=ARTICLE_MAX_CHARS):
    """Cut at Article headings, then cut long Articles into pieces of at most max_chars.

    Every piece keeps its page_number and the number of the Article it belongs
    to. An Article that continues on the next page keeps its number there too.
    Text before the very first Article heading has article None.
    Pages must be given in order. No overlap is used.
    Returns {"chunk_id", "page_number", "article", "text"} dicts.
    """
    all_chunks = []
    current_article = None
    for page in pages:
        index = 0
        for number, piece in split_at_article_headings_numbered(page["text"]):
            if number is not None:
                current_article = number
            for part in split_long_text(piece, max_chars):
                all_chunks.append(
                    {
                        "chunk_id": f"p{page['page_number']}_c{index}",
                        "page_number": page["page_number"],
                        "article": current_article,
                        "text": part,
                    }
                )
                index += 1
    return all_chunks


def chunk_pages_by_article(pages):
    """Like chunk_pages, but cuts at Article headings instead of every N characters.

    Pieces never cross a page, so each chunk keeps exactly one page number.
    Returns a list of {"chunk_id": str, "page_number": int, "text": str}.
    """
    all_chunks = []
    for page in pages:
        for i, piece in enumerate(split_at_article_headings(page["text"])):
            all_chunks.append(
                {
                    "chunk_id": f"p{page['page_number']}_c{i}",
                    "page_number": page["page_number"],
                    "text": piece,
                }
            )
    return all_chunks
