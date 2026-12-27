"""Reads the text out of an uploaded file. main.py runs this as a separate program with
a time and memory limit, so a harmful file can only stop itself and not the server."""
import io
import sys

MAX_TEXT = 50000  # characters

def read_text(kind: str, content: bytes) -> str:
    if kind == "pdf":
        from pypdf import PdfReader
        parts, size = [], 0
        for page in PdfReader(io.BytesIO(content)).pages:
            parts.append(page.extract_text() or "")
            size += len(parts[-1])
            if size > MAX_TEXT:
                break
        text = "\n".join(parts)
    elif kind == "docx":
        import docx
        text = "\n".join(p.text for p in docx.Document(io.BytesIO(content)).paragraphs)
    else:
        text = content.decode("utf-8")
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + "\n...[TRUNCATED DUE TO LENGTH]..."
    return text

if __name__ == "__main__":
    try:
        import resource  # Linux only, so local tests on Windows run without these limits
        resource.setrlimit(resource.RLIMIT_AS, (300 << 20, 300 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    except ImportError:
        pass
    text = read_text(sys.argv[1], sys.stdin.buffer.read())
    sys.stdout.buffer.write(text.encode("utf-8", "replace"))
