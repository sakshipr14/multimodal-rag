import csv
import io
import re
import uuid
from pathlib import Path

from PIL import Image

from .schemas import Chunk

TEXT_EXTENSIONS = {".txt", ".md", ".html", ".htm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _chunks(
    text: str, document_id: str, metadata: dict, size: int = 900, overlap: int = 150
) -> list[Chunk]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    result = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + size)
        if end < len(clean):
            boundary = clean.rfind(". ", start, end)
            end = boundary + 1 if boundary > start + size // 2 else end
        result.append(
            Chunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                content=clean[start:end],
                metadata=metadata,
            )
        )
        start += max(1, end - start - overlap)
    return result


def parse_file(path: Path, document_id: str) -> list[Chunk]:
    ext, base = path.suffix.lower(), {"source": path.name}
    if ext in TEXT_EXTENSIONS:
        raw = path.read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"<[^>]+>", " ", raw) if ext in {".html", ".htm"} else raw
        return _chunks(raw, document_id, base)
    if ext == ".csv":
        rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
        text = "\n".join(" | ".join(row) for row in rows)
        return [
            chunk.model_copy(update={"modality": "table"})
            for chunk in _chunks(text, document_id, {**base, "kind": "table"})
        ]
    if ext in IMAGE_EXTENSIONS:
        with Image.open(path) as image:
            width, height = image.size
        return [
            Chunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                content=f"Image: {path.stem}",
                modality="image",
                metadata={**base, "path": str(path), "width": width, "height": height},
            )
        ]
    if ext == ".pdf":
        return _parse_pdf(path, document_id)
    raise ValueError(f"Unsupported file type: {ext}")


def _parse_pdf(path: Path, document_id: str) -> list[Chunk]:
    import fitz

    output: list[Chunk] = []
    with fitz.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            output.extend(
                _chunks(page.get_text(), document_id, {"source": path.name, "page": page_no})
            )
            for img_no, image in enumerate(page.get_images(full=True), start=1):
                xref = image[0]
                extracted = pdf.extract_image(xref)
                image_path = path.parent / f"{path.stem}_p{page_no}_img{img_no}.{extracted['ext']}"
                image_path.write_bytes(extracted["image"])
                output.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        document_id=document_id,
                        content=f"PDF image from {path.name}, page {page_no}",
                        modality="image",
                        metadata={"source": path.name, "page": page_no, "path": str(image_path)},
                    )
                )
    return output
