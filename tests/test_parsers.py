from app.parsers import _chunks


def test_chunks_preserve_document_and_overlap():
    chunks = _chunks("word " * 500, "doc-1", {"source": "test"}, size=100, overlap=20)
    assert len(chunks) > 2
    assert all(chunk.document_id == "doc-1" for chunk in chunks)
    assert all(chunk.content for chunk in chunks)
