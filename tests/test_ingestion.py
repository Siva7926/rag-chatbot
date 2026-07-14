import pytest
from pathlib import Path
from app.ingestion.document_loader import clean_text, load_document, process_file, DocumentIngestionError

def test_clean_text() -> None:
    """Verifies that the text cleaning helper normalizes spacing and line endings."""
    input_text = "  Hello \t World!  \r\n\n\nThis is a RAG test.   "
    expected = "Hello World!\n\nThis is a RAG test."
    assert clean_text(input_text) == expected

def test_load_plain_text(tmp_path: Path) -> None:
    """Tests load_document and process_file with a temporary text file."""
    test_file = tmp_path / "sample_doc.txt"
    content = "This is some test content.\nIt has multiple lines.\nLet us chunk it."
    test_file.write_text(content, encoding="utf-8")

    loaded_content = load_document(test_file)
    assert loaded_content == content

    # Test chunking splitter behavior
    chunks = process_file(test_file, chunk_size=20, chunk_overlap=5)
    assert len(chunks) > 0
    assert chunks[0].metadata["source"] == "sample_doc.txt"
    assert chunks[0].metadata["chunk_index"] == 0

def test_unsupported_file_extension() -> None:
    """Verifies that an unsupported extension raises a DocumentIngestionError."""
    bad_file = Path("document.xyz")
    with pytest.raises(DocumentIngestionError):
        load_document(bad_file)
