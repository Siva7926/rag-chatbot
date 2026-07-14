import os
import csv
import re
from pathlib import Path
from typing import List
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LCDocument
from app.core.logging import get_logger

logger = get_logger(__name__)

class DocumentIngestionError(Exception):
    """Custom exception raised when document ingestion fails."""
    pass

def load_txt_or_md(file_path: Path) -> str:
    """Reads a plain text or markdown file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error loading text/md file {file_path.name}: {e}")
        raise DocumentIngestionError(f"Failed to read text/md file: {e}")

def load_pdf(file_path: Path) -> str:
    """Extracts text from a PDF file using PyPDF."""
    try:
        reader = PdfReader(file_path)
        text = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
        return "\n\n".join(text)
    except Exception as e:
        logger.error(f"Error loading PDF file {file_path.name}: {e}")
        raise DocumentIngestionError(f"Failed to parse PDF file: {e}")

def load_docx(file_path: Path) -> str:
    """Extracts text from a Word Document file (.docx) using python-docx."""
    try:
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs if p.text])
    except Exception as e:
        logger.error(f"Error loading DOCX file {file_path.name}: {e}")
        raise DocumentIngestionError(f"Failed to parse DOCX file: {e}")

def load_csv(file_path: Path) -> str:
    """Extracts text from a CSV file by converting each row to a key-value sequence."""
    try:
        rows = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Format row as column: value list
                row_str = ", ".join([f"{k}: {v}" for k, v in row.items() if k is not None])
                rows.append(row_str)
        return "\n".join(rows)
    except Exception as e:
        logger.error(f"Error loading CSV file {file_path.name}: {e}")
        raise DocumentIngestionError(f"Failed to parse CSV file: {e}")

def load_document(file_path: Path) -> str:
    """Routes the file to the appropriate loader based on its extension."""
    ext = file_path.suffix.lower()
    if ext in [".txt", ".md"]:
        return load_txt_or_md(file_path)
    elif ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    elif ext == ".csv":
        return load_csv(file_path)
    else:
        raise DocumentIngestionError(f"Unsupported file type: {ext}")

def clean_text(text: str) -> str:
    """Cleans up text formatting: standardizes newlines and eliminates redundant spacing."""
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' +\n', '\n', text)
    return text.strip()

def process_file(file_path: Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[LCDocument]:
    """
    Loads, cleans, and splits a file into a list of LangChain Document objects.
    """
    logger.info(f"Processing file: {file_path.name}")
    raw_content = load_document(file_path)
    cleaned_content = clean_text(raw_content)
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    
    chunks = splitter.split_text(cleaned_content)
    
    documents = []
    for i, chunk in enumerate(chunks):
        doc = LCDocument(
            page_content=chunk,
            metadata={
                "source": file_path.name,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }
        )
        documents.append(doc)
        
    logger.info(f"Split {file_path.name} into {len(documents)} chunks.")
    return documents
