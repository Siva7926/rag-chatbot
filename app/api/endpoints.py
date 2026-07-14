import os
import shutil
from pathlib import Path
from typing import List, Dict, Optional, Any
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, status, Query
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.core.config import settings
from app.core.logging import get_logger
from app.core.security import verify_api_key, validate_uploaded_file
from app.ingestion.document_loader import process_file
from app.vectorstore.chroma_store import ChromaStoreManager
from app.services.rag_service import RAGService

logger = get_logger(__name__)

router = APIRouter()
rag_service = RAGService()
store_manager = ChromaStoreManager()

class ChatRequest(BaseModel):
    question: str
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    filter_filename: Optional[str] = None
    use_compression: bool = False
    use_hybrid: bool = False
    top_k: int = Field(default=5, ge=1, le=10)
    stream: bool = True

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: int

@router.get("/health")
def health_check() -> Dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "healthy"}

@router.post("/documents/upload", dependencies=[Depends(verify_api_key)])
async def upload_document(
    file: UploadFile = File(...)
) -> Dict[str, Any]:
    """
    Validates, saves on disk, and indexes the uploaded document (PDF, DOCX, CSV, TXT, MD) into ChromaDB.
    """
    logger.info(f"Received file upload request: {file.filename}")
    
    # Read file content length for size validation
    content = await file.read()
    file_size = len(content)
    await file.seek(0)
    
    # Run safety extensions/size validations
    validate_uploaded_file(file.filename, file_size)
    
    # Save the file locally on the disk
    upload_path = settings.upload_path / file.filename
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"File saved to disk at: {upload_path}")
    except Exception as e:
        logger.error(f"Failed to save file to disk: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save document to server disk."
        )
    
    # Ingest and Index the document
    try:
        documents = process_file(upload_path)
        if not documents:
            raise ValueError("No text content could be extracted from the file.")
            
        store_manager.add_documents(documents)
        return {
            "filename": file.filename,
            "status": "success",
            "message": f"Successfully parsed and indexed {len(documents)} chunks."
        }
    except Exception as e:
        # Cleanup uploaded file if processing failed
        if upload_path.exists():
            os.remove(upload_path)
        logger.error(f"Ingestion pipeline failed for {file.filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document parsing/vectorization failed: {str(e)}"
        )

@router.get("/documents", dependencies=[Depends(verify_api_key)])
def list_documents() -> List[str]:
    """
    Returns lists of all unique files currently registered in ChromaDB.
    """
    return store_manager.list_documents()

@router.delete("/documents/{filename}", dependencies=[Depends(verify_api_key)])
def delete_document(filename: str) -> Dict[str, str]:
    """
    Removes vector representation database records and deletes the raw document from local storage.
    """
    logger.info(f"Received request to delete document: '{filename}'")
    
    # Delete from vector store
    db_deleted = store_manager.delete_document(filename)
    
    # Delete from local uploads folder
    local_path = settings.upload_path / filename
    disk_deleted = False
    if local_path.exists():
        try:
            os.remove(local_path)
            disk_deleted = True
            logger.info(f"Raw file {filename} deleted from uploads disk.")
        except Exception as e:
            logger.error(f"Failed to delete raw file {filename} from disk: {e}")
            
    if not db_deleted and not disk_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{filename}' not found in DB or disk."
        )
        
    return {
        "filename": filename,
        "status": "success",
        "message": f"Removed document from vectorstore (DB deletion: {db_deleted}, Disk deletion: {disk_deleted})."
    }

@router.post("/chat", dependencies=[Depends(verify_api_key)])
async def chat_interaction(request: ChatRequest):
    """
    Conversational Q&A endpoint. Resolves history and queries using the context index.
    Supports either SSE token streaming or full JSON return response.
    """
    if request.stream:
        generator = rag_service.chat_stream(
            question=request.question,
            chat_history=request.chat_history,
            filter_filename=request.filter_filename,
            use_compression=request.use_compression,
            use_hybrid=request.use_hybrid,
            top_k=request.top_k
        )
        return EventSourceResponse(generator)
    else:
        try:
            response = rag_service.chat_sync(
                question=request.question,
                chat_history=request.chat_history,
                filter_filename=request.filter_filename,
                use_compression=request.use_compression,
                use_hybrid=request.use_hybrid,
                top_k=request.top_k
            )
            return response
        except Exception as e:
            logger.error(f"Error in chat endpoint execution: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"RAG query execution failed: {str(e)}"
            )
