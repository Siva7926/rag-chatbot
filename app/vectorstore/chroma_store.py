import os
from pathlib import Path
from typing import List, Set, Dict, Any
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document as LCDocument
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.llm_factory import get_embeddings

logger = get_logger(__name__)

class ChromaStoreManager:
    """
    Wrapper around LangChain Chroma to simplify document operations:
    indexing, listing, querying, and deleting files.
    """
    def __init__(self, collection_name: str = "rag_collection"):
        self.collection_name = collection_name
        self.persist_directory = str(settings.vectorstore_path)
        self.embeddings = get_embeddings()
        self._db: Optional[Chroma] = None

    @property
    def db(self) -> Chroma:
        """Lazy initialization of Chroma instance to avoid loading embeddings at import time."""
        if self._db is None:
            logger.info(f"Initializing ChromaDB connection. Directory: {self.persist_directory}")
            self._db = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
        return self._db

    def add_documents(self, documents: List[LCDocument]) -> None:
        """
        Adds multiple chunked documents to the vector store.
        """
        if not documents:
            return
        logger.info(f"Adding {len(documents)} document chunks to ChromaDB.")
        self.db.add_documents(documents)
        # Chroma persist is automatic in newer versions, but we log the success
        logger.info("Successfully added chunks to ChromaDB.")

    def list_documents(self) -> List[str]:
        """
        Returns a sorted list of unique document filenames present in the vector store.
        """
        try:
            # Retrieve all metadata fields
            result = self.db.get(include=["metadatas"])
            metadatas = result.get("metadatas", [])
            sources = set()
            for m in metadatas:
                if m and "source" in m:
                    sources.add(m["source"])
            return sorted(list(sources))
        except Exception as e:
            logger.error(f"Failed to list documents from ChromaDB: {e}")
            return []

    def delete_document(self, filename: str) -> bool:
        """
        Removes all vector chunks belonging to the specified filename.
        """
        try:
            logger.info(f"Attempting to delete document: {filename} from ChromaDB.")
            # Search for all chunk IDs associated with the source filename
            result = self.db.get(where={"source": filename})
            ids = result.get("ids", [])
            
            if ids:
                logger.info(f"Deleting {len(ids)} chunks for {filename}.")
                self.db.delete(ids=ids)
                logger.info(f"Successfully deleted {filename} from vector store.")
                return True
            else:
                logger.warning(f"No chunks found for document: {filename} in vector store.")
                return False
        except Exception as e:
            logger.error(f"Error deleting document {filename} from ChromaDB: {e}")
            raise e
            
    def get_document_count(self, filename: str) -> int:
        """
        Returns the number of vector chunks stored for a given file.
        """
        try:
            result = self.db.get(where={"source": filename})
            return len(result.get("ids", []))
        except Exception:
            return 0
