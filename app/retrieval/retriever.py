from typing import List, Optional
from langchain_core.documents import Document as LCDocument
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from app.core.logging import get_logger
from app.vectorstore.chroma_store import ChromaStoreManager

logger = get_logger(__name__)

class RAGRetriever:
    """
    RAGRetriever manages document retrieval workflows.
    Supports semantic vector search, hybrid keyword search (BM25 + Chroma),
    metadata filtering, and context compression.
    """
    def __init__(self, store_manager: ChromaStoreManager):
        self.store_manager = store_manager

    def retrieve(
        self,
        query: str,
        filter_filename: Optional[str] = None,
        use_compression: bool = False,
        use_hybrid: bool = False,
        top_k: int = 5
    ) -> List[LCDocument]:
        """
        Retrieves context documents matching the query.
        """
        logger.info(f"Retrieving context for query: '{query}' | filter_filename={filter_filename} | use_compression={use_compression} | use_hybrid={use_hybrid}")
        
        db = self.store_manager.db
        search_kwargs = {"k": top_k}
        
        # Add metadata filters if applicable
        if filter_filename:
            search_kwargs["filter"] = {"source": filter_filename}
            
        vector_retriever = db.as_retriever(search_kwargs=search_kwargs)
        active_retriever = vector_retriever
        
        # Implement Hybrid Search (Chroma + BM25 keyword search)
        if use_hybrid:
            try:
                # Fetch all documents to construct the BM25 index corpus
                result = db.get()
                ids = result.get("ids", [])
                metadatas = result.get("metadatas", [])
                documents = result.get("documents", [])
                
                if documents:
                    lc_docs = []
                    for doc, meta in zip(documents, metadatas):
                        if filter_filename and meta.get("source") != filter_filename:
                            continue
                        lc_docs.append(LCDocument(page_content=doc, metadata=meta))
                    
                    if lc_docs:
                        bm25_retriever = BM25Retriever.from_documents(lc_docs)
                        bm25_retriever.k = top_k
                        
                        # Ensemble retrievers (60% weight to vector search, 40% to keyword BM25)
                        active_retriever = EnsembleRetriever(
                            retrievers=[vector_retriever, bm25_retriever],
                            weights=[0.6, 0.4]
                        )
                        logger.info("Hybrid (Vector + BM25) retriever ensembled successfully.")
            except Exception as e:
                logger.warning(f"Could not build hybrid search corpus. Falling back to vector search: {e}")

        # Implement Context Compression (removes chunks failing similarity threshold)
        if use_compression:
            try:
                embeddings = self.store_manager.embeddings
                # Only return chunks with cosine similarity >= 0.70 with the query
                embeddings_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.7)
                compression_retriever = ContextualCompressionRetriever(
                    base_compressor=embeddings_filter,
                    base_retriever=active_retriever
                )
                active_retriever = compression_retriever
                logger.info("Contextual compression filter enabled.")
            except Exception as e:
                logger.warning(f"Could not setup context compression. Falling back to uncompressed: {e}")

        # Retrieve documents
        retrieved_docs = active_retriever.invoke(query)
        logger.info(f"Retrieved {len(retrieved_docs)} context documents.")
        return retrieved_docs
