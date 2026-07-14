import pytest
from langchain_core.embeddings import FakeEmbeddings
from app.vectorstore.chroma_store import ChromaStoreManager

def test_chroma_store_manager_embeddings_mocking(monkeypatch) -> None:
    """
    Validates that the Chroma store wrapper correctly loads the embeddings
    and initializes vectorstore parameters without real keys.
    """
    def mock_get_embeddings():
        return FakeEmbeddings(size=1536)
        
    # Override get_embeddings in chroma_store with our mock version
    monkeypatch.setattr("app.vectorstore.chroma_store.get_embeddings", mock_get_embeddings)
    
    manager = ChromaStoreManager(collection_name="test_collection")
    assert manager.collection_name == "test_collection"
    assert isinstance(manager.embeddings, FakeEmbeddings)
