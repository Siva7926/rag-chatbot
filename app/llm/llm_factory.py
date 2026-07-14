import os
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

def get_embeddings():
    """
    Returns the configured LangChain Embeddings instance based on environment variables.
    """
    provider = settings.EMBEDDING_PROVIDER.lower()
    model = settings.EMBEDDING_MODEL
    logger.info(f"Initializing embedding provider: '{provider}' with model: '{model}'")
    
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        # Fallback to check raw environment variable
        api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "mock_key_for_testing":
            logger.warning("Using mock or missing OpenAI API key for embeddings.")
        return OpenAIEmbeddings(
            model=model,
            openai_api_key=api_key
        )
    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=model
        )
    elif provider == "ollama":
        from langchain_community.embeddings import OllamaEmbeddings
        return OllamaEmbeddings(
            model=model,
            base_url=settings.OLLAMA_BASE_URL
        )
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")

def get_llm(streaming: bool = False, temperature: float = 0.0):
    """
    Returns the configured LangChain Chat model instance based on environment variables.
    """
    provider = settings.LLM_PROVIDER.lower()
    model = settings.LLM_MODEL
    logger.info(f"Initializing LLM provider: '{provider}' with model: '{model}', streaming={streaming}")
    
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "mock_key_for_testing":
            logger.warning("Using mock or missing OpenAI API key for LLM.")
        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            temperature=temperature,
            streaming=streaming
        )
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = settings.GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "mock_key_for_testing":
            logger.warning("Using mock or missing Google API key for LLM.")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            streaming=streaming
        )
    elif provider == "ollama":
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(
            model=model,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=temperature
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
