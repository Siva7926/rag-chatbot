import json
import re
from typing import List, Dict, Any, AsyncGenerator, Tuple, Optional
from langchain_core.documents import Document as LCDocument
from app.core.logging import get_logger
from app.llm.llm_factory import get_llm
from app.retrieval.retriever import RAGRetriever
from app.vectorstore.chroma_store import ChromaStoreManager
from app.prompts.templates import REPHRASE_PROMPT_TEMPLATE, QA_PROMPT_TEMPLATE

logger = get_logger(__name__)

class RAGService:
    """
    RAGService handles the end-to-end RAG pipeline, orchestrating
    conversational history rephrasing, vector document retrieval, and LLM Q&A.
    """
    def __init__(self) -> None:
        self.store_manager = ChromaStoreManager()
        self.retriever = RAGRetriever(self.store_manager)

    def _rephrase_question(self, chat_history: List[Dict[str, str]], question: str) -> str:
        """
        Uses the LLM to rephrase a follow-up user question based on chat history.
        """
        if not chat_history:
            return question
            
        history_str = ""
        for msg in chat_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            # Strip confidence marker if present in the history to avoid confusion
            content = re.sub(r'CONFI_SCORE:\s*\d+%', '', msg["content"], flags=re.IGNORECASE).strip()
            history_str += f"{role}: {content}\n"
            
        prompt = REPHRASE_PROMPT_TEMPLATE.format(chat_history=history_str, question=question)
        llm = get_llm(streaming=False)
        try:
            logger.info("Invoking LLM to rephrase follow-up query with chat history context.")
            response = llm.invoke(prompt)
            standalone_question = response.content.strip()
            logger.info(f"Generated standalone question: '{standalone_question}'")
            return standalone_question
        except Exception as e:
            logger.error(f"Failed to rephrase question; utilizing original question: {e}")
            return question

    def _format_context(self, docs: List[LCDocument]) -> str:
        """Formats a list of retrieved documents into a string for injection into prompt context."""
        formatted_chunks = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", f"Document {i}")
            chunk_text = f"--- Document Reference: {source} ---\n{doc.page_content}\n"
            formatted_chunks.append(chunk_text)
        return "\n".join(formatted_chunks)

    def _clean_and_get_confidence(self, text: str) -> Tuple[str, int]:
        """
        Extracts the confidence score token at the end of the text and returns
        the cleaned text response and integer score.
        """
        match = re.search(r'CONFI_SCORE:\s*(\d+)%', text, re.IGNORECASE)
        confidence = 80  # Default fallback score
        cleaned = text
        if match:
            confidence = int(match.group(1))
            # Clean up the marker from the text
            cleaned = re.sub(r'CONFI_SCORE:\s*\d+%', '', text, flags=re.IGNORECASE).strip()
        return cleaned, confidence

    async def chat_stream(
        self,
        question: str,
        chat_history: List[Dict[str, str]],
        filter_filename: Optional[str] = None,
        use_compression: bool = False,
        use_hybrid: bool = False,
        top_k: int = 5
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously streams answers back in SSE chunks. At the end, emits metadata
        containing source document citations and the confidence score.
        """
        standalone = self._rephrase_question(chat_history, question)
        docs = self.retriever.retrieve(
            query=standalone,
            filter_filename=filter_filename,
            use_compression=use_compression,
            use_hybrid=use_hybrid,
            top_k=top_k
        )
        
        context = self._format_context(docs)
        qa_prompt = QA_PROMPT_TEMPLATE.format(context=context, question=standalone)
        
        llm = get_llm(streaming=True)
        full_response = ""
        sources = list(set([doc.metadata.get("source", "Unknown Source") for doc in docs]))
        
        try:
            logger.info("Beginning streaming generated RAG response.")
            async for chunk in llm.astream(qa_prompt):
                content = chunk.content
                full_response += content
                yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                
            cleaned_text, confidence = self._clean_and_get_confidence(full_response)
            
            # Send the final response metadata packet
            meta_payload = {
                "type": "metadata",
                "sources": sources,
                "confidence": confidence,
                "cleaned_text": cleaned_text
            }
            yield f"data: {json.dumps(meta_payload)}\n\n"
        except Exception as e:
            logger.error(f"Error encountered during chat streaming: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    def chat_sync(
        self,
        question: str,
        chat_history: List[Dict[str, str]],
        filter_filename: Optional[str] = None,
        use_compression: bool = False,
        use_hybrid: bool = False,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Synchronous execution blocker that returns final answered JSON.
        """
        standalone = self._rephrase_question(chat_history, question)
        docs = self.retriever.retrieve(
            query=standalone,
            filter_filename=filter_filename,
            use_compression=use_compression,
            use_hybrid=use_hybrid,
            top_k=top_k
        )
        
        context = self._format_context(docs)
        qa_prompt = QA_PROMPT_TEMPLATE.format(context=context, question=standalone)
        
        llm = get_llm(streaming=False)
        logger.info("Invoking LLM for blocking Q&A response generation.")
        response = llm.invoke(qa_prompt)
        text = response.content
        
        cleaned_text, confidence = self._clean_and_get_confidence(text)
        sources = list(set([doc.metadata.get("source", "Unknown Source") for doc in docs]))
        
        return {
            "answer": cleaned_text,
            "sources": sources,
            "confidence": confidence
        }
