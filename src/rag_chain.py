from typing import List, Dict, Optional

from src.document_loader import get_document_chunks
from src.vector_store import add_documents, rebuild_vector_store, get_collection_stats
from src.retriever import Retriever
from src.llm import DeepSeekLLM
from config import config


class RAGChain:
    def __init__(self):
        self.retriever = Retriever()
        self.llm = DeepSeekLLM()

    def build_index(self, data_dir: Optional[str] = None, force_rebuild: bool = False):
        chunks = get_document_chunks(data_dir)
        if not chunks:
            print("[RAG] 未找到任何文档")
            return 0

        if force_rebuild:
            return rebuild_vector_store(chunks)
        return add_documents(chunks)

    def query(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
    ) -> Dict:
        if top_k:
            self.retriever.top_k = top_k

        retrieved_docs = self.retriever.retrieve(question)

        context = self.retriever.format_context(retrieved_docs)

        answer = self.llm.generate(
            query=question,
            context=context,
            chat_history=chat_history,
        )

        sources = []
        for doc in retrieved_docs:
            sources.append({
                "file_name": doc.metadata.get("file_name", "未知"),
                "page": doc.metadata.get("page", ""),
                "score": doc.metadata.get("relevance_score", 0),
                "snippet": doc.page_content[:200],
            })

        return {
            "question": question,
            "answer": answer,
            "context": context,
            "sources": sources,
        }

    def query_stream(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
    ):
        if top_k:
            self.retriever.top_k = top_k

        retrieved_docs = self.retriever.retrieve(question)
        context = self.retriever.format_context(retrieved_docs)

        sources = []
        for doc in retrieved_docs:
            sources.append({
                "file_name": doc.metadata.get("file_name", "未知"),
                "page": doc.metadata.get("page", ""),
                "score": doc.metadata.get("relevance_score", 0),
                "snippet": doc.page_content[:200],
            })

        yield {"type": "sources", "data": sources}

        for token in self.llm.generate_stream(question, context, chat_history):
            yield {"type": "token", "data": token}

        yield {"type": "done", "data": None}

    def get_stats(self) -> Dict:
        vector_stats = get_collection_stats()
        return {
            "vector_db": vector_stats,
            "model": config.DEEPSEEK_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "top_k": config.RETRIEVAL_TOP_K,
        }


_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain
