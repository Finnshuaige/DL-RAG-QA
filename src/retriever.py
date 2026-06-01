from typing import List, Optional, Tuple

from langchain_core.documents import Document

from src.vector_store import get_vector_store
from config import config


class Retriever:
    def __init__(
        self,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ):
        self.top_k = top_k or config.RETRIEVAL_TOP_K
        self.score_threshold = score_threshold

    def retrieve(self, query: str) -> List[Document]:
        vector_store = get_vector_store()
        results = vector_store.similarity_search_with_relevance_scores(
            query, k=self.top_k
        )
        filtered: List[Document] = []
        for doc, score in results:
            if self.score_threshold is not None and score < self.score_threshold:
                continue
            doc.metadata["relevance_score"] = round(score, 4)
            filtered.append(doc)
        return filtered

    def retrieve_with_scores(self, query: str) -> List[Tuple[Document, float]]:
        vector_store = get_vector_store()
        results = vector_store.similarity_search_with_relevance_scores(
            query, k=self.top_k
        )
        if self.score_threshold is not None:
            results = [(d, s) for d, s in results if s >= self.score_threshold]
        return results

    def format_context(self, documents: List[Document]) -> str:
        if not documents:
            return ""

        parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("file_name", "未知来源")
            page = doc.metadata.get("page", "")
            score = doc.metadata.get("relevance_score", "")
            header = f"[参考资料 {i}]"
            if page != "" and page is not None:
                header += f" 来源: {source} (第{page + 1}页)"
            else:
                header += f" 来源: {source}"
            if score:
                header += f" 相关度: {score}"
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)
