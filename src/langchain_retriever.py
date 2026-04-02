import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from src.keyword_search import keyword_search


class KeywordIRRetriever(BaseRetriever):
    """
    Minimal LangChain retriever that uses the project's keyword index.
    """

    top_k: int = Field(default=5)
    use_lemmatization: bool = Field(default=True)
    category: str = Field(default="")

    def _get_relevant_documents(self, query, *, run_manager=None):
        results = keyword_search(
            query=query,
            top_k=self.top_k,
            use_lemmatization=self.use_lemmatization,
        )
        docs = []
        for item in results:
            meta = dict(item.get("metadata", {}))
            if self.category and meta.get("category", "").lower() != self.category.lower():
                continue
            meta["score"] = item.get("score", 0.0)
            meta["matched_terms"] = item.get("matched_terms", [])
            docs.append(Document(page_content=item.get("text", ""), metadata=meta))
        return docs


def get_relevant_documents(query, top_k=5, use_lemmatization=True, category=""):
    retriever = KeywordIRRetriever(
        top_k=top_k,
        use_lemmatization=use_lemmatization,
        category=category,
    )
    return retriever.invoke(query)