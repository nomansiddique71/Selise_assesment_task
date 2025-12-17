from typing import List, Tuple
from vector_store import VectorStore, Document
from config import Config

class Retriever:
    """Handles document retrieval with scoring"""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
    
    def retrieve(self, query: str, k: int = None) -> Tuple[List[Document], List[float]]:
        """Retrieve relevant documents with scores"""
        if k is None:
            k = Config.TOP_K_RESULTS
        
        results = self.vector_store.similarity_search_with_score(query, k=k)
        
        documents = [doc for doc, _ in results]
        scores = [score for _, score in results]
        
        return documents, scores
    
    def format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents into context string"""
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('source', 'Unknown')
            content = doc.page_content
            context_parts.append(f"[Document {i}] (Source: {source})\n{content}\n")
        
        return "\n".join(context_parts)
    
    def get_context_with_metadata(self, query: str) -> dict:
        """Get context with metadata for agent"""
        documents, scores = self.retrieve(query)
        
        return {
            'context': self.format_context(documents),
            'documents': documents,
            'scores': scores,
            'num_documents': len(documents)
        }