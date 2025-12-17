import os
import pickle
from typing import List, Tuple
import numpy as np
from openai import AzureOpenAI
from config import Config

class Document:
    """Simple document class"""
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}

class AzureEmbeddings:
    """Custom Azure OpenAI Embeddings wrapper"""
    
    def __init__(self, *args, **kwargs):
        # Ignore any extra arguments that might be passed
        try:
            self.client = AzureOpenAI(
                azure_endpoint=Config.AZURE_EMBEDDING_ENDPOINT,
                api_key=Config.AZURE_EMBEDDING_API_KEY,
                api_version=Config.AZURE_EMBEDDING_API_VERSION,
                max_retries=2,
                timeout=60.0
            )
            self.deployment = Config.AZURE_EMBEDDING_DEPLOYMENT
            print("Azure Embeddings client initialized successfully")
        except Exception as e:
            print(f"Error initializing Azure Embeddings: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        embeddings = []
        batch_size = 16
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for idx, text in enumerate(batch):
                try:
                    response = self.client.embeddings.create(
                        input=text[:8000],
                        model=self.deployment
                    )
                    embeddings.append(response.data[0].embedding)
                    if (i + idx + 1) % 10 == 0:
                        print(f"Embedded {i + idx + 1}/{len(texts)} documents")
                except Exception as e:
                    print(f"Error embedding text {i + idx}: {str(e)}")
                    embeddings.append([0.0] * 1536)
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        try:
            response = self.client.embeddings.create(
                input=text[:8000],
                model=self.deployment
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error embedding query: {str(e)}")
            return [0.0] * 1536

class VectorStore:
    """Custom vector store without external dependencies"""
    
    def __init__(self, *args, **kwargs):
        # Accept and ignore any extra arguments (like 'proxies')
        try:
            self.embeddings = AzureEmbeddings()
            self.documents = []
            self.vectors = None
            print("VectorStore initialized successfully")
        except Exception as e:
            print(f"Error initializing VectorStore: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def create_vector_store(self, documents: List[Document]):
        """Create vector store from documents"""
        print("Creating embeddings and building vector index...")
        print(f"Processing {len(documents)} document chunks...")
        
        self.documents = documents
        texts = [doc.page_content for doc in documents]
        
        embedding_list = self.embeddings.embed_documents(texts)
        self.vectors = np.array(embedding_list, dtype=np.float32)
        
        print("Vector store created successfully")
        return self
    
    def save_vector_store(self, path: str = None):
        """Save vector store to disk"""
        if path is None:
            path = Config.VECTOR_STORE_PATH
        
        if self.vectors is None:
            raise ValueError("Vector store not initialized")
        
        os.makedirs(path, exist_ok=True)
        
        np.save(os.path.join(path, "vectors.npy"), self.vectors)
        
        with open(os.path.join(path, "documents.pkl"), "wb") as f:
            pickle.dump(self.documents, f)
        
        print(f"Vector store saved to {path}")
    
    def load_vector_store(self, path: str = None):
        """Load vector store from disk"""
        if path is None:
            path = Config.VECTOR_STORE_PATH
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"Vector store not found at {path}")
        
        self.vectors = np.load(os.path.join(path, "vectors.npy"))
        
        with open(os.path.join(path, "documents.pkl"), "rb") as f:
            self.documents = pickle.load(f)
        
        print(f"Vector store loaded from {path}")
        return self
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
    
    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """Perform similarity search"""
        if k is None:
            k = Config.TOP_K_RESULTS
        
        if self.vectors is None:
            raise ValueError("Vector store not initialized")
        
        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        
        similarities = []
        for i, doc_vector in enumerate(self.vectors):
            sim = self.cosine_similarity(query_vector, doc_vector)
            similarities.append((i, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        top_k = similarities[:k]
        results = [self.documents[idx] for idx, _ in top_k]
        
        return results
    
    def similarity_search_with_score(self, query: str, k: int = None) -> List[Tuple[Document, float]]:
        """Perform similarity search with scores"""
        if k is None:
            k = Config.TOP_K_RESULTS
        
        if self.vectors is None:
            raise ValueError("Vector store not initialized")
        
        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        
        similarities = []
        for i, doc_vector in enumerate(self.vectors):
            sim = self.cosine_similarity(query_vector, doc_vector)
            distance = 1.0 - sim
            similarities.append((i, distance))
        
        similarities.sort(key=lambda x: x[1])
        
        top_k = similarities[:k]
        results = [(self.documents[idx], score) for idx, score in top_k]
        
        return results