import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Azure OpenAI Configuration
    AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
    
    # Azure Embedding Configuration
    AZURE_EMBEDDING_ENDPOINT = os.getenv("AZURE_EMBEDDING_ENDPOINT")
    AZURE_EMBEDDING_API_KEY = os.getenv("AZURE_EMBEDDING_API_KEY")
    AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME")
    AZURE_EMBEDDING_API_VERSION = os.getenv("AZURE_EMBEDDING_API_VERSION")
    
    # System Configuration
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_RESULTS = 5
    TEMPERATURE = 0.7
    MAX_TOKENS = 1500
    
    # Paths
    DOCUMENTS_PATH = "documents"
    VECTOR_STORE_PATH = "data/faiss_index"
    
    @classmethod
    def validate(cls):
        """Validate all required configurations are set"""
        required_configs = [
            cls.AZURE_OPENAI_ENDPOINT,
            cls.AZURE_OPENAI_API_KEY,
            cls.AZURE_OPENAI_DEPLOYMENT,
            cls.AZURE_EMBEDDING_ENDPOINT,
            cls.AZURE_EMBEDDING_API_KEY,
            cls.AZURE_EMBEDDING_DEPLOYMENT
        ]
        
        if not all(required_configs):
            raise ValueError("Missing required environment variables. Check your .env file.")
        
        return True