import os
from typing import List
from pypdf import PdfReader
from config import Config

class Document:
    """Simple document class"""
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}

class DocumentProcessor:
    """Handles document loading and chunking"""
    
    def __init__(self):
        self.chunk_size = Config.CHUNK_SIZE
        self.chunk_overlap = Config.CHUNK_OVERLAP
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load a single PDF file"""
        documents = []
        try:
            reader = PdfReader(file_path)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={'source': file_path, 'page': page_num}
                    )
                    documents.append(doc)
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
        return documents
    
    def load_txt(self, file_path: str) -> List[Document]:
        """Load a single TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                if text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={'source': file_path}
                    )
                    return [doc]
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
        return []
    
    def load_documents(self, directory: str) -> List[Document]:
        """Load documents from directory"""
        documents = []
        
        if not os.path.exists(directory):
            return documents
        
        for root, _, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                
                if file.lower().endswith('.pdf'):
                    documents.extend(self.load_pdf(file_path))
                elif file.lower().endswith('.txt'):
                    documents.extend(self.load_txt(file_path))
        
        return documents
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + self.chunk_size
            
            # Try to find a good breaking point
            if end < text_len:
                # Look for sentence endings
                for i in range(end, max(start, end - 100), -1):
                    if text[i] in '.!?\n':
                        end = i + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.chunk_overlap if end < text_len else end
        
        return chunks
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        chunked_docs = []
        
        for doc in documents:
            text_chunks = self.chunk_text(doc.page_content)
            
            for i, chunk in enumerate(text_chunks):
                metadata = doc.metadata.copy()
                metadata['chunk_id'] = i
                metadata['total_chunks'] = len(text_chunks)
                
                chunked_doc = Document(
                    page_content=chunk,
                    metadata=metadata
                )
                chunked_docs.append(chunked_doc)
        
        return chunked_docs
    
    def process_documents(self, directory: str = None) -> List[Document]:
        """Complete document processing pipeline"""
        if directory is None:
            directory = Config.DOCUMENTS_PATH
        
        if not os.path.exists(directory):
            os.makedirs(directory)
            raise FileNotFoundError(f"No documents found in {directory}. Please add documents.")
        
        print(f"Loading documents from {directory}...")
        documents = self.load_documents(directory)
        print(f"Loaded {len(documents)} documents")
        
        if not documents:
            raise ValueError(f"No valid documents found in {directory}")
        
        print("Chunking documents...")
        chunks = self.chunk_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        return chunks