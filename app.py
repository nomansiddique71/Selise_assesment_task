import streamlit as st
import os
from pathlib import Path
from config import Config
from document_processor import DocumentProcessor
from vector_store import VectorStore
from retriever import Retriever
from agent import RAGAgent

# Page configuration
st.set_page_config(
    page_title="Mini Agentic RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .document-box {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .score-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize Streamlit session state"""
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'vector_store_loaded' not in st.session_state:
        st.session_state.vector_store_loaded = False
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

def setup_vector_store():
    """Setup or load vector store"""
    try:
        # Check if vector store exists
        if os.path.exists(Config.VECTOR_STORE_PATH):
            with st.spinner("Loading existing vector store..."):
                vector_store = VectorStore()
                vector_store.load_vector_store()
                st.success("Vector store loaded successfully!")
                return vector_store
        else:
            # Create new vector store
            with st.spinner("Processing documents and creating vector store..."):
                processor = DocumentProcessor()
                chunks = processor.process_documents()
                
                vector_store = VectorStore()
                vector_store.create_vector_store(chunks)
                vector_store.save_vector_store()
                
                st.success(f"Vector store created with {len(chunks)} chunks!")
                return vector_store
    except Exception as e:
        st.error(f"Error setting up vector store: {str(e)}")
        return None

def display_sidebar():
    """Display sidebar with configuration and stats"""
    with st.sidebar:
        st.markdown("## Configuration")
        
        # Display config status
        try:
            Config.validate()
            st.success(" Configuration Valid")
        except ValueError as e:
            st.error(f"{str(e)}")
        
        st.markdown("---")
        
        # System settings
        st.markdown("### System Settings")
        enable_reflection = st.checkbox("Enable Self-Reflection", value=True)
        top_k = st.slider("Number of Documents to Retrieve", 1, 10, Config.TOP_K_RESULTS)
        
        st.markdown("---")
        
        # Document management
        st.markdown("### Document Management")
        
        if st.button("Rebuild Vector Store"):
            if os.path.exists(Config.VECTOR_STORE_PATH):
                import shutil
                shutil.rmtree(Config.VECTOR_STORE_PATH)
            st.session_state.vector_store_loaded = False
            st.session_state.agent = None
            st.rerun()
        
        # Display documents info
        if os.path.exists(Config.DOCUMENTS_PATH):
            docs = list(Path(Config.DOCUMENTS_PATH).rglob("*.pdf")) + \
                   list(Path(Config.DOCUMENTS_PATH).rglob("*.txt"))
            st.info(f"Documents in folder: {len(docs)}")
        
        st.markdown("---")
        
        # About
        st.markdown("### About")
        st.markdown("""
        **Mini Agentic RAG System**
        
        Features:
        - RAG Pipeline
        - Document Chunking
        - FAISS Vector Store
        - Agentic Behavior
        - Tool Calling
        - Self-Reflection
        - Chat Interface
        """)
        
        return enable_reflection, top_k

def display_result(result: dict):
    """Display query result in an organized manner"""
    
    # Answer
    st.markdown("### Answer")
    st.markdown(f"<div style='background-color: #E3F2FD; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0;'>{result['answer']}</div>", unsafe_allow_html=True)
    
    # Tabs for additional information
    tab1, tab2, tab3 = st.tabs([" Retrieved Documents", " Reflection", "Details"])
    
    with tab1:
        st.markdown("#### Retrieved Documents")
        for i, (doc, score) in enumerate(zip(result['documents'], result['scores']), 1):
            with st.expander(f"Document {i} - Similarity: {1-score:.4f}"):
                st.markdown(f"**Source:** {doc.metadata.get('source', 'Unknown')}")
                st.markdown(f"**Content:**")
                st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
    
    with tab2:
        if result.get('reflection'):
            st.markdown("#### Self-Reflection Analysis")
            st.text(result['reflection'])
            
            if result.get('initial_answer'):
                st.markdown("---")
                st.markdown("#### Initial Answer (Before Reflection)")
                st.info(result['initial_answer'])
        else:
            st.info("Self-reflection was disabled for this query.")
    
    with tab3:
        st.markdown("#### Query Details")
        st.json({
            'query': result['query'],
            'num_documents_retrieved': len(result['documents']),
            'avg_similarity_score': f"{1 - sum(result['scores'])/len(result['scores']):.4f}",
            'reflection_enabled': result.get('reflection') is not None
        })

def main():
    """Main application"""
    initialize_session_state()
    
    # Header
    st.markdown("<div class='main-header'> Mini Agentic RAG System</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Domain Knowledge QA with Agentic Behavior</div>", unsafe_allow_html=True)
    
    # Sidebar
    enable_reflection, top_k = display_sidebar()
    
    # Update config
    Config.TOP_K_RESULTS = top_k
    
    # Initialize agent if not already done
    if not st.session_state.vector_store_loaded:
        with st.spinner("Initializing RAG system..."):
            vector_store = setup_vector_store()
            
            if vector_store:
                retriever = Retriever(vector_store)
                st.session_state.agent = RAGAgent(retriever)
                st.session_state.vector_store_loaded = True
    
    # Main interface
    if st.session_state.agent:
        
        # Mode selection
        mode = st.radio("Select Mode:", [" Chat Mode", " Single Query Mode"], horizontal=True)
        
        if mode == " Single Query Mode":
            st.markdown("---")
            
            # Query input
            query = st.text_area("Enter your question:", height=100, placeholder="What would you like to know?")
            
            col1, col2, col3 = st.columns([1, 1, 4])
            with col1:
                submit_button = st.button(" Submit Query", type="primary")
            with col2:
                clear_button = st.button(" Clear")
            
            if submit_button and query:
                with st.spinner("Processing your query..."):
                    result = st.session_state.agent.run(query, enable_reflection=enable_reflection)
                    display_result(result)
            
            if clear_button:
                st.rerun()
        
        else:  # Chat Mode
            st.markdown("---")
            
            # Display chat history
            chat_container = st.container()
            with chat_container:
                for message in st.session_state.chat_history:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Type your message here..."):
                # Add user message to chat history
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Get agent response
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        response = st.session_state.agent.chat(prompt)
                    st.markdown(response)
                
                # Add assistant response to chat history
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                st.rerun()
            
            # Clear chat button
            if st.button(" Clear Chat History"):
                st.session_state.chat_history = []
                st.session_state.agent.conversation_history = []
                st.rerun()
    
    else:
        st.error("Failed to initialize the RAG system. Please check your configuration and documents.")

if __name__ == "__main__":
    main()