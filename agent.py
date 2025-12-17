from typing import Dict, List
from openai import AzureOpenAI
from retriever import Retriever
from config import Config

class RAGAgent:
    """Agentic RAG system with tool calling, self-reflection, and answer generation"""
    
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        try:
            self.client = AzureOpenAI(
                azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
                api_key=Config.AZURE_OPENAI_API_KEY,
                api_version=Config.AZURE_OPENAI_API_VERSION,
                max_retries=2,
                timeout=60.0
            )
            print("RAG Agent client initialized")
        except Exception as e:
            print(f"Error initializing RAG Agent: {str(e)}")
            raise
        self.conversation_history = []
    
    def tool_call_retriever(self, query: str) -> Dict:
        """Tool: Retrieve relevant documents"""
        print(f"Tool Call: Retrieving documents for query: '{query}'")
        context_data = self.retriever.get_context_with_metadata(query)
        print(f"Retrieved {context_data['num_documents']} documents")
        return context_data
    
    def self_reflection(self, query: str, context: str, initial_answer: str) -> Dict:
        """Tool: Self-reflect on the answer quality"""
        print("Tool Call: Self-reflecting on answer quality...")
        
        reflection_prompt = f"""
You are a critical evaluator. Assess the following answer based on the given context.

Query: {query}

Context:
{context}

Answer:
{initial_answer}

Evaluate:
1. Is the answer accurate and grounded in the context?
2. Are there any hallucinations or unsupported claims?
3. Is the answer complete and addresses all parts of the query?
4. Confidence score (0-100)

Provide your evaluation in this format:
ACCURACY: [your assessment]
HALLUCINATIONS: [any issues found]
COMPLETENESS: [your assessment]
CONFIDENCE: [0-100]
IMPROVEMENT: [suggestions if any]
"""
        
        response = self.client.chat.completions.create(
            model=Config.AZURE_OPENAI_DEPLOYMENT,
            messages=[{"role": "user", "content": reflection_prompt}],
            temperature=0.3,
            max_tokens=500
        )
        
        reflection = response.choices[0].message.content
        print("Self-reflection completed")
        
        return {
            'reflection': reflection,
            'needs_improvement': 'CONFIDENCE: 5' in reflection or 'CONFIDENCE: 6' in reflection
        }
    
    def generate_final_answer(self, query: str, context: str, reflection: str = None) -> str:
        """Tool: Generate final answer"""
        print("Tool Call: Generating final answer...")
        
        system_prompt = """You are a helpful AI assistant with access to domain-specific documents.
Your task is to answer questions accurately based ONLY on the provided context.

Rules:
1. Only use information from the provided context
2. If the answer is not in the context, say "I don't have enough information to answer this question."
3. Cite document numbers when making claims
4. Be concise but complete
5. Do not hallucinate or make up information"""
        
        # Build user prompt without backslash in f-string
        reflection_part = ""
        if reflection:
            reflection_part = f"Previous reflection on answer quality:\n{reflection}\n\n"
        
        user_prompt = f"""Context from retrieved documents:
{context}

Question: {query}

{reflection_part}Please provide a clear, accurate answer based on the context above."""
        
        response = self.client.chat.completions.create(
            model=Config.AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=Config.TEMPERATURE,
            max_tokens=Config.MAX_TOKENS
        )
        
        answer = response.choices[0].message.content
        print("Final answer generated")
        
        return answer
    
    def run(self, query: str, enable_reflection: bool = True) -> Dict:
        """Run the complete agentic pipeline"""
        print(f"\n{'='*60}")
        print(f"Starting Agentic RAG Pipeline")
        print(f"{'='*60}\n")
        
        # Step 1: Tool Call - Retrieve documents
        context_data = self.tool_call_retriever(query)
        context = context_data['context']
        
        # Step 2: Generate initial answer
        initial_answer = self.generate_final_answer(query, context)
        
        # Step 3: Self-reflection (if enabled)
        reflection_result = None
        final_answer = initial_answer
        
        if enable_reflection:
            reflection_result = self.self_reflection(query, context, initial_answer)
            
            # If reflection suggests improvement, regenerate
            if reflection_result['needs_improvement']:
                print("Regenerating answer based on reflection...")
                final_answer = self.generate_final_answer(
                    query, 
                    context, 
                    reflection_result['reflection']
                )
        
        print(f"\n{'='*60}")
        print(f"Pipeline Completed")
        print(f"{'='*60}\n")
        
        return {
            'query': query,
            'answer': final_answer,
            'context': context,
            'documents': context_data['documents'],
            'scores': context_data['scores'],
            'reflection': reflection_result['reflection'] if reflection_result else None,
            'initial_answer': initial_answer if enable_reflection else None
        }
    
    def chat(self, user_message: str) -> str:
        """Simple chat interface"""
        self.conversation_history.append({"role": "user", "content": user_message})
        
        result = self.run(user_message, enable_reflection=True)
        answer = result['answer']
        
        self.conversation_history.append({"role": "assistant", "content": answer})
        
        return answer