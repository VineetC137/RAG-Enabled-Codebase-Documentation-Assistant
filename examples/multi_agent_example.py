"""
Example usage of MultiAgentSystem for RAG-Enabled Codebase Documentation Assistant.

This example demonstrates how to use the MultiAgentSystem to process queries
and generate comprehensive responses using local models.

Note: This example requires Ollama to be installed and running with the codellama model.
Install: https://ollama.ai/
Run: ollama pull codellama
"""

import tempfile
from pathlib import Path

from src.rag_assistant.multi_agent_system import MultiAgentSystem
from src.rag_assistant.vector_database import VectorDatabase
from src.rag_assistant.embeddings import EmbeddingGenerator
from src.rag_assistant.models import CodeChunk


def create_sample_chunks():
    """Create sample code chunks for demonstration."""
    chunks = [
        CodeChunk(
            content="""def calculate_fibonacci(n):
    \"\"\"Calculate the nth Fibonacci number using recursion.\"\"\"
    if n <= 1:
        return n
    return calculate_fibonacci(n-1) + calculate_fibonacci(n-2)""",
            metadata={
                "file_path": "math_utils.py",
                "name": "calculate_fibonacci",
                "node_type": "function",
                "line_range": "1-5"
            },
            chunk_id="fib_func",
            embedding=None  # Will be generated
        ),
        CodeChunk(
            content="""class Calculator:
    \"\"\"A simple calculator class.\"\"\"
    
    def add(self, a, b):
        \"\"\"Add two numbers.\"\"\"
        return a + b
    
    def multiply(self, a, b):
        \"\"\"Multiply two numbers.\"\"\"
        return a * b""",
            metadata={
                "file_path": "calculator.py",
                "name": "Calculator",
                "node_type": "class",
                "line_range": "1-10"
            },
            chunk_id="calc_class",
            embedding=None  # Will be generated
        )
    ]
    return chunks


def main():
    """Main example function."""
    print("RAG-Enabled Codebase Documentation Assistant - MultiAgentSystem Example")
    print("=" * 70)
    
    # Create temporary database
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Using temporary database: {temp_dir}")
        
        # Initialize components
        vector_db = VectorDatabase(persist_directory=temp_dir)
        embedding_gen = EmbeddingGenerator()
        
        # Create and store sample chunks
        print("\n1. Creating sample code chunks...")
        chunks = create_sample_chunks()
        
        print("2. Generating embeddings...")
        chunks_with_embeddings = embedding_gen.generate_embeddings(chunks)
        
        print("3. Storing chunks in vector database...")
        vector_db.store_chunks(chunks_with_embeddings)
        
        try:
            # Initialize MultiAgentSystem
            print("4. Initializing MultiAgentSystem...")
            system = MultiAgentSystem(vector_db, model_name="codellama")
            
            # Display system information
            print("\n5. System Information:")
            info = system.get_system_info()
            for key, value in info.items():
                print(f"   {key}: {value}")
            
            # Test different query types
            queries = [
                "Explain how the fibonacci function works",
                "What dependencies does the Calculator class have?",
                "Generate a docstring for the add method",
                "Create a summary of the math utilities",
                "Generate a README for this codebase"
            ]
            
            print("\n6. Processing sample queries:")
            print("-" * 50)
            
            for i, query in enumerate(queries, 1):
                print(f"\nQuery {i}: {query}")
                try:
                    result = system.process_query(query)
                    
                    print(f"Response: {result['response'][:200]}...")
                    print(f"Sources: {len(result['sources'])} chunks")
                    print(f"Query Type: {result['metadata']['query_type']}")
                    
                except Exception as e:
                    print(f"Error processing query: {e}")
            
            # Validate system setup
            print("\n7. Validating system setup...")
            is_valid = system.validate_system_setup()
            print(f"System validation: {'PASSED' if is_valid else 'FAILED'}")
            
        except Exception as e:
            print(f"Error initializing MultiAgentSystem: {e}")
            print("\nThis is expected if Ollama is not installed or running.")
            print("To use this example:")
            print("1. Install Ollama: https://ollama.ai/")
            print("2. Pull the codellama model: ollama pull codellama")
            print("3. Ensure Ollama is running")


if __name__ == "__main__":
    main()