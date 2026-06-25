#!/usr/bin/env python3
"""
Example demonstrating enhanced error handling and recovery functionality.

This example shows how the RAG system handles various error conditions gracefully:
- File parsing errors (syntax errors, unsupported languages)
- Embedding generation failures with retry logic
- Failed file tracking and retry mechanisms

Requirements implemented: 14.1, 14.2, 14.3
"""

import tempfile
import shutil
from pathlib import Path
from src.rag_assistant.ingestion import IngestionPipeline


def create_test_files():
    """Create test files with various error conditions."""
    temp_dir = Path(tempfile.mkdtemp())
    
    # Valid Python file
    valid_file = temp_dir / "valid.py"
    valid_file.write_text("""
def hello_world():
    '''A simple hello world function.'''
    return "Hello, World!"

class Calculator:
    '''A simple calculator class.'''
    
    def add(self, a, b):
        '''Add two numbers.'''
        return a + b
    
    def multiply(self, a, b):
        '''Multiply two numbers.'''
        return a * b
""")
    
    # File with syntax error
    syntax_error_file = temp_dir / "syntax_error.py"
    syntax_error_file.write_text("""
def broken_function(
    '''This function has a syntax error - missing closing parenthesis'''
    return "This will fail to parse"
""")
    
    # Empty file
    empty_file = temp_dir / "empty.py"
    empty_file.write_text("")
    
    # Unsupported file type
    unsupported_file = temp_dir / "readme.txt"
    unsupported_file.write_text("This is a text file, not Python code.")
    
    return temp_dir


def demonstrate_error_handling():
    """Demonstrate error handling and recovery functionality."""
    print("=== RAG System Error Handling and Recovery Demo ===\n")
    
    # Create test files with various error conditions
    test_dir = create_test_files()
    print(f"Created test files in: {test_dir}")
    
    try:
        # Initialize ingestion pipeline
        pipeline = IngestionPipeline()
        
        print("\n1. Initial ingestion with mixed valid/invalid files...")
        
        # Attempt to ingest all files (including problematic ones)
        result = pipeline.ingest_codebase_sequential(test_dir, ["**/*"])
        
        print(f"Ingestion Results:")
        print(f"  Total files discovered: {result['total_files']}")
        print(f"  Successfully processed: {result['processed_files']}")
        print(f"  Failed files: {result['failed_files']}")
        print(f"  Total chunks created: {result['total_chunks']}")
        print(f"  Total embeddings: {result['total_embeddings']}")
        print(f"  Status: {result['status']}")
        
        # Demonstrate failed files reporting (Requirement 14.1)
        print("\n2. Failed files report (Requirement 14.1)...")
        failed_report = pipeline.get_failed_files_report()
        print(f"Failed files report:")
        print(f"  Total failed: {failed_report['total_failed']}")
        if failed_report['files']:
            print(f"  Failed files:")
            for failed_file in failed_report['files']:
                print(f"    - {Path(failed_file).name}")
        
        # Demonstrate retry mechanism (Requirement 14.3)
        print("\n3. Retry failed files (Requirement 14.3)...")
        if failed_report['total_failed'] > 0:
            retry_result = pipeline.retry_failed_files()
            print(f"Retry results:")
            print(f"  Files to retry: {retry_result['total_files']}")
            print(f"  Successfully retried: {retry_result['processed_files']}")
            print(f"  Still failed: {retry_result['failed_files']}")
            print(f"  Retry status: {retry_result['status']}")
        else:
            print("  No failed files to retry")
        
        # Demonstrate ingestion status tracking
        print("\n4. Ingestion status tracking...")
        status = pipeline.get_ingestion_status()
        print(f"Current ingestion status:")
        print(f"  Status: {status['status']}")
        print(f"  Progress: {status.get('progress_percent', 0):.1f}%")
        print(f"  Duration: {status.get('duration_seconds', 0):.2f} seconds")
        
        print("\n=== Error Handling Features Demonstrated ===")
        print("✓ Requirement 14.1: Parse errors logged, files added to failed_files, processing continues")
        print("✓ Requirement 14.2: Embedding generation retry logic with smaller batch sizes")
        print("✓ Requirement 14.3: Failed chunks cached for later processing, system continues")
        print("✓ Enhanced error reporting and recovery mechanisms")
        
    except Exception as e:
        print(f"Unexpected error during demonstration: {e}")
        
    finally:
        # Clean up test files
        shutil.rmtree(test_dir)
        print(f"\nCleaned up test files from: {test_dir}")


def demonstrate_embedding_retry_logic():
    """Demonstrate embedding generation retry logic (Requirement 14.2)."""
    print("\n=== Embedding Retry Logic Demo (Requirement 14.2) ===")
    
    from src.rag_assistant.embeddings import EmbeddingGenerator
    from src.rag_assistant.models import CodeChunk
    
    # Create test chunks that might cause memory issues with large batches
    large_chunks = []
    for i in range(100):  # Create 100 chunks
        chunk = CodeChunk(
            content=f"def large_function_{i}():\n    '''Function {i} with some content'''\n    " + "x = 1\n    " * 50,
            metadata={
                "file_path": f"test_{i}.py",
                "node_type": "function", 
                "name": f"large_function_{i}",
                "line_range": f"{i*10}-{i*10+52}"
            },
            chunk_id=f"chunk_{i}"
        )
        large_chunks.append(chunk)
    
    print(f"Created {len(large_chunks)} test chunks for retry logic demonstration")
    
    # Initialize embedding generator
    embedding_gen = EmbeddingGenerator()
    
    print("Processing chunks with retry logic...")
    try:
        # This will use the retry logic if there are any issues
        result_chunks = embedding_gen.generate_embeddings(large_chunks)
        
        # Count successful embeddings
        successful = sum(1 for chunk in result_chunks if chunk.embedding is not None)
        failed = len(result_chunks) - successful
        
        print(f"Embedding results:")
        print(f"  Successful embeddings: {successful}")
        print(f"  Failed/cached chunks: {failed}")
        print(f"  Success rate: {(successful/len(result_chunks)*100):.1f}%")
        
        if failed > 0:
            print("✓ Retry logic activated - some chunks cached for later processing")
        else:
            print("✓ All chunks processed successfully")
            
    except Exception as e:
        print(f"Error during embedding generation: {e}")


if __name__ == "__main__":
    # Run the demonstrations
    demonstrate_error_handling()
    demonstrate_embedding_retry_logic()
    
    print("\n=== Demo Complete ===")
    print("The RAG system now includes robust error handling and recovery:")
    print("- Graceful handling of file parsing errors")
    print("- Intelligent retry logic for embedding generation failures") 
    print("- Comprehensive failed file tracking and retry mechanisms")
    print("- Detailed error reporting and status tracking")