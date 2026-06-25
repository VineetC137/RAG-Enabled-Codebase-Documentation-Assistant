#!/usr/bin/env python3
"""
Example demonstrating parallel processing for codebase ingestion.

This example shows how to use the IngestionPipeline with parallel processing
to efficiently ingest large codebases using multiple worker processes.
"""

import time
from pathlib import Path
from src.rag_assistant.ingestion import IngestionPipeline


def main():
    """Demonstrate parallel vs sequential ingestion performance."""
    
    # Initialize the ingestion pipeline
    pipeline = IngestionPipeline()
    
    # Define the codebase to ingest (use current project as example)
    root_path = Path("src")
    file_patterns = ["**/*.py"]
    
    print("RAG Assistant - Parallel Processing Demo")
    print("=" * 50)
    print(f"Ingesting codebase from: {root_path}")
    print(f"File patterns: {file_patterns}")
    print()
    
    # Test 1: Parallel processing (default - uses 4-8 workers)
    print("🚀 Testing parallel processing (auto-detected workers)...")
    start_time = time.time()
    
    try:
        parallel_stats = pipeline.ingest_codebase(root_path, file_patterns)
        parallel_duration = time.time() - start_time
        
        print(f"✅ Parallel ingestion completed!")
        print(f"   Duration: {parallel_duration:.2f} seconds")
        print(f"   Files processed: {parallel_stats['processed_files']}/{parallel_stats['total_files']}")
        print(f"   Chunks created: {parallel_stats['total_chunks']}")
        print(f"   Embeddings generated: {parallel_stats['total_embeddings']}")
        print(f"   Status: {parallel_stats['status']}")
        
        if parallel_stats['failed_files'] > 0:
            print(f"   Failed files: {parallel_stats['failed_files']}")
        
    except Exception as e:
        print(f"❌ Parallel ingestion failed: {e}")
        return
    
    print()
    
    # Reset database for fair comparison
    print("🔄 Resetting database for sequential test...")
    pipeline.reset_database()
    print()
    
    # Test 2: Sequential processing (for comparison)
    print("🐌 Testing sequential processing...")
    start_time = time.time()
    
    try:
        sequential_stats = pipeline.ingest_codebase_sequential(root_path, file_patterns)
        sequential_duration = time.time() - start_time
        
        print(f"✅ Sequential ingestion completed!")
        print(f"   Duration: {sequential_duration:.2f} seconds")
        print(f"   Files processed: {sequential_stats['processed_files']}/{sequential_stats['total_files']}")
        print(f"   Chunks created: {sequential_stats['total_chunks']}")
        print(f"   Embeddings generated: {sequential_stats['total_embeddings']}")
        print(f"   Status: {sequential_stats['status']}")
        
        if sequential_stats['failed_files'] > 0:
            print(f"   Failed files: {sequential_stats['failed_files']}")
        
    except Exception as e:
        print(f"❌ Sequential ingestion failed: {e}")
        return
    
    print()
    
    # Performance comparison
    print("📊 Performance Comparison")
    print("-" * 30)
    
    if parallel_duration > 0 and sequential_duration > 0:
        speedup = sequential_duration / parallel_duration
        print(f"Parallel time:   {parallel_duration:.2f}s")
        print(f"Sequential time: {sequential_duration:.2f}s")
        print(f"Speedup:         {speedup:.2f}x")
        
        if speedup > 1.0:
            print(f"🎉 Parallel processing is {speedup:.1f}x faster!")
        else:
            print("ℹ️  Sequential processing was faster (small dataset or overhead)")
    
    print()
    
    # Test 3: Custom worker count
    print("⚙️  Testing with custom worker count (2 workers)...")
    pipeline.reset_database()
    
    start_time = time.time()
    custom_stats = pipeline.ingest_codebase(root_path, file_patterns, num_workers=2)
    custom_duration = time.time() - start_time
    
    print(f"✅ Custom worker ingestion completed!")
    print(f"   Duration: {custom_duration:.2f} seconds")
    print(f"   Files processed: {custom_stats['processed_files']}/{custom_stats['total_files']}")
    print()
    
    # Database info
    print("💾 Final Database Information")
    print("-" * 30)
    db_info = pipeline.get_database_info()
    
    if 'error' not in db_info:
        print(f"Total documents: {db_info.get('count', 'Unknown')}")
        print(f"Collection name: {db_info.get('name', 'Unknown')}")
    else:
        print(f"Database info error: {db_info['error']}")
    
    print()
    print("🎯 Demo completed! The parallel processing implementation successfully")
    print("   coordinates multiple worker processes to ingest files efficiently.")
    print("   Each worker handles parsing, chunking, embedding, and storage")
    print("   while maintaining thread-safe statistics coordination.")


if __name__ == "__main__":
    main()