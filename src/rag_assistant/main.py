"""
CLI entry point for the RAG-Enabled Codebase Documentation Assistant.

Commands:
- ingest: Ingest a codebase into the vector database
- query: Query the codebase with natural language
- update: Update the index for specific files
- status: Check ingestion status
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Optional

from .ingestion import IngestionPipeline
from .vector_database import VectorDatabase
from .multi_agent_system import MultiAgentSystem

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def cmd_ingest(args: argparse.Namespace) -> int:
    """Handle ingest command."""
    try:
        root_path = Path(args.root_path).resolve()
        patterns = args.patterns.split(',') if args.patterns else ["**/*.py"]
        db_path = args.db_path or "./chroma_db"
        
        logger.info(f"Ingesting codebase from: {root_path}")
        logger.info(f"File patterns: {patterns}")
        logger.info(f"Database path: {db_path}")
        
        # Initialize components
        vector_db = VectorDatabase(persist_directory=db_path)
        pipeline = IngestionPipeline(vector_db)
        
        # Ingest codebase
        stats = pipeline.ingest_codebase(root_path, patterns)
        
        # Display results
        print("\n" + "="*60)
        print("INGESTION COMPLETE")
        print("="*60)
        print(f"Total files found: {stats.get('total_files', 0)}")
        print(f"Files processed: {stats.get('processed_files', 0)}")
        print(f"Total chunks created: {stats.get('total_chunks', 0)}")
        print(f"Total embeddings generated: {stats.get('total_embeddings', 0)}")
        print(f"Failed files: {stats.get('failed_files', 0)}")
        
        if stats.get('failed_file_list'):
            print("\nFailed files:")
            for file_path in stats['failed_file_list'][:10]:
                print(f"  - {file_path}")
            if len(stats['failed_file_list']) > 10:
                print(f"  ... and {len(stats['failed_file_list']) - 10} more")
        
        print(f"\nDuration: {stats.get('duration', 0):.2f} seconds")
        print(f"Status: {stats.get('status', 'unknown')}")
        print("="*60)
        
        return 0
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        print(f"\nError: {e}", file=sys.stderr)
        return 1


def cmd_query(args: argparse.Namespace) -> int:
    """Handle query command."""
    try:
        query = args.query
        db_path = args.db_path or "./chroma_db"
        model_name = args.model or "codellama"
        
        logger.info(f"Processing query: {query}")
        logger.info(f"Database path: {db_path}")
        logger.info(f"Model: {model_name}")
        
        # Initialize components
        vector_db = VectorDatabase(persist_directory=db_path)
        system = MultiAgentSystem(vector_db, model_name)
        
        # Process query
        print("\nProcessing query...")
        result = system.process_query(query)
        
        # Display results
        print("\n" + "="*60)
        print("QUERY RESULT")
        print("="*60)
        print(f"\nQuery: {query}")
        print(f"\nResponse:\n{result['response']}")
        
        if result.get('sources'):
            print(f"\n\nSources ({len(result['sources'])} chunks):")
            for i, source in enumerate(result['sources'][:5], 1):
                print(f"\n{i}. {source['file_path']}:{source['name']}")
                print(f"   Type: {source['node_type']}")
                print(f"   Lines: {source.get('line_range', 'N/A')}")
        
        if result.get('dependencies'):
            print(f"\n\nDependencies:")
            for module, deps in list(result['dependencies'].items())[:5]:
                print(f"  {module} -> {', '.join(deps)}")
        
        print("\n" + "="*60)
        
        return 0
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        print(f"\nError: {e}", file=sys.stderr)
        return 1


def cmd_update(args: argparse.Namespace) -> int:
    """Handle update command."""
    try:
        file_path = Path(args.file_path).resolve()
        db_path = args.db_path or "./chroma_db"
        
        logger.info(f"Updating file: {file_path}")
        logger.info(f"Database path: {db_path}")
        
        # Initialize components
        vector_db = VectorDatabase(persist_directory=db_path)
        pipeline = IngestionPipeline(vector_db)
        
        # Update file
        stats = pipeline.ingest_file(file_path)
        
        # Display results
        print("\n" + "="*60)
        print("UPDATE COMPLETE")
        print("="*60)
        print(f"File: {file_path}")
        print(f"Chunks created: {stats.get('total_chunks', 0)}")
        print(f"Embeddings generated: {stats.get('total_embeddings', 0)}")
        print(f"Status: {stats.get('status', 'unknown')}")
        print("="*60)
        
        return 0
        
    except Exception as e:
        logger.error(f"Update failed: {e}")
        print(f"\nError: {e}", file=sys.stderr)
        return 1


def cmd_status(args: argparse.Namespace) -> int:
    """Handle status command."""
    try:
        db_path = args.db_path or "./chroma_db"
        
        logger.info(f"Checking status for database: {db_path}")
        
        # Initialize components
        vector_db = VectorDatabase(persist_directory=db_path)
        
        # Get collection info
        info = vector_db.get_collection_info()
        
        # Display results
        print("\n" + "="*60)
        print("DATABASE STATUS")
        print("="*60)
        print(f"Database path: {db_path}")
        print(f"Collection name: {info.get('collection_name', 'code_chunks')}")
        print(f"Total chunks: {info.get('total_chunks', 0)}")
        print(f"Embedding dimension: 384")
        print(f"Encryption enabled: {info.get('encryption_enabled', False)}")
        print("="*60)
        
        return 0
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        print(f"\nError: {e}", file=sys.stderr)
        return 1


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG-Enabled Codebase Documentation Assistant - 100% FREE local processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a Python codebase
  python -m rag_assistant ingest --root-path ./my_project --patterns "**/*.py"
  
  # Query the codebase
  python -m rag_assistant query --query "How does the authentication work?"
  
  # Update a specific file
  python -m rag_assistant update --file-path ./my_project/auth.py
  
  # Check database status
  python -m rag_assistant status
        """
    )
    
    parser.add_argument(
        '--db-path',
        type=str,
        help='Path to vector database (default: ./chroma_db)'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Ingest command
    ingest_parser = subparsers.add_parser(
        'ingest',
        help='Ingest a codebase into the vector database'
    )
    ingest_parser.add_argument(
        '--root-path',
        type=str,
        required=True,
        help='Root path of the codebase to ingest'
    )
    ingest_parser.add_argument(
        '--patterns',
        type=str,
        default='**/*.py',
        help='Comma-separated file patterns (default: **/*.py)'
    )
    
    # Query command
    query_parser = subparsers.add_parser(
        'query',
        help='Query the codebase with natural language'
    )
    query_parser.add_argument(
        '--query',
        type=str,
        required=True,
        help='Natural language query'
    )
    query_parser.add_argument(
        '--model',
        type=str,
        default='codellama',
        help='Ollama model to use (default: codellama)'
    )
    
    # Update command
    update_parser = subparsers.add_parser(
        'update',
        help='Update the index for a specific file'
    )
    update_parser.add_argument(
        '--file-path',
        type=str,
        required=True,
        help='Path to the file to update'
    )
    
    # Status command
    status_parser = subparsers.add_parser(
        'status',
        help='Check database status'
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Execute command
    if args.command == 'ingest':
        sys.exit(cmd_ingest(args))
    elif args.command == 'query':
        sys.exit(cmd_query(args))
    elif args.command == 'update':
        sys.exit(cmd_update(args))
    elif args.command == 'status':
        sys.exit(cmd_status(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
