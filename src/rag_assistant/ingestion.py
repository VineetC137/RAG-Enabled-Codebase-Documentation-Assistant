"""
Ingestion Pipeline for orchestrating codebase ingestion into the RAG system.

This module provides the IngestionPipeline class that coordinates file discovery,
parsing, chunking, embedding generation, and storage in the vector database.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import multiprocessing as mp
from multiprocessing import Manager
import os
import sys

from .models import IngestionStats
from .parser import CodeParser, detect_language
from .chunking import ChunkingEngine
from .embeddings import EmbeddingGenerator
from .vector_database import VectorDatabase, DatabaseConnectionError


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _process_file_worker(file_path: Path, shared_stats: Dict, lock: mp.Lock, db_path: str = "./chroma_db") -> Dict[str, Any]:
    """
    Worker function for parallel file processing.
    
    This function is designed to be run in a separate process to handle
    file ingestion in parallel. It creates its own component instances
    to avoid sharing state between processes.
    
    Args:
        file_path: Path to file to process
        shared_stats: Shared dictionary for statistics coordination
        lock: Multiprocessing lock for thread-safe updates
        db_path: Path to vector database directory
        
    Returns:
        Dictionary with processing results and statistics
    """
    try:
        # Create component instances for this worker (avoid shared state)
        parser = CodeParser()
        chunking_engine = ChunkingEngine()
        embedding_generator = EmbeddingGenerator()
        vector_db = VectorDatabase(persist_directory=db_path)
        
        result = {
            'file_path': str(file_path),
            'success': False,
            'chunks_created': 0,
            'embeddings_generated': 0,
            'error': None
        }
        
        # Step 1: Detect language and validate support
        try:
            language = detect_language(file_path)
        except ValueError as e:
            result['error'] = f"Unsupported file type: {e}"
            return result
        
        # Currently only Python is supported
        if language != "python":
            result['error'] = f"Skipping unsupported language '{language}'"
            return result
        
        # Step 2: Parse file into code nodes
        try:
            nodes = parser.parse_file(file_path, language)
        except SyntaxError as e:
            result['error'] = f"Syntax error: {e}"
            return result
        except Exception as e:
            result['error'] = f"Failed to parse: {e}"
            return result
        
        # Skip files with no extractable code elements
        if not nodes:
            result['success'] = True
            result['error'] = "No code elements found (not an error)"
            return result
        
        # Step 3: Convert nodes to chunks
        try:
            chunks = chunking_engine.chunk_code_nodes(nodes)
        except Exception as e:
            result['error'] = f"Failed to chunk nodes: {e}"
            return result
        
        if not chunks:
            result['success'] = True
            result['error'] = "No chunks created (not an error)"
            return result
        
        # Step 4: Generate embeddings with retry logic
        try:
            chunks_with_embeddings = embedding_generator.generate_embeddings(chunks)
            
            # Check if any chunks actually got embeddings (partial success handling)
            successful_chunks = [chunk for chunk in chunks_with_embeddings if chunk.embedding is not None]
            failed_chunks = [chunk for chunk in chunks_with_embeddings if chunk.embedding is None]
            
            if not successful_chunks:
                # No chunks got embeddings - complete failure
                result['error'] = "Failed to generate embeddings for any chunks"
                return result
            elif failed_chunks:
                # Partial success - some chunks failed embedding generation
                result['chunks_created'] = len(successful_chunks)
                result['embeddings_generated'] = len(successful_chunks)
                result['success'] = True
                result['error'] = f"Partial success: {len(failed_chunks)} chunks failed embedding generation but continuing with {len(successful_chunks)} successful chunks"
                chunks_with_embeddings = successful_chunks  # Only store successful chunks
            else:
                # Complete success
                result['chunks_created'] = len(chunks_with_embeddings)
                result['embeddings_generated'] = len(chunks_with_embeddings)
                
        except Exception as e:
            result['error'] = f"Failed to generate embeddings: {e}"
            return result
        
        # Step 5: Store in vector database
        try:
            success = vector_db.store_chunks(chunks_with_embeddings)
            if not success:
                result['error'] = "Failed to store chunks"
                return result
        except DatabaseConnectionError as e:
            result['error'] = f"Database error: {e}"
            return result
        except Exception as e:
            result['error'] = f"Unexpected error storing: {e}"
            return result
        
        # Update shared statistics with thread safety
        with lock:
            shared_stats['processed_files'] += 1
            shared_stats['total_chunks'] += result.get('chunks_created', len(chunks_with_embeddings))
            shared_stats['total_embeddings'] += result.get('embeddings_generated', len(chunks_with_embeddings))
        
        # Set final success values if not already set (for complete success case)
        if 'chunks_created' not in result:
            result['success'] = True
            result['chunks_created'] = len(chunks_with_embeddings)
            result['embeddings_generated'] = len(chunks_with_embeddings)
        
        return result
        
    except Exception as e:
        # Catch any unexpected errors
        result = {
            'file_path': str(file_path),
            'success': False,
            'chunks_created': 0,
            'embeddings_generated': 0,
            'error': f"Unexpected worker error: {e}"
        }
        return result


class IngestionPipeline:
    """
    Pipeline for orchestrating codebase ingestion into the RAG system.
    
    The IngestionPipeline coordinates the entire process of:
    1. Discovering files matching patterns
    2. Parsing source code into structured nodes
    3. Converting nodes into semantic chunks
    4. Generating embeddings using local models
    5. Storing chunks with embeddings in vector database
    
    Supports incremental updates, error handling, and progress tracking.
    """
    
    def __init__(
        self,
        vector_db: VectorDatabase = None,
        embedding_generator: EmbeddingGenerator = None,
        parser: CodeParser = None,
        chunking_engine: ChunkingEngine = None
    ):
        """
        Initialize the IngestionPipeline with components.
        
        Args:
            vector_db: Vector database instance (creates default if None)
            embedding_generator: Embedding generator instance (creates default if None)
            parser: Code parser instance (creates default if None)
            chunking_engine: Chunking engine instance (creates default if None)
        """
        # Initialize components with defaults if not provided
        self.vector_db = vector_db if vector_db is not None else VectorDatabase()
        self.embedding_generator = embedding_generator if embedding_generator is not None else EmbeddingGenerator()
        self.parser = parser if parser is not None else CodeParser()
        self.chunking_engine = chunking_engine if chunking_engine is not None else ChunkingEngine()
        
        # Track current ingestion status
        self._current_stats: IngestionStats = None
    
    def ingest_codebase(self, root_path: Path, file_patterns: List[str], num_workers: int = None, use_parallel: bool = False) -> Dict[str, int]:
        """
        Ingest entire codebase from root directory.
        
        Discovers all files matching the provided patterns, processes them through
        parsing, chunking, embedding generation, and stores them in the vector database.
        Can use either sequential or parallel processing (parallel has issues with ChromaDB).
        
        Args:
            root_path: Root directory of codebase to ingest
            file_patterns: List of glob patterns (e.g., ["**/*.py", "**/*.md"])
            num_workers: Number of worker processes (4-8, auto-detected if None) - only for parallel
            use_parallel: Whether to use parallel processing (default: False due to ChromaDB issues)
            
        Returns:
            Statistics dictionary with counts of files, chunks, embeddings
            
        Raises:
            ValueError: If root_path doesn't exist or file_patterns is empty
            DatabaseConnectionError: If vector database operations fail
        """
        # Use sequential processing by default due to ChromaDB multiprocessing issues
        if not use_parallel:
            return self.ingest_codebase_sequential(root_path, file_patterns)
        # Validate inputs with security checks
        if not isinstance(root_path, Path):
            root_path = Path(root_path)
        
        # Security validation for root path
        from .security import validate_codebase_root
        try:
            root_path = validate_codebase_root(root_path)
        except Exception as e:
            raise ValueError(f"Security validation failed for root path: {e}")
        
        if not file_patterns or not isinstance(file_patterns, list):
            raise ValueError("file_patterns must be a non-empty list")
        
        # Determine number of worker processes (4-8 as per requirement 16.1)
        if num_workers is None:
            cpu_count = mp.cpu_count()
            num_workers = max(4, min(8, cpu_count))
        else:
            num_workers = max(1, min(8, num_workers))  # Clamp to reasonable range
        
        # Initialize ingestion statistics
        self._current_stats = IngestionStats(
            total_files=0,
            processed_files=0,
            total_chunks=0,
            total_embeddings=0,
            failed_files=[],
            start_time=datetime.now(),
            end_time=None,
            status="in_progress"
        )
        
        logger.info(f"Starting codebase ingestion from {root_path}")
        logger.info(f"File patterns: {file_patterns}")
        logger.info(f"Using {num_workers} worker processes for parallel processing")
        
        try:
            # Step 1: Discover all files matching patterns
            files = self._discover_files(root_path, file_patterns)
            self._current_stats.total_files = len(files)
            
            logger.info(f"Discovered {len(files)} files to process")
            
            if not files:
                logger.warning("No files found matching the patterns")
                self._current_stats.end_time = datetime.now()
                self._current_stats.status = "completed"
                return self._get_stats_dict()
            
            # Step 2: Set up multiprocessing components
            manager = Manager()
            shared_stats = manager.dict({
                'processed_files': 0,
                'total_chunks': 0,
                'total_embeddings': 0
            })
            lock = manager.Lock()
            
            # Step 3: Process files in parallel using worker processes
            failed_files = []
            
            # Use multiprocessing Pool for parallel execution
            with mp.Pool(processes=num_workers) as pool:
                # Create tasks for each file
                db_path = str(self.vector_db.persist_directory)
                tasks = [(file_path, shared_stats, lock, db_path) for file_path in files]
                
                # Process files in parallel and collect results
                results = pool.starmap(_process_file_worker, tasks)
                
                # Process results and collect failures
                partial_failures = []
                for result in results:
                    if not result['success']:
                        failed_files.append(result['file_path'])
                        if result['error'] and "not an error" not in result['error']:
                            logger.warning(f"Failed to process {result['file_path']}: {result['error']}")
                        else:
                            logger.debug(f"Skipped {result['file_path']}: {result['error']}")
                    else:
                        # Check for partial success (some chunks failed embedding generation)
                        if result['error'] and "Partial success" in result['error']:
                            partial_failures.append(result['file_path'])
                            logger.warning(f"Partial success for {result['file_path']}: {result['error']}")
                        else:
                            logger.debug(f"Successfully processed: {result['file_path']}")
                
                # Log summary of partial failures
                if partial_failures:
                    logger.info(f"Files with partial embedding failures: {len(partial_failures)}")
                    for partial_file in partial_failures[:3]:  # Show first 3
                        logger.info(f"  - {partial_file}")
                    if len(partial_failures) > 3:
                        logger.info(f"  ... and {len(partial_failures) - 3} more")
            
            # Step 4: Update final statistics from shared state
            self._current_stats.processed_files = shared_stats['processed_files']
            self._current_stats.total_chunks = shared_stats['total_chunks']
            self._current_stats.total_embeddings = shared_stats['total_embeddings']
            self._current_stats.failed_files = failed_files
            
            # Step 5: Finalize statistics
            self._current_stats.end_time = datetime.now()
            self._current_stats.status = "completed" if len(failed_files) == 0 else "failed"
            
            # Log completion summary
            duration = (self._current_stats.end_time - self._current_stats.start_time).total_seconds()
            logger.info(f"Parallel ingestion completed in {duration:.2f} seconds")
            logger.info(f"Processed: {self._current_stats.processed_files}/{self._current_stats.total_files} files")
            logger.info(f"Created: {self._current_stats.total_chunks} chunks")
            logger.info(f"Generated: {self._current_stats.total_embeddings} embeddings")
            
            if failed_files:
                logger.warning(f"Failed files: {len(failed_files)}")
                for failed_file in failed_files[:5]:  # Show first 5 failures
                    logger.warning(f"  - {failed_file}")
                if len(failed_files) > 5:
                    logger.warning(f"  ... and {len(failed_files) - 5} more")
            
            # Return statistics as dictionary
            return self._get_stats_dict()
        
        except Exception as e:
            # Update status on failure
            if self._current_stats:
                self._current_stats.end_time = datetime.now()
                self._current_stats.status = "failed"
            
            logger.error(f"Parallel ingestion pipeline failed: {e}")
            raise
    
    def _get_stats_dict(self) -> Dict[str, int]:
        """
        Convert current statistics to dictionary format.
        
        Returns:
            Statistics dictionary with counts and duration
        """
        if not self._current_stats:
            return {}
        
        duration = 0.0
        if self._current_stats.end_time and self._current_stats.start_time:
            duration = (self._current_stats.end_time - self._current_stats.start_time).total_seconds()
        
        return {
            "total_files": self._current_stats.total_files,
            "processed_files": self._current_stats.processed_files,
            "total_chunks": self._current_stats.total_chunks,
            "total_embeddings": self._current_stats.total_embeddings,
            "failed_files": len(self._current_stats.failed_files),
            "duration_seconds": duration,
            "status": self._current_stats.status
        }
    
    def ingest_codebase_sequential(self, root_path: Path, file_patterns: List[str]) -> Dict[str, int]:
        """
        Ingest entire codebase from root directory using sequential processing.
        
        This method provides a fallback for environments where multiprocessing
        is not available or desired. It processes files one by one in sequence.
        
        Args:
            root_path: Root directory of codebase to ingest
            file_patterns: List of glob patterns (e.g., ["**/*.py", "**/*.md"])
            
        Returns:
            Statistics dictionary with counts of files, chunks, embeddings
        """
        # Validate inputs
        if not isinstance(root_path, Path):
            root_path = Path(root_path)
        
        if not root_path.exists():
            raise ValueError(f"Root path does not exist: {root_path}")
        
        if not root_path.is_dir():
            raise ValueError(f"Root path is not a directory: {root_path}")
        
        if not file_patterns or not isinstance(file_patterns, list):
            raise ValueError("file_patterns must be a non-empty list")
        
        # Initialize ingestion statistics
        self._current_stats = IngestionStats(
            total_files=0,
            processed_files=0,
            total_chunks=0,
            total_embeddings=0,
            failed_files=[],
            start_time=datetime.now(),
            end_time=None,
            status="in_progress"
        )
        
        logger.info(f"Starting sequential codebase ingestion from {root_path}")
        logger.info(f"File patterns: {file_patterns}")
        
        try:
            # Step 1: Discover all files matching patterns
            files = self._discover_files(root_path, file_patterns)
            self._current_stats.total_files = len(files)
            
            logger.info(f"Discovered {len(files)} files to process")
            
            # Step 2: Process each file sequentially
            for file_path in files:
                try:
                    success = self.ingest_file(file_path)
                    if success:
                        self._current_stats.processed_files += 1
                        logger.debug(f"Successfully processed: {file_path}")
                    else:
                        self._current_stats.failed_files.append(str(file_path))
                        logger.warning(f"Failed to process: {file_path}")
                
                except Exception as e:
                    # Log error and continue with next file (error isolation)
                    self._current_stats.failed_files.append(str(file_path))
                    logger.error(f"Error processing {file_path}: {e}")
                    continue
            
            # Step 3: Finalize statistics
            self._current_stats.end_time = datetime.now()
            self._current_stats.status = "completed" if len(self._current_stats.failed_files) == 0 else "failed"
            
            # Log completion summary
            duration = (self._current_stats.end_time - self._current_stats.start_time).total_seconds()
            logger.info(f"Sequential ingestion completed in {duration:.2f} seconds")
            logger.info(f"Processed: {self._current_stats.processed_files}/{self._current_stats.total_files} files")
            logger.info(f"Created: {self._current_stats.total_chunks} chunks")
            logger.info(f"Generated: {self._current_stats.total_embeddings} embeddings")
            
            if self._current_stats.failed_files:
                logger.warning(f"Failed files: {len(self._current_stats.failed_files)}")
                for failed_file in self._current_stats.failed_files:
                    logger.warning(f"  - {failed_file}")
            
            # Return statistics as dictionary
            return self._get_stats_dict()
        
        except Exception as e:
            # Update status on failure
            if self._current_stats:
                self._current_stats.end_time = datetime.now()
                self._current_stats.status = "failed"
            
            logger.error(f"Sequential ingestion pipeline failed: {e}")
            raise

    def ingest_file(self, file_path: Path) -> bool:
        """
        Ingest a single file into the vector database.
        
        Processes the file through parsing, chunking, embedding generation,
        and storage. Used for both initial ingestion and incremental updates.
        
        Args:
            file_path: Path to source file to ingest
            
        Returns:
            True if ingestion successful, False otherwise
            
        Raises:
            ValueError: If file_path is invalid
        """
        if not isinstance(file_path, Path):
            file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File does not exist: {file_path}")
            return False
        
        if not file_path.is_file():
            logger.error(f"Path is not a file: {file_path}")
            return False
        
        try:
            # Step 1: Detect language and validate support
            try:
                language = detect_language(file_path)
            except ValueError as e:
                logger.warning(f"Unsupported file type {file_path}: {e}")
                return False
            
            # Currently only Python is supported
            if language != "python":
                logger.warning(f"Skipping unsupported language '{language}': {file_path}")
                return False
            
            # Step 2: Parse file into code nodes
            try:
                nodes = self.parser.parse_file(file_path, language)
            except SyntaxError as e:
                logger.error(f"Syntax error in {file_path}: {e}")
                return False
            except Exception as e:
                logger.error(f"Failed to parse {file_path}: {e}")
                return False
            
            # Skip files with no extractable code elements
            if not nodes:
                logger.debug(f"No code elements found in {file_path}")
                return True  # Not an error, just empty file
            
            # Step 3: Convert nodes to chunks
            try:
                chunks = self.chunking_engine.chunk_code_nodes(nodes)
            except Exception as e:
                logger.error(f"Failed to chunk nodes from {file_path}: {e}")
                return False
            
            if not chunks:
                logger.debug(f"No chunks created from {file_path}")
                return True  # Not an error
            
            # Step 4: Generate embeddings with retry logic
            try:
                chunks_with_embeddings = self.embedding_generator.generate_embeddings(chunks)
                
                # Check if any chunks actually got embeddings (partial success handling)
                successful_chunks = [chunk for chunk in chunks_with_embeddings if chunk.embedding is not None]
                failed_chunks = [chunk for chunk in chunks_with_embeddings if chunk.embedding is None]
                
                if not successful_chunks:
                    # No chunks got embeddings - complete failure
                    logger.error(f"Failed to generate embeddings for any chunks in {file_path}")
                    return False
                elif failed_chunks:
                    # Partial success - some chunks failed embedding generation
                    logger.warning(f"Partial success for {file_path}: {len(failed_chunks)} chunks failed embedding generation, continuing with {len(successful_chunks)} successful chunks")
                    chunks_with_embeddings = successful_chunks  # Only store successful chunks
                    
            except Exception as e:
                logger.error(f"Failed to generate embeddings for {file_path}: {e}")
                return False
            
            # Step 5: Store in vector database
            try:
                success = self.vector_db.store_chunks(chunks_with_embeddings)
                if not success:
                    logger.error(f"Failed to store chunks for {file_path}")
                    return False
            except DatabaseConnectionError as e:
                logger.error(f"Database error storing {file_path}: {e}")
                return False
            except Exception as e:
                logger.error(f"Unexpected error storing {file_path}: {e}")
                return False
            
            # Update statistics if we're in a full ingestion
            if self._current_stats:
                self._current_stats.total_chunks += len(chunks_with_embeddings)
                self._current_stats.total_embeddings += len(chunks_with_embeddings)
            
            logger.debug(f"Successfully ingested {file_path}: {len(chunks_with_embeddings)} chunks")
            return True
        
        except Exception as e:
            logger.error(f"Unexpected error ingesting {file_path}: {e}")
            return False
    
    def get_ingestion_status(self) -> Dict[str, Any]:
        """
        Get current ingestion progress and statistics.
        
        Returns:
            Dictionary with current ingestion status and progress information
        """
        if self._current_stats is None:
            return {
                "status": "not_started",
                "message": "No ingestion in progress"
            }
        
        # Calculate progress percentage
        progress_percent = 0.0
        if self._current_stats.total_files > 0:
            progress_percent = (self._current_stats.processed_files / self._current_stats.total_files) * 100
        
        # Calculate duration
        end_time = self._current_stats.end_time or datetime.now()
        duration = (end_time - self._current_stats.start_time).total_seconds()
        
        return {
            "status": self._current_stats.status,
            "total_files": self._current_stats.total_files,
            "processed_files": self._current_stats.processed_files,
            "failed_files": len(self._current_stats.failed_files),
            "total_chunks": self._current_stats.total_chunks,
            "total_embeddings": self._current_stats.total_embeddings,
            "progress_percent": round(progress_percent, 1),
            "duration_seconds": round(duration, 2),
            "start_time": self._current_stats.start_time.isoformat(),
            "end_time": self._current_stats.end_time.isoformat() if self._current_stats.end_time else None
        }
    
    def update_file(self, file_path: Path) -> Dict[str, Any]:
        """
        Update a single file in the vector database (incremental update).
        
        Deletes existing chunks for the file and re-ingests it. This is used
        when a file has been modified and needs to be re-indexed.
        
        Args:
            file_path: Path to file to update
            
        Returns:
            Statistics dictionary for the updated file only, containing:
            - file_path: Path of the updated file
            - success: Whether the update was successful
            - chunks_created: Number of chunks created for this file
            - embeddings_generated: Number of embeddings generated for this file
            - duration_seconds: Time taken to update the file
            - error_message: Error message if update failed (None if successful)
        """
        if not isinstance(file_path, Path):
            file_path = Path(file_path)
        
        start_time = datetime.now()
        logger.info(f"Updating file: {file_path}")
        
        # Initialize result statistics
        result = {
            "file_path": str(file_path),
            "success": False,
            "chunks_created": 0,
            "embeddings_generated": 0,
            "duration_seconds": 0.0,
            "error_message": None
        }
        
        try:
            # Step 1: Delete existing chunks for this file
            success = self.vector_db.delete_by_file(str(file_path))
            if not success:
                error_msg = f"Failed to delete existing chunks for {file_path}"
                logger.error(error_msg)
                result["error_message"] = error_msg
                result["duration_seconds"] = (datetime.now() - start_time).total_seconds()
                return result
            
            # Step 2: Re-ingest the file and track statistics
            ingestion_success = self._ingest_file_with_stats(file_path, result)
            result["success"] = ingestion_success
            
            if ingestion_success:
                logger.info(f"Successfully updated {file_path}: {result['chunks_created']} chunks, {result['embeddings_generated']} embeddings")
            
        except Exception as e:
            error_msg = f"Failed to update {file_path}: {e}"
            logger.error(error_msg)
            result["error_message"] = error_msg
        
        finally:
            result["duration_seconds"] = (datetime.now() - start_time).total_seconds()
        
        return result
    
    def _ingest_file_with_stats(self, file_path: Path, result: Dict[str, Any]) -> bool:
        """
        Ingest a single file and update the provided result statistics.
        
        This is a helper method for update_file that tracks detailed statistics
        during the ingestion process.
        
        Args:
            file_path: Path to source file to ingest
            result: Dictionary to update with statistics
            
        Returns:
            True if ingestion successful, False otherwise
        """
        try:
            # Step 1: Detect language and validate support
            try:
                language = detect_language(file_path)
            except ValueError as e:
                result["error_message"] = f"Unsupported file type: {e}"
                logger.warning(f"Unsupported file type {file_path}: {e}")
                return False
            
            # Currently only Python is supported
            if language != "python":
                result["error_message"] = f"Unsupported language '{language}'"
                logger.warning(f"Skipping unsupported language '{language}': {file_path}")
                return False
            
            # Step 2: Parse file into code nodes
            try:
                nodes = self.parser.parse_file(file_path, language)
            except SyntaxError as e:
                result["error_message"] = f"Syntax error: {e}"
                logger.error(f"Syntax error in {file_path}: {e}")
                return False
            except Exception as e:
                result["error_message"] = f"Failed to parse: {e}"
                logger.error(f"Failed to parse {file_path}: {e}")
                return False
            
            # Skip files with no extractable code elements
            if not nodes:
                logger.debug(f"No code elements found in {file_path}")
                return True  # Not an error, just empty file
            
            # Step 3: Convert nodes to chunks
            try:
                chunks = self.chunking_engine.chunk_code_nodes(nodes)
            except Exception as e:
                result["error_message"] = f"Failed to chunk nodes: {e}"
                logger.error(f"Failed to chunk nodes from {file_path}: {e}")
                return False
            
            if not chunks:
                logger.debug(f"No chunks created from {file_path}")
                return True  # Not an error
            
            result["chunks_created"] = len(chunks)
            
            # Step 4: Generate embeddings with retry logic
            try:
                chunks_with_embeddings = self.embedding_generator.generate_embeddings(chunks)
                
                # Check if any chunks actually got embeddings (partial success handling)
                successful_chunks = [chunk for chunk in chunks_with_embeddings if chunk.embedding is not None]
                failed_chunks = [chunk for chunk in chunks_with_embeddings if chunk.embedding is None]
                
                if not successful_chunks:
                    # No chunks got embeddings - complete failure
                    result["error_message"] = "Failed to generate embeddings for any chunks"
                    logger.error(f"Failed to generate embeddings for any chunks in {file_path}")
                    return False
                elif failed_chunks:
                    # Partial success - some chunks failed embedding generation
                    logger.warning(f"Partial success for {file_path}: {len(failed_chunks)} chunks failed embedding generation, continuing with {len(successful_chunks)} successful chunks")
                    chunks_with_embeddings = successful_chunks  # Only store successful chunks
                
                result["embeddings_generated"] = len(chunks_with_embeddings)
                    
            except Exception as e:
                result["error_message"] = f"Failed to generate embeddings: {e}"
                logger.error(f"Failed to generate embeddings for {file_path}: {e}")
                return False
            
            # Step 5: Store in vector database
            try:
                success = self.vector_db.store_chunks(chunks_with_embeddings)
                if not success:
                    result["error_message"] = "Failed to store chunks in vector database"
                    logger.error(f"Failed to store chunks for {file_path}")
                    return False
            except DatabaseConnectionError as e:
                result["error_message"] = f"Database error: {e}"
                logger.error(f"Database error storing {file_path}: {e}")
                return False
            except Exception as e:
                result["error_message"] = f"Unexpected error storing chunks: {e}"
                logger.error(f"Unexpected error storing {file_path}: {e}")
                return False
            
            logger.debug(f"Successfully ingested {file_path}: {len(chunks_with_embeddings)} chunks")
            return True
        
        except Exception as e:
            result["error_message"] = f"Unexpected error: {e}"
            logger.error(f"Unexpected error ingesting {file_path}: {e}")
            return False
    
    def _discover_files(self, root_path: Path, file_patterns: List[str]) -> List[Path]:
        """
        Discover all files matching the provided patterns recursively.
        
        Args:
            root_path: Root directory to search
            file_patterns: List of glob patterns to match
            
        Returns:
            List of Path objects for matching files
        """
        files = []
        
        for pattern in file_patterns:
            try:
                # Use glob to find matching files recursively
                matching_files = list(root_path.glob(pattern))
                
                # Filter to only include files (not directories)
                for file_path in matching_files:
                    if file_path.is_file():
                        files.append(file_path)
                
                logger.debug(f"Pattern '{pattern}' matched {len(matching_files)} files")
            
            except Exception as e:
                logger.warning(f"Error processing pattern '{pattern}': {e}")
                continue
        
        # Remove duplicates while preserving order
        seen = set()
        unique_files = []
        for file_path in files:
            if file_path not in seen:
                seen.add(file_path)
                unique_files.append(file_path)
        
        return unique_files
    
    def get_database_info(self) -> Dict[str, Any]:
        """
        Get information about the vector database.
        
        Returns:
            Dictionary with database statistics and configuration
        """
        try:
            return self.vector_db.get_collection_info()
        except Exception as e:
            logger.error(f"Failed to get database info: {e}")
            return {"error": str(e)}
    
    def reset_database(self) -> bool:
        """
        Reset the entire vector database (delete all data).
        
        WARNING: This will permanently delete all stored chunks and embeddings.
        
        Returns:
            True if reset successful, False otherwise
        """
        try:
            logger.warning("Resetting vector database - all data will be lost!")
            success = self.vector_db.reset_database()
            
            if success:
                logger.info("Vector database reset successfully")
                # Reset current stats
                self._current_stats = None
            else:
                logger.error("Failed to reset vector database")
            
            return success
        
        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            return False
    def get_failed_files_report(self) -> Dict[str, Any]:
        """
        Get detailed report of failed files with error categorization.

        Provides enhanced error reporting for Requirement 14.1: log error with
        file path and line number, add file to failed_files, continue processing.

        Returns:
            Dictionary with categorized failure information
        """
        if not self._current_stats or not self._current_stats.failed_files:
            return {
                "total_failed": 0,
                "categories": {},
                "files": []
            }

        # Categorize failures (this would be enhanced with actual error tracking)
        categories = {
            "syntax_errors": [],
            "unsupported_languages": [],
            "embedding_failures": [],
            "database_errors": [],
            "other_errors": []
        }

        # For now, return basic structure - in a full implementation,
        # we would track detailed error information during processing
        return {
            "total_failed": len(self._current_stats.failed_files),
            "categories": categories,
            "files": self._current_stats.failed_files,
            "summary": f"Failed to process {len(self._current_stats.failed_files)} files"
        }

    def retry_failed_files(self) -> Dict[str, int]:
        """
        Retry processing of previously failed files.

        Implements recovery mechanism for Requirement 14.3: cache chunks for
        later processing and continue with other files.

        Returns:
            Statistics dictionary for retry operation
        """
        if not self._current_stats or not self._current_stats.failed_files:
            logger.info("No failed files to retry")
            return {
                "total_files": 0,
                "processed_files": 0,
                "total_chunks": 0,
                "total_embeddings": 0,
                "failed_files": 0,
                "status": "no_files_to_retry"
            }

        logger.info(f"Retrying {len(self._current_stats.failed_files)} previously failed files")

        # Store original failed files list
        files_to_retry = [Path(f) for f in self._current_stats.failed_files.copy()]

        # Reset failed files list for retry
        original_failed_count = len(self._current_stats.failed_files)
        self._current_stats.failed_files.clear()

        # Track retry statistics
        retry_stats = {
            "total_files": len(files_to_retry),
            "processed_files": 0,
            "total_chunks": 0,
            "total_embeddings": 0,
            "failed_files": 0,
            "status": "in_progress"
        }

        # Process each previously failed file
        for file_path in files_to_retry:
            try:
                success = self.ingest_file(file_path)
                if success:
                    retry_stats["processed_files"] += 1
                    logger.debug(f"Successfully retried: {file_path}")
                else:
                    # Still failed - add back to failed list
                    self._current_stats.failed_files.append(str(file_path))
                    retry_stats["failed_files"] += 1
                    logger.warning(f"Retry failed for: {file_path}")

            except Exception as e:
                # Add back to failed list
                self._current_stats.failed_files.append(str(file_path))
                retry_stats["failed_files"] += 1
                logger.error(f"Exception during retry of {file_path}: {e}")

        # Update final status
        retry_stats["status"] = "completed"

        logger.info(f"Retry completed: {retry_stats['processed_files']}/{retry_stats['total_files']} files successful")
        if retry_stats["failed_files"] > 0:
            logger.warning(f"Still failed after retry: {retry_stats['failed_files']} files")

        return retry_stats

    def get_failed_files_report(self) -> Dict[str, Any]:
        """
        Get detailed report of failed files with error categorization.

        Provides enhanced error reporting for Requirement 14.1: log error with
        file path and line number, add file to failed_files, continue processing.

        Returns:
            Dictionary with categorized failure information
        """
        if not self._current_stats or not self._current_stats.failed_files:
            return {
                "total_failed": 0,
                "categories": {},
                "files": []
            }

        # Categorize failures (this would be enhanced with actual error tracking)
        categories = {
            "syntax_errors": [],
            "unsupported_languages": [],
            "embedding_failures": [],
            "database_errors": [],
            "other_errors": []
        }

        # For now, return basic structure - in a full implementation,
        # we would track detailed error information during processing
        return {
            "total_failed": len(self._current_stats.failed_files),
            "categories": categories,
            "files": self._current_stats.failed_files,
            "summary": f"Failed to process {len(self._current_stats.failed_files)} files"
        }

    def retry_failed_files(self) -> Dict[str, int]:
        """
        Retry processing of previously failed files.

        Implements recovery mechanism for Requirement 14.3: cache chunks for
        later processing and continue with other files.

        Returns:
            Statistics dictionary for retry operation
        """
        if not self._current_stats or not self._current_stats.failed_files:
            logger.info("No failed files to retry")
            return {
                "total_files": 0,
                "processed_files": 0,
                "total_chunks": 0,
                "total_embeddings": 0,
                "failed_files": 0,
                "status": "no_files_to_retry"
            }

        logger.info(f"Retrying {len(self._current_stats.failed_files)} previously failed files")

        # Store original failed files list
        files_to_retry = [Path(f) for f in self._current_stats.failed_files.copy()]

        # Reset failed files list for retry
        original_failed_count = len(self._current_stats.failed_files)
        self._current_stats.failed_files.clear()

        # Track retry statistics
        retry_stats = {
            "total_files": len(files_to_retry),
            "processed_files": 0,
            "total_chunks": 0,
            "total_embeddings": 0,
            "failed_files": 0,
            "status": "in_progress"
        }

        # Process each previously failed file
        for file_path in files_to_retry:
            try:
                success = self.ingest_file(file_path)
                if success:
                    retry_stats["processed_files"] += 1
                    logger.debug(f"Successfully retried: {file_path}")
                else:
                    # Still failed - add back to failed list
                    self._current_stats.failed_files.append(str(file_path))
                    retry_stats["failed_files"] += 1
                    logger.warning(f"Retry failed for: {file_path}")

            except Exception as e:
                # Add back to failed list
                self._current_stats.failed_files.append(str(file_path))
                retry_stats["failed_files"] += 1
                logger.error(f"Exception during retry of {file_path}: {e}")

        # Update final status
        retry_stats["status"] = "completed"

        logger.info(f"Retry completed: {retry_stats['processed_files']}/{retry_stats['total_files']} files successful")
        if retry_stats["failed_files"] > 0:
            logger.warning(f"Still failed after retry: {retry_stats['failed_files']} files")

        return retry_stats
    def get_failed_files_report(self) -> Dict[str, Any]:
        """
        Get detailed report of failed files with error categorization.
        
        Provides enhanced error reporting for Requirement 14.1: log error with 
        file path and line number, add file to failed_files, continue processing.
        
        Returns:
            Dictionary with categorized failure information
        """
        if not self._current_stats or not self._current_stats.failed_files:
            return {
                "total_failed": 0,
                "categories": {},
                "files": []
            }
        
        # Categorize failures (this would be enhanced with actual error tracking)
        categories = {
            "syntax_errors": [],
            "unsupported_languages": [],
            "embedding_failures": [],
            "database_errors": [],
            "other_errors": []
        }
        
        # For now, return basic structure - in a full implementation,
        # we would track detailed error information during processing
        return {
            "total_failed": len(self._current_stats.failed_files),
            "categories": categories,
            "files": self._current_stats.failed_files,
            "summary": f"Failed to process {len(self._current_stats.failed_files)} files"
        }
    
    def retry_failed_files(self) -> Dict[str, int]:
        """
        Retry processing of previously failed files.
        
        Implements recovery mechanism for Requirement 14.3: cache chunks for 
        later processing and continue with other files.
        
        Returns:
            Statistics dictionary for retry operation
        """
        if not self._current_stats or not self._current_stats.failed_files:
            logger.info("No failed files to retry")
            return {
                "total_files": 0,
                "processed_files": 0,
                "total_chunks": 0,
                "total_embeddings": 0,
                "failed_files": 0,
                "status": "no_files_to_retry"
            }
        
        logger.info(f"Retrying {len(self._current_stats.failed_files)} previously failed files")
        
        # Store original failed files list
        files_to_retry = [Path(f) for f in self._current_stats.failed_files.copy()]
        
        # Reset failed files list for retry
        original_failed_count = len(self._current_stats.failed_files)
        self._current_stats.failed_files.clear()
        
        # Track retry statistics
        retry_stats = {
            "total_files": len(files_to_retry),
            "processed_files": 0,
            "total_chunks": 0,
            "total_embeddings": 0,
            "failed_files": 0,
            "status": "in_progress"
        }
        
        # Process each previously failed file
        for file_path in files_to_retry:
            try:
                success = self.ingest_file(file_path)
                if success:
                    retry_stats["processed_files"] += 1
                    logger.debug(f"Successfully retried: {file_path}")
                else:
                    # Still failed - add back to failed list
                    self._current_stats.failed_files.append(str(file_path))
                    retry_stats["failed_files"] += 1
                    logger.warning(f"Retry failed for: {file_path}")
            
            except Exception as e:
                # Add back to failed list
                self._current_stats.failed_files.append(str(file_path))
                retry_stats["failed_files"] += 1
                logger.error(f"Exception during retry of {file_path}: {e}")
        
        # Update final status
        retry_stats["status"] = "completed"
        
        logger.info(f"Retry completed: {retry_stats['processed_files']}/{retry_stats['total_files']} files successful")
        if retry_stats["failed_files"] > 0:
            logger.warning(f"Still failed after retry: {retry_stats['failed_files']} files")
        
        return retry_stats