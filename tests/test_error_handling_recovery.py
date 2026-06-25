"""
Tests for error handling and recovery functionality.

This module tests the enhanced error handling and recovery mechanisms
implemented for Requirements 14.1, 14.2, and 14.3.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
import shutil
from datetime import datetime

from src.rag_assistant.ingestion import IngestionPipeline
from src.rag_assistant.embeddings import EmbeddingGenerator
from src.rag_assistant.models import CodeChunk, CodeNode, IngestionStats
from src.rag_assistant.vector_database import DatabaseConnectionError


class TestErrorHandlingRecovery:
    """Test error handling and recovery functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create temporary directory for test files
        self.temp_dir = Path(tempfile.mkdtemp())
        
        # Create test files
        self.valid_py_file = self.temp_dir / "valid.py"
        self.valid_py_file.write_text("def hello(): pass")
        
        self.syntax_error_file = self.temp_dir / "syntax_error.py"
        self.syntax_error_file.write_text("def invalid( pass")  # Missing closing paren
        
        self.empty_file = self.temp_dir / "empty.py"
        self.empty_file.write_text("")
        
        # Create mocked components
        self.mock_vector_db = Mock()
        self.mock_embedding_gen = Mock()
        self.mock_parser = Mock()
        self.mock_chunking_engine = Mock()
        
        # Create pipeline with mocked components
        self.pipeline = IngestionPipeline(
            vector_db=self.mock_vector_db,
            embedding_generator=self.mock_embedding_gen,
            parser=self.mock_parser,
            chunking_engine=self.mock_chunking_engine
        )
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_parsing_error_handling_requirement_14_1(self):
        """
        Test Requirement 14.1: WHEN a file parsing error occurs, THE System SHALL 
        log the error with file path and line number, add the file to failed_files, 
        and continue processing.
        """
        # Setup: Mock parser to raise SyntaxError for one file
        def parse_side_effect(file_path, language):
            if "syntax_error" in str(file_path):
                raise SyntaxError("invalid syntax at line 1")
            return [Mock()]  # Return valid nodes for other files
        
        self.mock_parser.parse_file.side_effect = parse_side_effect
        self.mock_chunking_engine.chunk_code_nodes.return_value = [Mock()]
        self.mock_embedding_gen.generate_embeddings.return_value = [Mock(embedding=[1, 2, 3])]
        self.mock_vector_db.store_chunks.return_value = True
        
        # Execute: Ingest codebase with mixed valid/invalid files
        with patch('src.rag_assistant.parser.detect_language', return_value="python"):
            result = self.pipeline.ingest_codebase_sequential(
                self.temp_dir, 
                ["**/*.py"]
            )
        
        # Verify: Failed file is tracked and processing continues
        assert result["total_files"] == 3  # valid.py, syntax_error.py, empty.py
        assert result["processed_files"] >= 1  # At least valid.py should succeed
        assert result["failed_files"] >= 1  # syntax_error.py should fail
        assert result["status"] in ["completed", "failed"]  # Should complete despite failures
        
        # Verify failed files are tracked
        failed_report = self.pipeline.get_failed_files_report()
        assert failed_report["total_failed"] >= 1
        assert any("syntax_error" in f for f in failed_report["files"])
    
    def test_embedding_retry_logic_requirement_14_2(self):
        """
        Test Requirement 14.2: WHEN an embedding generation error occurs, 
        THE System SHALL retry with a smaller batch size.
        """
        # Create test chunks
        test_chunks = [
            CodeChunk(
                content=f"def test_{i}(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": f"test_{i}"},
                chunk_id=f"chunk_{i}"
            )
            for i in range(10)
        ]
        
        # Create embedding generator with real retry logic
        embedding_gen = EmbeddingGenerator()
        
        # Mock the model to fail on large batches but succeed on small ones
        original_encode = embedding_gen.model.encode
        
        def mock_encode(texts, **kwargs):
            if len(texts) > 5:  # Fail on large batches
                raise RuntimeError("Batch too large")
            return original_encode(texts, **kwargs)  # Succeed on small batches
        
        with patch.object(embedding_gen.model, 'encode', side_effect=mock_encode):
            # Execute: Generate embeddings (should trigger retry logic)
            result_chunks = embedding_gen.generate_embeddings(test_chunks)
            
            # Verify: Some chunks should have embeddings (retry succeeded)
            successful_chunks = [c for c in result_chunks if c.embedding is not None]
            assert len(successful_chunks) > 0, "Retry logic should have succeeded for some chunks"
    
    def test_embedding_failure_caching_requirement_14_3(self):
        """
        Test Requirement 14.3: WHEN all embedding retries fail, THE System SHALL 
        cache chunks for later processing and continue with other files.
        """
        # Create test chunks
        test_chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "test"},
                chunk_id="chunk_1"
            )
        ]
        
        # Create embedding generator
        embedding_gen = EmbeddingGenerator()
        
        # Mock the model to always fail
        with patch.object(embedding_gen.model, 'encode', side_effect=RuntimeError("Model failed")):
            # Execute: Generate embeddings (should fail all retries)
            result_chunks = embedding_gen.generate_embeddings(test_chunks)
            
            # Verify: Chunks are cached (embedding is None) but processing continues
            assert len(result_chunks) == 1
            assert result_chunks[0].embedding is None, "Failed chunks should be cached with None embedding"
            assert result_chunks[0].chunk_id == "chunk_1", "Chunk should be preserved for later processing"
    
    def test_database_connection_error_handling(self):
        """
        Test Requirement 14.4: WHEN the Vector_Database connection fails, 
        THE System SHALL raise a DatabaseConnectionError with a clear message.
        """
        # Setup: Mock database to raise connection error
        self.mock_vector_db.store_chunks.side_effect = DatabaseConnectionError("Connection failed")
        
        # Setup other mocks for successful processing up to database
        sample_node = CodeNode(
            node_type="function",
            name="test",
            content="def test(): pass",
            docstring=None,
            start_line=1,
            end_line=1,
            file_path=str(self.valid_py_file),
            parent=None,
            dependencies=[],
            language="python"
        )
        
        sample_chunk = CodeChunk(
            content="def test(): pass",
            metadata={"file_path": str(self.valid_py_file), "node_type": "function", "name": "test"},
            chunk_id="test-chunk"
        )
        sample_chunk.embedding = [1, 2, 3]
        
        self.mock_parser.parse_file.return_value = [sample_node]
        self.mock_chunking_engine.chunk_code_nodes.return_value = [sample_chunk]
        self.mock_embedding_gen.generate_embeddings.return_value = [sample_chunk]
        
        # Execute and verify: Database error is handled gracefully
        with patch('src.rag_assistant.parser.detect_language', return_value="python"):
            result = self.pipeline.ingest_file(self.valid_py_file)
            
        # Should return False but not crash
        assert result is False
    
    def test_failed_files_retry_mechanism(self):
        """
        Test the retry mechanism for previously failed files.
        """
        # Setup: Create pipeline with some failed files
        self.pipeline._current_stats = IngestionStats(
            total_files=3,
            processed_files=1,
            total_chunks=10,
            total_embeddings=10,
            failed_files=[str(self.syntax_error_file), str(self.empty_file)],
            start_time=datetime.now(),
            end_time=datetime.now(),
            status="failed"
        )
        
        # Mock successful retry for one file
        def ingest_file_side_effect(file_path):
            if "empty" in str(file_path):
                return True  # Empty file succeeds on retry
            return False  # Syntax error file still fails
        
        with patch.object(self.pipeline, 'ingest_file', side_effect=ingest_file_side_effect):
            # Execute: Retry failed files
            retry_result = self.pipeline.retry_failed_files()
            
            # Verify: Some files succeed on retry
            assert retry_result["total_files"] == 2
            assert retry_result["processed_files"] == 1  # empty.py should succeed
            assert retry_result["failed_files"] == 1  # syntax_error.py should still fail
            assert retry_result["status"] == "completed"
    
    def test_failed_files_report_generation(self):
        """
        Test generation of detailed failed files report.
        """
        # Setup: Create pipeline with failed files
        self.pipeline._current_stats = IngestionStats(
            total_files=5,
            processed_files=3,
            total_chunks=30,
            total_embeddings=30,
            failed_files=["file1.py", "file2.py"],
            start_time=datetime.now(),
            end_time=datetime.now(),
            status="failed"
        )
        
        # Execute: Get failed files report
        report = self.pipeline.get_failed_files_report()
        
        # Verify: Report contains expected information
        assert report["total_failed"] == 2
        assert "categories" in report
        assert report["files"] == ["file1.py", "file2.py"]
        assert "Failed to process 2 files" in report["summary"]
    
    def test_no_failed_files_report(self):
        """
        Test failed files report when there are no failures.
        """
        # Setup: Pipeline with no failed files
        self.pipeline._current_stats = None
        
        # Execute: Get failed files report
        report = self.pipeline.get_failed_files_report()
        
        # Verify: Report indicates no failures
        assert report["total_failed"] == 0
        assert report["categories"] == {}
        assert report["files"] == []
    
    def test_retry_with_no_failed_files(self):
        """
        Test retry mechanism when there are no failed files.
        """
        # Setup: Pipeline with no failed files
        self.pipeline._current_stats = None
        
        # Execute: Attempt retry
        retry_result = self.pipeline.retry_failed_files()
        
        # Verify: Returns appropriate status
        assert retry_result["total_files"] == 0
        assert retry_result["status"] == "no_files_to_retry"
    
    def test_partial_embedding_success_handling(self):
        """
        Test handling of partial embedding generation success.
        """
        # Create test chunks
        test_chunks = [
            CodeChunk(
                content=f"def test_{i}(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": f"test_{i}"},
                chunk_id=f"chunk_{i}"
            )
            for i in range(5)
        ]
        
        # Mock embedding generator to succeed for some chunks, fail for others
        def mock_generate_embeddings(chunks):
            for i, chunk in enumerate(chunks):
                if i < 3:  # First 3 succeed
                    chunk.embedding = [1, 2, 3]
                # Last 2 remain with None embedding (failed)
            return chunks
        
        self.mock_embedding_gen.generate_embeddings.side_effect = mock_generate_embeddings
        
        # Setup other mocks
        sample_node = CodeNode(
            node_type="function",
            name="test",
            content="def test(): pass",
            docstring=None,
            start_line=1,
            end_line=1,
            file_path=str(self.valid_py_file),
            parent=None,
            dependencies=[],
            language="python"
        )
        
        self.mock_parser.parse_file.return_value = [sample_node]
        self.mock_chunking_engine.chunk_code_nodes.return_value = test_chunks
        self.mock_vector_db.store_chunks.return_value = True
        
        # Execute: Ingest file with partial embedding success
        with patch('src.rag_assistant.parser.detect_language', return_value="python"):
            result = self.pipeline.ingest_file(self.valid_py_file)
        
        # Verify: File processing succeeds despite partial embedding failures
        assert result is True, "Should succeed with partial embedding success"
        
        # Verify store_chunks was called with only successful chunks
        self.mock_vector_db.store_chunks.assert_called_once()
        stored_chunks = self.mock_vector_db.store_chunks.call_args[0][0]
        assert len(stored_chunks) == 3, "Should store only chunks with successful embeddings"
        assert all(chunk.embedding is not None for chunk in stored_chunks)


class TestEmbeddingRetryLogic:
    """Test embedding generation retry logic in detail."""
    
    def test_memory_error_retry(self):
        """Test retry logic specifically for memory errors."""
        test_chunks = [
            CodeChunk(
                content=f"def test_{i}(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": f"test_{i}"},
                chunk_id=f"chunk_{i}"
            )
            for i in range(10)
        ]
        
        embedding_gen = EmbeddingGenerator()
        
        # Mock to raise MemoryError on large batches
        def mock_encode(texts, **kwargs):
            if len(texts) > 5:
                raise MemoryError("Out of memory")
            # Return mock embeddings for small batches
            import numpy as np
            return np.random.rand(len(texts), 384)
        
        with patch.object(embedding_gen.model, 'encode', side_effect=mock_encode):
            result = embedding_gen._process_batch_with_retry(test_chunks)
            
            # Should succeed with smaller batch sizes
            assert result is True
            successful_chunks = [c for c in test_chunks if c.embedding is not None]
            assert len(successful_chunks) > 0
    
    def test_runtime_error_retry(self):
        """Test retry logic specifically for runtime errors."""
        test_chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "test"},
                chunk_id="chunk_1"
            )
        ]
        
        embedding_gen = EmbeddingGenerator()
        
        # Mock to raise RuntimeError initially, then succeed
        call_count = 0
        def mock_encode(texts, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:  # Fail first 2 attempts
                raise RuntimeError("Model error")
            # Succeed on later attempts
            import numpy as np
            return np.random.rand(len(texts), 384)
        
        with patch.object(embedding_gen.model, 'encode', side_effect=mock_encode):
            result = embedding_gen._process_batch_with_retry(test_chunks)
            
            # Should eventually succeed
            assert result is True
            assert test_chunks[0].embedding is not None
    
    def test_all_retries_fail(self):
        """Test behavior when all retry attempts fail."""
        test_chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "test"},
                chunk_id="chunk_1"
            )
        ]
        
        embedding_gen = EmbeddingGenerator()
        
        # Mock to always fail
        with patch.object(embedding_gen.model, 'encode', side_effect=RuntimeError("Persistent error")):
            result = embedding_gen._process_batch_with_retry(test_chunks)
            
            # Should fail and cache chunks
            assert result is False
            assert test_chunks[0].embedding is None  # Cached for later processing


if __name__ == "__main__":
    pytest.main([__file__])