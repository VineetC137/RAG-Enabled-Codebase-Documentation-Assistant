"""
Unit tests for the VectorDatabase component.

Tests CRUD operations, similarity search, metadata filtering, and persistence.
"""

import pytest
import tempfile
import shutil
import time
from pathlib import Path
from typing import List

from src.rag_assistant.vector_database import VectorDatabase, DatabaseConnectionError
from src.rag_assistant.models import CodeChunk


class TestVectorDatabase:
    """Test suite for VectorDatabase class."""
    
    @pytest.fixture
    def temp_db_dir(self):
        """Create a temporary directory for test database."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # Give ChromaDB time to close connections
        time.sleep(0.1)
        try:
            shutil.rmtree(temp_dir)
        except PermissionError:
            # On Windows, ChromaDB might still have file handles open
            # Try again after a short delay
            time.sleep(0.5)
            try:
                shutil.rmtree(temp_dir)
            except PermissionError:
                # If it still fails, just pass - the temp directory will be cleaned up eventually
                pass
    
    @pytest.fixture
    def vector_db(self, temp_db_dir):
        """Create a VectorDatabase instance for testing."""
        db = VectorDatabase(persist_directory=temp_db_dir)
        yield db
        # Explicitly close the client to release file handles
        try:
            if hasattr(db, 'client'):
                del db.client
        except:
            pass
    
    @pytest.fixture
    def sample_chunks(self) -> List[CodeChunk]:
        """Create sample CodeChunk objects for testing."""
        return [
            CodeChunk(
                content="def authenticate(username, password):\n    return check_credentials(username, password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "authenticate",
                    "line_range": "1-2"
                },
                chunk_id="chunk_1",
                embedding=[0.1, 0.2, 0.3, 0.4, 0.5]
            ),
            CodeChunk(
                content="class User:\n    def __init__(self, username):\n        self.username = username",
                metadata={
                    "file_path": "models.py",
                    "node_type": "class",
                    "name": "User",
                    "line_range": "1-3"
                },
                chunk_id="chunk_2",
                embedding=[0.2, 0.3, 0.4, 0.5, 0.6]
            ),
            CodeChunk(
                content="def login(user):\n    session = create_session(user)\n    return session",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "login",
                    "line_range": "4-6"
                },
                chunk_id="chunk_3",
                embedding=[0.3, 0.4, 0.5, 0.6, 0.7]
            )
        ]
    
    def test_initialization(self, temp_db_dir):
        """Test VectorDatabase initialization."""
        db = VectorDatabase(persist_directory=temp_db_dir)
        
        assert db.persist_directory == Path(temp_db_dir)
        assert db.client is not None
        assert db.collection is not None
        assert db.collection.name == "code_chunks"
    
    def test_initialization_creates_directory(self):
        """Test that initialization creates the persist directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "new_db"
            assert not db_path.exists()
            
            db = VectorDatabase(persist_directory=str(db_path))
            assert db_path.exists()
            assert db_path.is_dir()
            
            # Clean up explicitly to prevent Windows file locking issues
            try:
                if hasattr(db.client, '_system'):
                    db.client._system.stop()
                del db.client
                del db.collection
                del db
            except:
                pass
    
    def test_store_chunks_success(self, vector_db, sample_chunks):
        """Test successful storage of code chunks."""
        result = vector_db.store_chunks(sample_chunks)
        
        assert result is True
        
        # Verify chunks were stored
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 3
    
    def test_store_chunks_empty_list(self, vector_db):
        """Test storing empty list of chunks."""
        result = vector_db.store_chunks([])
        assert result is True
    
    def test_store_chunks_missing_embedding(self, vector_db):
        """Test storing chunks without embeddings raises ValueError."""
        chunk_without_embedding = CodeChunk(
            content="def test(): pass",
            metadata={"file_path": "test.py", "node_type": "function", "name": "test"},
            chunk_id="test_chunk",
            embedding=None
        )
        
        with pytest.raises(ValueError, match="missing embedding"):
            vector_db.store_chunks([chunk_without_embedding])
    
    def test_store_chunks_invalid_embedding(self, vector_db):
        """Test storing chunks with invalid embeddings raises ValueError."""
        chunk_invalid_embedding = CodeChunk(
            content="def test(): pass",
            metadata={"file_path": "test.py", "node_type": "function", "name": "test"},
            chunk_id="test_chunk",
            embedding=[]  # Empty embedding
        )
        
        with pytest.raises(ValueError, match="invalid embedding"):
            vector_db.store_chunks([chunk_invalid_embedding])
    
    def test_similarity_search_success(self, vector_db, sample_chunks):
        """Test successful similarity search."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Search with query embedding similar to first chunk
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(query_embedding, k=2)
        
        assert len(results) == 2
        assert all(isinstance(chunk, CodeChunk) for chunk in results)
        
        # First result should be most similar (exact match)
        assert results[0].chunk_id == "chunk_1"
        assert results[0].content == sample_chunks[0].content
        assert results[0].metadata == sample_chunks[0].metadata
    
    def test_similarity_search_with_metadata_filter(self, vector_db, sample_chunks):
        """Test similarity search with metadata filtering."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Search only in auth.py files
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(
            query_embedding, 
            k=5, 
            filter_metadata={"file_path": "auth.py"}
        )
        
        assert len(results) == 2  # Only 2 chunks from auth.py
        assert all(chunk.metadata["file_path"] == "auth.py" for chunk in results)
    
    def test_similarity_search_filter_by_node_type(self, vector_db, sample_chunks):
        """Test similarity search filtering by node_type."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Search only for functions
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(
            query_embedding, 
            k=5, 
            filter_metadata={"node_type": "function"}
        )
        
        assert len(results) == 2  # Only 2 function chunks
        assert all(chunk.metadata["node_type"] == "function" for chunk in results)
    
    def test_similarity_search_filter_by_name(self, vector_db, sample_chunks):
        """Test similarity search filtering by name."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Search only for authenticate function
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(
            query_embedding, 
            k=5, 
            filter_metadata={"name": "authenticate"}
        )
        
        assert len(results) == 1  # Only 1 chunk with name "authenticate"
        assert results[0].metadata["name"] == "authenticate"
    
    def test_similarity_search_multiple_filters(self, vector_db, sample_chunks):
        """Test similarity search with multiple metadata filters."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Search for functions in auth.py
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(
            query_embedding, 
            k=5, 
            filter_metadata={"file_path": "auth.py", "node_type": "function"}
        )
        
        assert len(results) == 2  # Only 2 function chunks from auth.py
        assert all(chunk.metadata["file_path"] == "auth.py" for chunk in results)
        assert all(chunk.metadata["node_type"] == "function" for chunk in results)
    
    def test_similarity_search_no_matching_filters(self, vector_db, sample_chunks):
        """Test similarity search with filters that match no results."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Search for non-existent file
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(
            query_embedding, 
            k=5, 
            filter_metadata={"file_path": "nonexistent.py"}
        )
        
        assert len(results) == 0  # No matching chunks
    
    def test_similarity_search_invalid_embedding(self, vector_db):
        """Test similarity search with invalid query embedding."""
        with pytest.raises(ValueError, match="query_embedding must be a non-empty list"):
            vector_db.similarity_search([], k=5)
        
        with pytest.raises(ValueError, match="query_embedding must be a non-empty list"):
            vector_db.similarity_search("invalid", k=5)
    
    def test_similarity_search_invalid_k(self, vector_db):
        """Test similarity search with invalid k value."""
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        with pytest.raises(ValueError, match="k must be positive"):
            vector_db.similarity_search(query_embedding, k=0)
        
        with pytest.raises(ValueError, match="k must be positive"):
            vector_db.similarity_search(query_embedding, k=-1)
    
    def test_similarity_search_no_results(self, vector_db):
        """Test similarity search when no chunks are stored."""
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(query_embedding, k=5)
        
        assert results == []
    
    def test_delete_by_file_success(self, vector_db, sample_chunks):
        """Test successful deletion of chunks by file path."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Verify initial count
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 3
        
        # Delete chunks from auth.py
        result = vector_db.delete_by_file("auth.py")
        assert result is True
        
        # Verify chunks were deleted
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 1  # Only models.py chunk remains
        
        # Verify remaining chunk is from models.py
        query_embedding = [0.2, 0.3, 0.4, 0.5, 0.6]
        results = vector_db.similarity_search(query_embedding, k=5)
        assert len(results) == 1
        assert results[0].metadata["file_path"] == "models.py"
    
    def test_delete_by_file_nonexistent(self, vector_db, sample_chunks):
        """Test deletion of chunks for non-existent file."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Try to delete chunks from non-existent file
        result = vector_db.delete_by_file("nonexistent.py")
        assert result is True
        
        # Verify no chunks were deleted
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 3
    
    def test_delete_by_file_invalid_path(self, vector_db):
        """Test deletion with invalid file path."""
        with pytest.raises(ValueError, match="file_path must be a non-empty string"):
            vector_db.delete_by_file("")
        
        with pytest.raises(ValueError, match="file_path must be a non-empty string"):
            vector_db.delete_by_file("   ")
    
    def test_get_collection_info(self, vector_db, sample_chunks):
        """Test getting collection information."""
        # Initially empty
        info = vector_db.get_collection_info()
        assert info["collection_name"] == "code_chunks"
        assert info["total_chunks"] == 0
        assert "persist_directory" in info
        
        # After storing chunks
        vector_db.store_chunks(sample_chunks)
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 3
    
    def test_reset_database(self, vector_db, sample_chunks):
        """Test resetting the entire database."""
        # Store chunks first
        vector_db.store_chunks(sample_chunks)
        
        # Verify chunks are stored
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 3
        
        # Reset database
        result = vector_db.reset_database()
        assert result is True
        
        # Verify database is empty
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 0
    
    def test_persistence_across_instances(self, temp_db_dir, sample_chunks):
        """Test that data persists across VectorDatabase instances."""
        # Create first instance and store data
        db1 = VectorDatabase(persist_directory=temp_db_dir)
        db1.store_chunks(sample_chunks)
        
        # Clean up first instance
        try:
            del db1.client
        except:
            pass
        
        # Create second instance with same directory
        db2 = VectorDatabase(persist_directory=temp_db_dir)
        
        # Verify data is still there
        info = db2.get_collection_info()
        assert info["total_chunks"] == 3
        
        # Verify we can search the data
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = db2.similarity_search(query_embedding, k=1)
        assert len(results) == 1
        assert results[0].chunk_id == "chunk_1"
        
        # Clean up second instance
        try:
            del db2.client
        except:
            pass
    
    def test_zero_cost_operation_verification(self, temp_db_dir):
        """Test that zero-cost operation requirements are verified."""
        db = VectorDatabase(persist_directory=temp_db_dir)
        
        # Should pass without errors
        result = db.verify_zero_cost_operation()
        assert result is True
        
        # Clean up
        try:
            del db.client
        except:
            pass
    
    def test_no_cloud_database_environment_variables(self, temp_db_dir, monkeypatch):
        """Test that cloud database environment variables are detected and rejected."""
        # Set a cloud database environment variable
        monkeypatch.setenv("PINECONE_API_KEY", "fake-api-key")
        
        # Should raise RuntimeError during initialization
        with pytest.raises(DatabaseConnectionError, match="Failed to initialize ChromaDB"):
            VectorDatabase(persist_directory=temp_db_dir)
    
    def test_no_network_requests_during_operations(self, vector_db, sample_chunks):
        """
        Test that no network requests are made during database operations.
        
        This test verifies Requirements 5.7, 17.6, and 18.2 by ensuring
        all database operations work without network access.
        """
        import socket
        import urllib.request
        import urllib.error
        
        # Track any network calls attempted
        network_calls = []
        
        # Mock socket.socket to prevent network connections
        original_socket = socket.socket
        def mock_socket(*args, **kwargs):
            network_calls.append(f"socket.socket called with args={args}, kwargs={kwargs}")
            raise socket.error("Network access blocked for zero-cost verification")
        
        # Mock urllib.request.urlopen to prevent HTTP requests
        original_urlopen = urllib.request.urlopen
        def mock_urlopen(*args, **kwargs):
            network_calls.append(f"urllib.request.urlopen called with args={args}, kwargs={kwargs}")
            raise urllib.error.URLError("HTTP request blocked for zero-cost verification")
        
        try:
            # Apply network blocking mocks
            socket.socket = mock_socket
            urllib.request.urlopen = mock_urlopen
            
            # Perform database operations - these should all work locally
            # Store chunks
            result = vector_db.store_chunks(sample_chunks)
            assert result is True
            
            # Search for chunks
            query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
            results = vector_db.similarity_search(query_embedding, k=2)
            assert len(results) == 2
            
            # Get collection info
            info = vector_db.get_collection_info()
            assert info["total_chunks"] == 3
            
            # Delete by file
            delete_result = vector_db.delete_by_file("auth.py")
            assert delete_result is True
            
            # Verify no network calls were attempted
            assert len(network_calls) == 0, f"Network calls detected: {network_calls}"
            
        finally:
            # Restore original functions
            socket.socket = original_socket
            urllib.request.urlopen = original_urlopen
    
    def test_local_storage_verification(self, vector_db, sample_chunks):
        """
        Test that all data is stored locally and not transmitted externally.
        
        Validates Requirements 18.2 and 18.3 by ensuring data remains local.
        """
        # Store chunks
        vector_db.store_chunks(sample_chunks)
        
        # Verify persist directory contains data files
        persist_dir = vector_db.persist_directory
        assert persist_dir.exists()
        assert persist_dir.is_dir()
        
        # ChromaDB creates several files for local storage
        db_files = list(persist_dir.rglob("*"))
        assert len(db_files) > 0, "No database files found in persist directory"
        
        # Verify we can read the data back locally
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        results = vector_db.similarity_search(query_embedding, k=3)
        assert len(results) == 3
        
        # Verify all original data is preserved
        chunk_ids = {chunk.chunk_id for chunk in results}
        expected_ids = {"chunk_1", "chunk_2", "chunk_3"}
        assert chunk_ids == expected_ids


if __name__ == "__main__":
    pytest.main([__file__])