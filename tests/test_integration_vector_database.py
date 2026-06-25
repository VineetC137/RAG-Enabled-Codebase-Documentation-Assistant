"""
Integration tests for VectorDatabase with other components.

Tests the integration between VectorDatabase, CodeChunk, and EmbeddingGenerator.
"""

import pytest
import tempfile
import shutil
import time
from pathlib import Path

from src.rag_assistant.vector_database import VectorDatabase
from src.rag_assistant.models import CodeChunk
from src.rag_assistant.embeddings import EmbeddingGenerator


class TestVectorDatabaseIntegration:
    """Integration test suite for VectorDatabase with other components."""
    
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
            time.sleep(0.5)
            try:
                shutil.rmtree(temp_dir)
            except PermissionError:
                pass
    
    @pytest.fixture
    def vector_db(self, temp_db_dir):
        """Create a VectorDatabase instance for testing."""
        db = VectorDatabase(persist_directory=temp_db_dir)
        yield db
        try:
            if hasattr(db, 'client'):
                del db.client
        except:
            pass
    
    @pytest.fixture
    def embedding_generator(self):
        """Create an EmbeddingGenerator instance for testing."""
        return EmbeddingGenerator()
    
    def test_end_to_end_workflow(self, vector_db, embedding_generator):
        """Test complete workflow: create chunks, generate embeddings, store, and search."""
        # Create sample code chunks without embeddings
        chunks_without_embeddings = [
            CodeChunk(
                content="def authenticate(username, password):\n    return check_credentials(username, password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function", 
                    "name": "authenticate",
                    "line_range": "1-2"
                },
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="class User:\n    def __init__(self, username):\n        self.username = username",
                metadata={
                    "file_path": "models.py",
                    "node_type": "class",
                    "name": "User", 
                    "line_range": "1-3"
                },
                chunk_id="chunk_2"
            )
        ]
        
        # Generate embeddings
        chunks_with_embeddings = embedding_generator.generate_embeddings(chunks_without_embeddings)
        
        # Verify embeddings were generated
        assert len(chunks_with_embeddings) == 2
        for chunk in chunks_with_embeddings:
            assert chunk.embedding is not None
            assert len(chunk.embedding) > 0
            assert isinstance(chunk.embedding, list)
        
        # Store chunks in vector database
        result = vector_db.store_chunks(chunks_with_embeddings)
        assert result is True
        
        # Verify storage
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 2
        
        # Generate query embedding
        query = "user authentication function"
        query_embedding = embedding_generator.generate_query_embedding(query)
        assert query_embedding is not None
        assert len(query_embedding) > 0
        
        # Perform similarity search
        results = vector_db.similarity_search(query_embedding, k=2)
        
        # Verify search results
        assert len(results) == 2
        assert all(isinstance(chunk, CodeChunk) for chunk in results)
        assert all(chunk.embedding is not None for chunk in results)
        
        # Results should be ordered by similarity
        # The authenticate function should be more similar to "user authentication function"
        assert results[0].metadata["name"] == "authenticate"
        assert results[1].metadata["name"] == "User"
    
    def test_metadata_filtering_integration(self, vector_db, embedding_generator):
        """Test metadata filtering with real embeddings."""
        # Create chunks from different files
        chunks = [
            CodeChunk(
                content="def login(username, password): pass",
                metadata={"file_path": "auth.py", "node_type": "function", "name": "login"},
                chunk_id="auth_1"
            ),
            CodeChunk(
                content="def logout(): pass", 
                metadata={"file_path": "auth.py", "node_type": "function", "name": "logout"},
                chunk_id="auth_2"
            ),
            CodeChunk(
                content="class Database: pass",
                metadata={"file_path": "db.py", "node_type": "class", "name": "Database"},
                chunk_id="db_1"
            )
        ]
        
        # Generate embeddings and store
        chunks_with_embeddings = embedding_generator.generate_embeddings(chunks)
        vector_db.store_chunks(chunks_with_embeddings)
        
        # Search with metadata filter
        query_embedding = embedding_generator.generate_query_embedding("authentication")
        
        # Filter to only auth.py files
        auth_results = vector_db.similarity_search(
            query_embedding, 
            k=5, 
            filter_metadata={"file_path": "auth.py"}
        )
        
        # Should only return chunks from auth.py
        assert len(auth_results) == 2
        assert all(chunk.metadata["file_path"] == "auth.py" for chunk in auth_results)
        
        # Filter to only db.py files
        db_results = vector_db.similarity_search(
            query_embedding,
            k=5,
            filter_metadata={"file_path": "db.py"}
        )
        
        # Should only return chunks from db.py
        assert len(db_results) == 1
        assert db_results[0].metadata["file_path"] == "db.py"
    
    def test_incremental_updates_integration(self, vector_db, embedding_generator):
        """Test incremental updates with real embeddings."""
        # Initial chunks
        initial_chunks = [
            CodeChunk(
                content="def old_function(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "old_function"},
                chunk_id="test_1"
            )
        ]
        
        # Store initial chunks
        chunks_with_embeddings = embedding_generator.generate_embeddings(initial_chunks)
        vector_db.store_chunks(chunks_with_embeddings)
        
        # Verify initial storage
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 1
        
        # Delete chunks for the file (simulating file update)
        vector_db.delete_by_file("test.py")
        
        # Verify deletion
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 0
        
        # Add updated chunks
        updated_chunks = [
            CodeChunk(
                content="def new_function(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "new_function"},
                chunk_id="test_2"
            ),
            CodeChunk(
                content="def another_function(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "another_function"},
                chunk_id="test_3"
            )
        ]
        
        # Store updated chunks
        updated_chunks_with_embeddings = embedding_generator.generate_embeddings(updated_chunks)
        vector_db.store_chunks(updated_chunks_with_embeddings)
        
        # Verify updated storage
        info = vector_db.get_collection_info()
        assert info["total_chunks"] == 2
        
        # Search should return new chunks
        query_embedding = embedding_generator.generate_query_embedding("function")
        results = vector_db.similarity_search(query_embedding, k=5)
        
        assert len(results) == 2
        function_names = {chunk.metadata["name"] for chunk in results}
        assert "new_function" in function_names
        assert "another_function" in function_names
        assert "old_function" not in function_names


if __name__ == "__main__":
    pytest.main([__file__])