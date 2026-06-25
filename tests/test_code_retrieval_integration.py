"""
Integration test for CodeRetrievalAgent with real VectorDatabase and EmbeddingGenerator.

This test verifies that the CodeRetrievalAgent works correctly with actual
VectorDatabase and EmbeddingGenerator instances.
"""

import pytest
import tempfile
import shutil
from pathlib import Path

from src.rag_assistant.agents.code_retrieval_agent import CodeRetrievalAgent
from src.rag_assistant.models import CodeChunk, create_agent_state
from src.rag_assistant.vector_database import VectorDatabase
from src.rag_assistant.embeddings import EmbeddingGenerator


class TestCodeRetrievalIntegration:
    """Integration tests for CodeRetrievalAgent."""
    
    def setup_method(self):
        """Set up test fixtures with real components."""
        # Create temporary directory for test database
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_chroma_db"
        
        # Initialize real components
        self.vector_db = VectorDatabase(persist_directory=str(self.db_path))
        self.embedding_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        
        # Create agent
        self.agent = CodeRetrievalAgent(
            vector_db=self.vector_db,
            embedding_gen=self.embedding_gen
        )
        
        # Create and store test chunks
        self._setup_test_data()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        if hasattr(self, 'vector_db'):
            # Explicitly close the vector database connection
            try:
                del self.vector_db
            except:
                pass
        
        if hasattr(self, 'temp_dir') and Path(self.temp_dir).exists():
            # Try to remove the directory, but don't fail if Windows file locking prevents it
            try:
                shutil.rmtree(self.temp_dir)
            except PermissionError:
                # On Windows, ChromaDB files may still be locked
                # This is a known issue and doesn't affect test functionality
                pass
    
    def _setup_test_data(self):
        """Set up test code chunks in the vector database."""
        # Create test chunks with realistic code content
        test_chunks = [
            CodeChunk(
                content="""def authenticate_user(username, password):
    '''Authenticate a user with username and password.
    
    Args:
        username: The user's username
        password: The user's password
        
    Returns:
        bool: True if authentication successful, False otherwise
    '''
    user = get_user_by_username(username)
    if user and check_password_hash(user.password_hash, password):
        return True
    return False""",
                metadata={
                    "file_path": "auth/authentication.py",
                    "node_type": "function",
                    "name": "authenticate_user",
                    "line_range": "10-25",
                    "has_docstring": True
                },
                chunk_id="auth_func_1"
            ),
            CodeChunk(
                content="""class User:
    '''User model class.'''
    
    def __init__(self, username, email):
        self.username = username
        self.email = email
        self.created_at = datetime.now()
    
    def get_profile(self):
        return {
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at
        }""",
                metadata={
                    "file_path": "models/user.py",
                    "node_type": "class",
                    "name": "User",
                    "line_range": "5-20",
                    "has_docstring": True
                },
                chunk_id="user_class_1"
            ),
            CodeChunk(
                content="""def calculate_total(items):
    total = 0
    for item in items:
        total += item.price * item.quantity
    return total""",
                metadata={
                    "file_path": "utils/calculations.py",
                    "node_type": "function",
                    "name": "calculate_total",
                    "line_range": "15-20",
                    "has_docstring": False
                },
                chunk_id="calc_func_1"
            )
        ]
        
        # Generate embeddings for test chunks
        chunks_with_embeddings = self.embedding_gen.generate_embeddings(test_chunks)
        
        # Store in vector database
        self.vector_db.store_chunks(chunks_with_embeddings)
    
    def test_retrieve_authentication_query(self):
        """Test retrieval for authentication-related query."""
        query = "How does user authentication work?"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Verify results
        assert "retrieved_chunks" in result_state
        retrieved_chunks = result_state["retrieved_chunks"]
        assert len(retrieved_chunks) > 0
        
        # Should find authentication-related code (may not be first due to semantic similarity)
        auth_chunks = [
            chunk for chunk in retrieved_chunks 
            if "authenticate" in chunk.content.lower() or "auth" in chunk.metadata.get("file_path", "").lower()
        ]
        assert len(auth_chunks) > 0, "Should find authentication-related chunks"
        
        # Verify metadata
        assert "metadata" in result_state
        assert "retrieval_info" in result_state["metadata"]
        retrieval_info = result_state["metadata"]["retrieval_info"]
        assert retrieval_info["total_retrieved"] > 0
        assert retrieval_info["after_reranking"] > 0
    
    def test_retrieve_user_model_query(self):
        """Test retrieval for user model query."""
        query = "Show me the User class implementation"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Verify results
        retrieved_chunks = result_state["retrieved_chunks"]
        assert len(retrieved_chunks) > 0
        
        # Should find the User class
        user_chunks = [
            chunk for chunk in retrieved_chunks 
            if chunk.metadata.get("name") == "User"
        ]
        assert len(user_chunks) > 0
        
        user_chunk = user_chunks[0]
        assert "class User" in user_chunk.content
        assert user_chunk.metadata["node_type"] == "class"
    
    def test_retrieve_calculation_query(self):
        """Test retrieval for calculation-related query."""
        query = "How to calculate total price?"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Verify results
        retrieved_chunks = result_state["retrieved_chunks"]
        assert len(retrieved_chunks) > 0
        
        # Should find calculation-related code
        calc_chunks = [
            chunk for chunk in retrieved_chunks 
            if "calculate" in chunk.content.lower() or "total" in chunk.content.lower()
        ]
        assert len(calc_chunks) > 0
    
    def test_retrieve_nonexistent_functionality(self):
        """Test retrieval for functionality that doesn't exist."""
        query = "How does the payment processing system work?"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Should still return some results (best matches) but with lower relevance
        retrieved_chunks = result_state["retrieved_chunks"]
        # May return empty or low-relevance results
        assert isinstance(retrieved_chunks, list)
        
        # Should have retrieval metadata
        assert "metadata" in result_state
        assert "retrieval_info" in result_state["metadata"]
    
    def test_reranking_with_docstrings(self):
        """Test that reranking properly prioritizes chunks with docstrings."""
        query = "Show me well-documented functions"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        retrieved_chunks = result_state["retrieved_chunks"]
        if len(retrieved_chunks) >= 2:
            # Functions with docstrings should be ranked higher
            top_chunks = retrieved_chunks[:2]
            docstring_chunks = [
                chunk for chunk in top_chunks 
                if chunk.metadata.get("has_docstring", False)
            ]
            # At least one of the top chunks should have a docstring
            assert len(docstring_chunks) > 0
    
    def test_agent_validation(self):
        """Test agent setup validation."""
        # Should pass validation with populated database
        assert self.agent.validate_retrieval_setup() is True
        
        # Get stats
        stats = self.agent.get_retrieval_stats()
        assert "total_chunks" in stats
        assert stats["total_chunks"] > 0
    
    def test_empty_database_validation(self):
        """Test validation with empty database."""
        # Create agent with empty database
        empty_db_path = Path(self.temp_dir) / "empty_chroma_db"
        empty_vector_db = VectorDatabase(persist_directory=str(empty_db_path))
        empty_agent = CodeRetrievalAgent(
            vector_db=empty_vector_db,
            embedding_gen=self.embedding_gen
        )
        
        # Should fail validation due to no chunks
        assert empty_agent.validate_retrieval_setup() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])