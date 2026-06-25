"""
Unit tests for CodeRetrievalAgent.

Tests the code retrieval functionality including query embedding generation,
similarity search, reranking, and AgentState updates.
"""

import pytest
from unittest.mock import Mock, patch
from typing import List

from src.rag_assistant.agents.code_retrieval_agent import CodeRetrievalAgent
from src.rag_assistant.models import CodeChunk, AgentState, create_agent_state
from src.rag_assistant.vector_database import VectorDatabase
from src.rag_assistant.embeddings import EmbeddingGenerator


class TestCodeRetrievalAgent:
    """Test cases for CodeRetrievalAgent class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create mock dependencies
        self.mock_vector_db = Mock(spec=VectorDatabase)
        self.mock_embedding_gen = Mock(spec=EmbeddingGenerator)
        
        # Create agent instance
        self.agent = CodeRetrievalAgent(
            vector_db=self.mock_vector_db,
            embedding_gen=self.mock_embedding_gen
        )
    
    def test_init_success(self):
        """Test successful initialization of CodeRetrievalAgent."""
        agent = CodeRetrievalAgent(
            vector_db=self.mock_vector_db,
            embedding_gen=self.mock_embedding_gen
        )
        
        assert agent.vector_db == self.mock_vector_db
        assert agent.embedding_gen == self.mock_embedding_gen
    
    def test_init_none_vector_db(self):
        """Test initialization fails with None vector_db."""
        with pytest.raises(ValueError, match="vector_db cannot be None"):
            CodeRetrievalAgent(vector_db=None, embedding_gen=self.mock_embedding_gen)
    
    def test_init_none_embedding_gen(self):
        """Test initialization fails with None embedding_gen."""
        with pytest.raises(ValueError, match="embedding_gen cannot be None"):
            CodeRetrievalAgent(vector_db=self.mock_vector_db, embedding_gen=None)
    
    def test_retrieve_success(self):
        """Test successful code retrieval."""
        # Setup test data
        query = "How does authentication work?"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Mock query embedding
        query_embedding = [0.1, 0.2, 0.3, 0.4]
        self.mock_embedding_gen.generate_query_embedding.return_value = query_embedding
        
        # Mock retrieved chunks
        mock_chunks = [
            CodeChunk(
                content="def authenticate(user, password):\n    return check_password(user, password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function", 
                    "name": "authenticate",
                    "line_range": "10-12",
                    "has_docstring": True
                },
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="class User:\n    def __init__(self, username):\n        self.username = username",
                metadata={
                    "file_path": "models.py",
                    "node_type": "class",
                    "name": "User", 
                    "line_range": "5-8",
                    "has_docstring": False
                },
                chunk_id="chunk_2"
            )
        ]
        self.mock_vector_db.similarity_search.return_value = mock_chunks
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Verify calls
        self.mock_embedding_gen.generate_query_embedding.assert_called_once_with(query)
        self.mock_vector_db.similarity_search.assert_called_once_with(
            query_embedding=query_embedding,
            k=10
        )
        
        # Verify result
        assert "retrieved_chunks" in result_state
        assert len(result_state["retrieved_chunks"]) == 2
        assert result_state["retrieved_chunks"][0].chunk_id == "chunk_1"  # Should be reranked first
        assert "metadata" in result_state
        assert "retrieval_info" in result_state["metadata"]
    
    def test_retrieve_invalid_state(self):
        """Test retrieval with invalid state."""
        with pytest.raises(ValueError, match="state must be a dictionary"):
            self.agent.retrieve("invalid_state")
    
    def test_retrieve_missing_query(self):
        """Test retrieval with missing query in state."""
        state = {"query_type": "explanation"}
        
        with pytest.raises(ValueError, match="state must contain a non-empty 'query' field"):
            self.agent.retrieve(state)
    
    def test_retrieve_empty_query(self):
        """Test retrieval with empty query."""
        state = {"query": "", "query_type": "explanation"}
        
        with pytest.raises(ValueError, match="state must contain a non-empty 'query' field"):
            self.agent.retrieve(state)
    
    def test_retrieve_no_results(self):
        """Test retrieval when no chunks are found."""
        query = "nonexistent functionality"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Mock empty results
        self.mock_embedding_gen.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
        self.mock_vector_db.similarity_search.return_value = []
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Verify empty results with warning
        assert result_state["retrieved_chunks"] == []
        assert "retrieval_warning" in result_state["metadata"]
    
    def test_retrieve_exception_handling(self):
        """Test retrieval handles exceptions gracefully."""
        query = "test query"
        state = create_agent_state(query=query, query_type="explanation")
        
        # Mock exception during embedding generation
        self.mock_embedding_gen.generate_query_embedding.side_effect = Exception("Embedding failed")
        
        # Execute retrieval
        result_state = self.agent.retrieve(state)
        
        # Verify error handling
        assert result_state["retrieved_chunks"] == []
        assert "retrieval_error" in result_state["metadata"]
        assert "Embedding failed" in result_state["metadata"]["retrieval_error"]
    
    def test_rerank_results_empty_chunks(self):
        """Test reranking with empty chunk list."""
        result = self.agent.rerank_results([], "test query")
        assert result == []
    
    def test_rerank_results_docstring_boost(self):
        """Test reranking applies docstring boost correctly."""
        chunks = [
            CodeChunk(
                content="def func_without_docstring(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "func1", "has_docstring": False},
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="def func_with_docstring():\n    '''This has a docstring'''\n    pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "func2", "has_docstring": True},
                chunk_id="chunk_2"
            )
        ]
        
        reranked = self.agent.rerank_results(chunks, "test query")
        
        # Chunk with docstring should be ranked higher
        assert reranked[0].chunk_id == "chunk_2"
        assert reranked[1].chunk_id == "chunk_1"
    
    def test_rerank_results_function_boost(self):
        """Test reranking applies function boost correctly."""
        chunks = [
            CodeChunk(
                content="class TestClass: pass",
                metadata={"file_path": "test.py", "node_type": "class", "name": "TestClass", "has_docstring": False},
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="def test_function(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "test_function", "has_docstring": False},
                chunk_id="chunk_2"
            )
        ]
        
        reranked = self.agent.rerank_results(chunks, "test query")
        
        # Function should be ranked higher than class
        assert reranked[0].chunk_id == "chunk_2"
        assert reranked[1].chunk_id == "chunk_1"
    
    def test_rerank_results_name_match_boost(self):
        """Test reranking applies name match boost correctly."""
        chunks = [
            CodeChunk(
                content="def other_function(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "other_function", "has_docstring": False},
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="def authenticate(): pass",
                metadata={"file_path": "test.py", "node_type": "function", "name": "authenticate", "has_docstring": False},
                chunk_id="chunk_2"
            )
        ]
        
        reranked = self.agent.rerank_results(chunks, "How does authenticate work?")
        
        # Function with name match should be ranked higher
        assert reranked[0].chunk_id == "chunk_2"
        assert reranked[1].chunk_id == "chunk_1"
    
    def test_get_retrieval_stats_success(self):
        """Test getting retrieval statistics."""
        expected_stats = {"total_chunks": 100, "collection_name": "code_chunks"}
        self.mock_vector_db.get_collection_info.return_value = expected_stats
        
        stats = self.agent.get_retrieval_stats()
        
        assert stats == expected_stats
        self.mock_vector_db.get_collection_info.assert_called_once()
    
    def test_get_retrieval_stats_exception(self):
        """Test getting retrieval statistics handles exceptions."""
        self.mock_vector_db.get_collection_info.side_effect = Exception("DB error")
        
        stats = self.agent.get_retrieval_stats()
        
        assert "error" in stats
        assert "DB error" in stats["error"]
    
    def test_validate_retrieval_setup_success(self):
        """Test successful retrieval setup validation."""
        self.mock_vector_db.get_collection_info.return_value = {"total_chunks": 100}
        self.mock_embedding_gen.get_embedding_dimension.return_value = 384
        
        result = self.agent.validate_retrieval_setup()
        
        assert result is True
    
    def test_validate_retrieval_setup_no_chunks(self):
        """Test retrieval setup validation with no chunks."""
        self.mock_vector_db.get_collection_info.return_value = {"total_chunks": 0}
        
        result = self.agent.validate_retrieval_setup()
        
        assert result is False
    
    def test_validate_retrieval_setup_invalid_dimension(self):
        """Test retrieval setup validation with invalid embedding dimension."""
        self.mock_vector_db.get_collection_info.return_value = {"total_chunks": 100}
        self.mock_embedding_gen.get_embedding_dimension.return_value = 0
        
        result = self.agent.validate_retrieval_setup()
        
        assert result is False
    
    def test_validate_retrieval_setup_exception(self):
        """Test retrieval setup validation handles exceptions."""
        self.mock_vector_db.get_collection_info.side_effect = Exception("DB error")
        
        result = self.agent.validate_retrieval_setup()
        
        assert result is False


if __name__ == "__main__":
    pytest.main([__file__])