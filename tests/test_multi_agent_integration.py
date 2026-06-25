"""
Integration tests for MultiAgentSystem.

This module tests the multi-agent system with real components to ensure
end-to-end functionality works correctly.
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch

from src.rag_assistant.multi_agent_system import MultiAgentSystem
from src.rag_assistant.vector_database import VectorDatabase
from src.rag_assistant.embeddings import EmbeddingGenerator
from src.rag_assistant.models import CodeChunk


class TestMultiAgentIntegration:
    """Integration tests for MultiAgentSystem."""
    
    @pytest.fixture
    def temp_db_path(self):
        """Create temporary database path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield temp_dir
    
    @pytest.fixture
    def vector_db(self, temp_db_path):
        """Create VectorDatabase instance."""
        return VectorDatabase(persist_directory=temp_db_path)
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample code chunks for testing."""
        chunks = [
            CodeChunk(
                content="def hello_world():\n    print('Hello, World!')",
                metadata={
                    "file_path": "test.py",
                    "name": "hello_world",
                    "node_type": "function",
                    "line_range": "1-2"
                },
                chunk_id="chunk_1",
                embedding=[0.1] * 384  # Mock embedding
            ),
            CodeChunk(
                content="class Calculator:\n    def add(self, a, b):\n        return a + b",
                metadata={
                    "file_path": "calc.py", 
                    "name": "Calculator",
                    "node_type": "class",
                    "line_range": "1-3"
                },
                chunk_id="chunk_2",
                embedding=[0.2] * 384  # Mock embedding
            )
        ]
        return chunks
    
    def test_multi_agent_system_basic_functionality(self, vector_db, sample_chunks):
        """Test basic MultiAgentSystem functionality with mocked Ollama."""
        # Store sample chunks in vector database
        vector_db.store_chunks(sample_chunks)
        
        # Mock Ollama to avoid requiring actual model
        with patch('src.rag_assistant.multi_agent_system.Ollama') as mock_ollama:
            mock_llm = Mock()
            mock_llm.invoke.return_value = "This is a test explanation of the code."
            mock_ollama.return_value = mock_llm
            
            # Create MultiAgentSystem
            system = MultiAgentSystem(vector_db, "codellama")
            
            # Test system info
            info = system.get_system_info()
            assert info["system_type"] == "multi_agent"
            assert info["is_local"] is True
            assert info["is_free"] is True
            assert info["api_cost"] == 0.0
    
    def test_multi_agent_system_query_processing_mocked(self, vector_db, sample_chunks):
        """Test query processing with mocked components."""
        # Store sample chunks
        vector_db.store_chunks(sample_chunks)
        
        # Mock all external dependencies
        with patch('src.rag_assistant.multi_agent_system.Ollama') as mock_ollama:
            mock_llm = Mock()
            mock_llm.invoke.return_value = "Mocked explanation response"
            mock_ollama.return_value = mock_llm
            
            # Create system
            system = MultiAgentSystem(vector_db, "codellama")
            
            # Mock the agents to avoid complex setup
            system.retrieval_agent.retrieve = Mock(return_value={
                "query": "test query",
                "query_type": "explanation", 
                "retrieved_chunks": sample_chunks[:1],
                "dependencies": {},
                "response": "",
                "metadata": {}
            })
            
            system.explainer_agent.explain = Mock(return_value={
                "query": "test query",
                "query_type": "explanation",
                "retrieved_chunks": sample_chunks[:1],
                "dependencies": {},
                "response": "Mocked explanation of the code",
                "metadata": {}
            })
            
            # Process query
            result = system.process_query("Explain the hello_world function")
            
            # Verify result structure
            assert isinstance(result, dict)
            assert "response" in result
            assert "sources" in result
            assert "dependencies" in result
            assert "metadata" in result
            
            # Verify metadata
            assert result["metadata"]["query_type"] == "explanation"
            assert result["metadata"]["model_used"] == "codellama"
            assert result["metadata"]["is_local"] is True
    
    def test_multi_agent_system_error_handling(self, vector_db):
        """Test error handling in MultiAgentSystem."""
        with patch('src.rag_assistant.multi_agent_system.Ollama') as mock_ollama:
            mock_ollama.side_effect = Exception("Ollama not available")
            
            # Should raise RuntimeError with helpful message
            with pytest.raises(RuntimeError, match="Could not initialize MultiAgentSystem"):
                MultiAgentSystem(vector_db, "codellama")
    
    def test_multi_agent_system_validation_mocked(self, vector_db):
        """Test system validation with mocked components."""
        with patch('src.rag_assistant.multi_agent_system.Ollama') as mock_ollama:
            mock_llm = Mock()
            mock_ollama.return_value = mock_llm
            
            system = MultiAgentSystem(vector_db, "codellama")
            
            # Mock all agent validations to return True
            system.retrieval_agent.validate_retrieval_setup = Mock(return_value=True)
            system.explainer_agent.validate_explainer_setup = Mock(return_value=True)
            system.dependency_agent.validate_mapper_setup = Mock(return_value=True)
            system.doc_agent.validate_generator_setup = Mock(return_value=True)
            
            # Mock process_query to return valid result
            system.process_query = Mock(return_value={"response": "test"})
            
            # Validation should pass
            assert system.validate_system_setup() is True