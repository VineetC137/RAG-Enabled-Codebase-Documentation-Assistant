"""
Tests for MultiAgentSystem class.

This module tests the multi-agent orchestration system that coordinates
specialized agents using LangGraph for query processing.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any

from src.rag_assistant.multi_agent_system import MultiAgentSystem
from src.rag_assistant.models import AgentState, CodeChunk
from src.rag_assistant.vector_database import VectorDatabase


class TestMultiAgentSystemInit:
    """Test MultiAgentSystem initialization."""
    
    def test_init_success(self):
        """Test successful initialization."""
        mock_vector_db = Mock(spec=VectorDatabase)
        mock_vector_db.similarity_search = Mock()
        
        with patch('src.rag_assistant.multi_agent_system.Ollama') as mock_ollama:
            mock_ollama.return_value = Mock()
            
            with patch('src.rag_assistant.multi_agent_system.CodeRetrievalAgent'):
                with patch('src.rag_assistant.multi_agent_system.CodeExplainerAgent'):
                    with patch('src.rag_assistant.multi_agent_system.DependencyMapperAgent'):
                        with patch('src.rag_assistant.multi_agent_system.DocumentationGeneratorAgent'):
                            system = MultiAgentSystem(mock_vector_db, "codellama")
                            
                            assert system.vector_db == mock_vector_db
                            assert system.model_name == "codellama"
                            assert system.graph is not None
    
    def test_init_none_vector_db(self):
        """Test initialization with None vector_db raises ValueError."""
        with pytest.raises(ValueError, match="vector_db cannot be None"):
            MultiAgentSystem(None)
    
    def test_init_invalid_vector_db(self):
        """Test initialization with invalid vector_db raises ValueError."""
        mock_invalid_db = Mock()
        # Remove similarity_search method
        del mock_invalid_db.similarity_search
        
        with pytest.raises(ValueError, match="vector_db must have similarity_search method"):
            MultiAgentSystem(mock_invalid_db)
    
    def test_init_empty_model_name(self):
        """Test initialization with empty model_name raises ValueError."""
        mock_vector_db = Mock(spec=VectorDatabase)
        mock_vector_db.similarity_search = Mock()
        
        with pytest.raises(ValueError, match="model_name must be a non-empty string"):
            MultiAgentSystem(mock_vector_db, "")


class TestMultiAgentSystemProcessQuery:
    """Test query processing functionality."""
    
    @pytest.fixture
    def mock_system(self):
        """Create a mock MultiAgentSystem for testing."""
        mock_vector_db = Mock(spec=VectorDatabase)
        mock_vector_db.similarity_search = Mock()
        
        with patch('src.rag_assistant.multi_agent_system.Ollama'):
                with patch('src.rag_assistant.multi_agent_system.CodeRetrievalAgent'):
                    with patch('src.rag_assistant.multi_agent_system.CodeExplainerAgent'):
                        with patch('src.rag_assistant.multi_agent_system.DependencyMapperAgent'):
                            with patch('src.rag_assistant.multi_agent_system.DocumentationGeneratorAgent'):
                                system = MultiAgentSystem(mock_vector_db, "codellama")
                                return system
    def test_process_query_empty_query(self, mock_system):
        """Test process_query with empty query raises ValueError."""
        with pytest.raises(ValueError, match="query must be a non-empty string"):
            mock_system.process_query("")
    
    def test_process_query_none_query(self, mock_system):
        """Test process_query with None query raises ValueError."""
        with pytest.raises(ValueError, match="query must be a non-empty string"):
            mock_system.process_query(None)
    
    def test_process_query_whitespace_query(self, mock_system):
        """Test process_query with whitespace-only query raises ValueError."""
        with pytest.raises(ValueError, match="query must be a non-empty string"):
            mock_system.process_query("   ")
    
    @patch('src.rag_assistant.multi_agent_system.classify_query_type')
    def test_process_query_success(self, mock_classify, mock_system):
        """Test successful query processing."""
        mock_classify.return_value = "explanation"
        
        # Mock the graph invoke method
        mock_final_state = {
            "query": "test query",
            "query_type": "explanation",
            "retrieved_chunks": [],
            "dependencies": {},
            "response": "Test response",
            "metadata": {"query_type": "explanation"}
        }
        mock_system.graph.invoke = Mock(return_value=mock_final_state)
        
        result = mock_system.process_query("test query")
        
        assert isinstance(result, dict)
        assert "response" in result
        assert "sources" in result
        assert "dependencies" in result
        assert "metadata" in result
        assert result["response"] == "Test response"
    
    @patch('src.rag_assistant.multi_agent_system.classify_query_type')
    def test_process_query_with_error(self, mock_classify, mock_system):
        """Test query processing with error handling."""
        mock_classify.side_effect = Exception("Classification error")
        
        result = mock_system.process_query("test query")
        
        assert isinstance(result, dict)
        assert "error" in result["response"]
        assert result["metadata"]["processing_failed"] is True


class TestMultiAgentSystemRouting:
    """Test query routing functionality."""
    
    @pytest.fixture
    def mock_system(self):
        """Create a mock MultiAgentSystem for testing."""
        mock_vector_db = Mock(spec=VectorDatabase)
        mock_vector_db.similarity_search = Mock()
        
        with patch('src.rag_assistant.multi_agent_system.Ollama'):
                with patch('src.rag_assistant.multi_agent_system.CodeRetrievalAgent'):
                    with patch('src.rag_assistant.multi_agent_system.CodeExplainerAgent'):
                        with patch('src.rag_assistant.multi_agent_system.DependencyMapperAgent'):
                            with patch('src.rag_assistant.multi_agent_system.DocumentationGeneratorAgent'):
                                system = MultiAgentSystem(mock_vector_db, "codellama")
                                return system
    
    def test_route_explanation_query(self, mock_system):
        """Test routing explanation queries."""
        state = {"query_type": "explanation"}
        result = mock_system._route_query_type(state)
        assert result == "explanation"
    
    def test_route_dependency_query(self, mock_system):
        """Test routing dependency queries."""
        state = {"query_type": "dependency"}
        result = mock_system._route_query_type(state)
        assert result == "dependency"
    
    def test_route_docstring_query(self, mock_system):
        """Test routing docstring queries."""
        state = {"query_type": "docstring"}
        result = mock_system._route_query_type(state)
        assert result == "docstring"
    
    def test_route_summary_query(self, mock_system):
        """Test routing summary queries."""
        state = {"query_type": "summary"}
        result = mock_system._route_query_type(state)
        assert result == "summary"
    
    def test_route_readme_query(self, mock_system):
        """Test routing readme queries."""
        state = {"query_type": "readme"}
        result = mock_system._route_query_type(state)
        assert result == "readme"
    
    def test_route_unknown_query(self, mock_system):
        """Test routing unknown query types."""
        state = {"query_type": "unknown"}
        result = mock_system._route_query_type(state)
        assert result == "default"
    
    def test_route_missing_query_type(self, mock_system):
        """Test routing with missing query_type."""
        state = {}
        result = mock_system._route_query_type(state)
        assert result == "explanation"


class TestMultiAgentSystemFormatting:
    """Test result formatting functionality."""
    
    @pytest.fixture
    def mock_system(self):
        """Create a mock MultiAgentSystem for testing."""
        mock_vector_db = Mock(spec=VectorDatabase)
        mock_vector_db.similarity_search = Mock()
        
        with patch('src.rag_assistant.multi_agent_system.Ollama'):
                with patch('src.rag_assistant.multi_agent_system.CodeRetrievalAgent'):
                    with patch('src.rag_assistant.multi_agent_system.CodeExplainerAgent'):
                        with patch('src.rag_assistant.multi_agent_system.DependencyMapperAgent'):
                            with patch('src.rag_assistant.multi_agent_system.DocumentationGeneratorAgent'):
                                system = MultiAgentSystem(mock_vector_db, "codellama")
                                return system
    
    def test_format_result_basic(self, mock_system):
        """Test basic result formatting."""
        state = {
            "response": "Test response",
            "query_type": "explanation",
            "retrieved_chunks": [],
            "dependencies": {},
            "metadata": {}
        }
        
        result = mock_system._format_result(state)
        
        assert result["response"] == "Test response"
        assert result["sources"] == []
        assert result["dependencies"] == {}
        assert result["metadata"]["query_type"] == "explanation"
        assert result["metadata"]["model_used"] == "codellama"
        assert result["metadata"]["chunks_processed"] == 0
    
    def test_format_result_with_chunks(self, mock_system):
        """Test result formatting with retrieved chunks."""
        mock_chunk = Mock()
        mock_chunk.metadata = {
            "file_path": "test.py",
            "name": "test_function",
            "node_type": "function",
            "line_range": "1-10"
        }
        
        state = {
            "response": "Test response",
            "query_type": "explanation",
            "retrieved_chunks": [mock_chunk],
            "dependencies": {"module1": ["module2"]},
            "metadata": {"processing_steps": [{"step": "retrieval"}]}
        }
        
        result = mock_system._format_result(state)
        
        assert len(result["sources"]) == 1
        assert result["sources"][0]["file_path"] == "test.py"
        assert result["sources"][0]["name"] == "test_function"
        assert result["dependencies"] == {"module1": ["module2"]}
        assert result["metadata"]["chunks_processed"] == 1
        assert result["metadata"]["has_dependencies"] is True


class TestMultiAgentSystemUtilities:
    """Test utility methods."""
    
    @pytest.fixture
    def mock_system(self):
        """Create a mock MultiAgentSystem for testing."""
        mock_vector_db = Mock(spec=VectorDatabase)
        mock_vector_db.similarity_search = Mock()
        
        with patch('src.rag_assistant.multi_agent_system.Ollama'):
                with patch('src.rag_assistant.multi_agent_system.CodeRetrievalAgent'):
                    with patch('src.rag_assistant.multi_agent_system.CodeExplainerAgent'):
                        with patch('src.rag_assistant.multi_agent_system.DependencyMapperAgent'):
                            with patch('src.rag_assistant.multi_agent_system.DocumentationGeneratorAgent'):
                                system = MultiAgentSystem(mock_vector_db, "codellama")
                                return system
    
    def test_get_system_info(self, mock_system):
        """Test get_system_info method."""
        info = mock_system.get_system_info()
        
        assert info["system_type"] == "multi_agent"
        assert info["model_name"] == "codellama"
        assert info["is_local"] is True
        assert info["is_free"] is True
        assert info["api_cost"] == 0.0
        assert len(info["agents"]) == 4
        assert len(info["supported_query_types"]) == 5
    
    def test_validate_system_setup_success(self, mock_system):
        """Test successful system setup validation."""
        # Mock all agent validation methods to return True
        mock_system.retrieval_agent.validate_retrieval_setup = Mock(return_value=True)
        mock_system.explainer_agent.validate_explainer_setup = Mock(return_value=True)
        mock_system.dependency_agent.validate_mapper_setup = Mock(return_value=True)
        mock_system.doc_agent.validate_generator_setup = Mock(return_value=True)
        
        # Mock process_query to return valid result
        mock_system.process_query = Mock(return_value={"response": "test"})
        
        result = mock_system.validate_system_setup()
        assert result is True
    
    def test_validate_system_setup_failure(self, mock_system):
        """Test system setup validation failure."""
        # Mock retrieval agent validation to fail
        mock_system.retrieval_agent.validate_retrieval_setup = Mock(return_value=False)
        
        result = mock_system.validate_system_setup()
        assert result is False