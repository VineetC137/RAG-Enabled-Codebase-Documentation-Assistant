"""
Tests for DocumentationGeneratorAgent class.

This module contains comprehensive tests for the DocumentationGeneratorAgent,
including unit tests for docstring generation, module summaries, and README generation.
"""

import pytest
from unittest.mock import Mock, patch
from typing import Dict, List

from src.rag_assistant.agents.documentation_generator_agent import DocumentationGeneratorAgent
from src.rag_assistant.models import CodeChunk, AgentState


class TestDocumentationGeneratorAgent:
    """Test cases for DocumentationGeneratorAgent class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock Ollama to avoid actual model loading during tests
        with patch('src.rag_assistant.agents.documentation_generator_agent.Ollama') as mock_ollama_class:
            # Create mock LLM instance
            self.mock_llm = Mock()
            self.mock_llm.invoke.return_value = "Test documentation response"
            mock_ollama_class.return_value = self.mock_llm
            
            # Create agent instance
            self.agent = DocumentationGeneratorAgent(model_name="codellama")
            
            # Reset mock call count after initialization
            self.mock_llm.invoke.reset_mock()
    
    def test_init_success(self):
        """Test successful initialization."""
        with patch('src.rag_assistant.agents.documentation_generator_agent.Ollama') as mock_ollama_class:
            mock_llm = Mock()
            mock_llm.invoke.return_value = "Test response"
            mock_ollama_class.return_value = mock_llm
            
            agent = DocumentationGeneratorAgent(model_name="codellama")
            
            assert agent.model_name == "codellama"
            assert hasattr(agent, 'generate')
            assert hasattr(agent, 'generate_docstring')
            assert hasattr(agent, 'generate_module_summary')
            assert hasattr(agent, 'generate_readme')
    
    def test_init_invalid_model_name(self):
        """Test initialization with invalid model name."""
        with pytest.raises(ValueError, match="model_name must be a non-empty string"):
            DocumentationGeneratorAgent(model_name="")
        
        with pytest.raises(ValueError, match="model_name must be a non-empty string"):
            DocumentationGeneratorAgent(model_name=None)
    
    def test_init_unsupported_model_warning(self):
        """Test initialization with unsupported model shows warning."""
        with patch('src.rag_assistant.agents.documentation_generator_agent.Ollama') as mock_ollama_class:
            mock_llm = Mock()
            mock_llm.invoke.return_value = "Test response"
            mock_ollama_class.return_value = mock_llm
            
            with patch('src.rag_assistant.agents.documentation_generator_agent.logger') as mock_logger:
                agent = DocumentationGeneratorAgent(model_name="unsupported_model")
                
                # Should log a warning about unsupported model
                mock_logger.warning.assert_called()
                assert agent.model_name == "unsupported_model"
    
    def test_generate_success_docstring(self):
        """Test successful documentation generation for docstring type."""
        # Create test chunks
        chunks = [
            CodeChunk(
                content="def test_function(param1, param2):\n    return param1 + param2",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test_function",
                    "line_range": "1-2"
                },
                chunk_id="chunk1"
            )
        ]
        
        state = {
            "query": "Generate docstring for this function",
            "query_type": "docstring",
            "retrieved_chunks": chunks
        }
        
        result = self.agent.generate(state)
        
        # Verify result structure
        assert isinstance(result, dict)
        assert "response" in result
        assert "metadata" in result
        assert "documentation_info" in result["metadata"]
        
        # Verify LLM was called
        self.mock_llm.invoke.assert_called_once()
        
        # Verify metadata
        doc_info = result["metadata"]["documentation_info"]
        assert doc_info["model_used"] == "codellama"
        assert doc_info["query_type"] == "docstring"
        assert doc_info["chunks_processed"] == 1
    
    def test_generate_success_summary(self):
        """Test successful documentation generation for summary type."""
        chunks = [
            CodeChunk(
                content="class TestClass:\n    def method(self):\n        pass",
                metadata={
                    "file_path": "module.py",
                    "node_type": "class",
                    "name": "TestClass",
                    "line_range": "1-3"
                },
                chunk_id="chunk1"
            )
        ]
        
        state = {
            "query": "Generate module summary",
            "query_type": "summary",
            "retrieved_chunks": chunks
        }
        
        result = self.agent.generate(state)
        
        assert result["metadata"]["documentation_info"]["query_type"] == "summary"
        self.mock_llm.invoke.assert_called_once()
    
    def test_generate_success_readme(self):
        """Test successful documentation generation for README type."""
        chunks = [
            CodeChunk(
                content="def main():\n    print('Hello World')",
                metadata={
                    "file_path": "main.py",
                    "node_type": "function",
                    "name": "main",
                    "line_range": "1-2"
                },
                chunk_id="chunk1"
            )
        ]
        
        state = {
            "query": "Generate README file",
            "query_type": "readme",
            "retrieved_chunks": chunks
        }
        
        result = self.agent.generate(state)
        
        assert result["metadata"]["documentation_info"]["query_type"] == "readme"
        self.mock_llm.invoke.assert_called_once()
    
    def test_generate_invalid_state(self):
        """Test generate with invalid state."""
        with pytest.raises(ValueError, match="state must be a dictionary"):
            self.agent.generate("invalid")
    
    def test_generate_missing_query(self):
        """Test generate with missing query."""
        state = {"retrieved_chunks": []}
        
        with pytest.raises(ValueError, match="state must contain a non-empty 'query' field"):
            self.agent.generate(state)
    
    def test_generate_empty_query(self):
        """Test generate with empty query."""
        state = {
            "query": "",
            "retrieved_chunks": []
        }
        
        with pytest.raises(ValueError, match="state must contain a non-empty 'query' field"):
            self.agent.generate(state)
    
    def test_generate_invalid_chunks(self):
        """Test generate with invalid chunks."""
        state = {
            "query": "test query",
            "retrieved_chunks": "invalid"
        }
        
        with pytest.raises(ValueError, match="retrieved_chunks must be a list"):
            self.agent.generate(state)
    
    def test_generate_no_chunks(self):
        """Test generate with no chunks."""
        state = {
            "query": "test query",
            "query_type": "docstring",
            "retrieved_chunks": []
        }
        
        result = self.agent.generate(state)
        
        assert "couldn't find any relevant code chunks" in result["response"]
        assert result["metadata"]["documentation_status"] == "no_chunks_found"
    
    def test_generate_unknown_query_type(self):
        """Test generate with unknown query type defaults to docstring."""
        chunks = [
            CodeChunk(
                content="def test():\n    pass",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test",
                    "line_range": "1-2"
                },
                chunk_id="chunk1"
            )
        ]
        
        state = {
            "query": "test query",
            "query_type": "unknown_type",
            "retrieved_chunks": chunks
        }
        
        result = self.agent.generate(state)
        
        # Should default to docstring generation
        self.mock_llm.invoke.assert_called_once()
        assert isinstance(result["response"], str)
    
    def test_generate_docstring_success(self):
        """Test successful docstring generation."""
        chunks = [
            CodeChunk(
                content="def add_numbers(a, b):\n    return a + b",
                metadata={
                    "file_path": "math_utils.py",
                    "node_type": "function",
                    "name": "add_numbers",
                    "line_range": "1-2"
                },
                chunk_id="chunk1"
            )
        ]
        
        result = self.agent.generate_docstring("Generate docstring", chunks)
        
        assert isinstance(result, str)
        assert result == "Test documentation response"
        self.mock_llm.invoke.assert_called_once()
    
    def test_generate_docstring_empty_chunks(self):
        """Test docstring generation with empty chunks."""
        result = self.agent.generate_docstring("Generate docstring", [])
        
        assert "No code chunks available" in result
        self.mock_llm.invoke.assert_not_called()
    
    def test_generate_module_summary_success(self):
        """Test successful module summary generation."""
        chunks = [
            CodeChunk(
                content="class Calculator:\n    def add(self, a, b):\n        return a + b",
                metadata={
                    "file_path": "calculator.py",
                    "node_type": "class",
                    "name": "Calculator",
                    "line_range": "1-3"
                },
                chunk_id="chunk1"
            )
        ]
        
        result = self.agent.generate_module_summary("Summarize module", chunks)
        
        assert isinstance(result, str)
        assert result == "Test documentation response"
        self.mock_llm.invoke.assert_called_once()
    
    def test_generate_module_summary_empty_chunks(self):
        """Test module summary generation with empty chunks."""
        result = self.agent.generate_module_summary("Summarize module", [])
        
        assert "No code chunks available" in result
        self.mock_llm.invoke.assert_not_called()
    
    def test_generate_readme_success(self):
        """Test successful README generation."""
        chunks = [
            CodeChunk(
                content="def main():\n    app = create_app()\n    app.run()",
                metadata={
                    "file_path": "main.py",
                    "node_type": "function",
                    "name": "main",
                    "line_range": "1-3"
                },
                chunk_id="chunk1"
            )
        ]
        
        result = self.agent.generate_readme("Generate README", chunks)
        
        assert isinstance(result, str)
        assert result == "Test documentation response"
        self.mock_llm.invoke.assert_called_once()
    
    def test_generate_readme_empty_chunks(self):
        """Test README generation with empty chunks."""
        result = self.agent.generate_readme("Generate README", [])
        
        assert "No code chunks available" in result
        self.mock_llm.invoke.assert_not_called()
    
    def test_generate_llm_exception(self):
        """Test exception handling in generate method."""
        # Make LLM throw an exception
        self.mock_llm.invoke.side_effect = Exception("LLM error")
        
        chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test",
                    "line_range": "1-1"
                },
                chunk_id="chunk1"
            )
        ]
        
        state = {
            "query": "test query",
            "query_type": "docstring",
            "retrieved_chunks": chunks
        }
        
        result = self.agent.generate(state)
        
        # The error should be in the response (either from generate method or docstring method)
        assert "Error" in result["response"] or "error" in result["response"].lower()
        # Should have some metadata about the error
        assert "metadata" in result
    
    def test_get_model_info(self):
        """Test getting model information."""
        info = self.agent.get_model_info()
        
        assert info["model_name"] == "codellama"
        assert info["model_type"] == "ollama"
        assert info["is_local"] is True
        assert info["is_free"] is True
        assert info["api_cost"] == 0.0
    
    def test_validate_generator_setup_success(self):
        """Test successful generator setup validation."""
        result = self.agent.validate_generator_setup()
        assert result is True
    
    def test_validate_generator_setup_failure(self):
        """Test generator setup validation failure."""
        # Make docstring generation fail
        self.mock_llm.invoke.return_value = "Error: failed"
        
        result = self.agent.validate_generator_setup()
        assert result is False