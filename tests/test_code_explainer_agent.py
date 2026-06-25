"""
Unit tests for CodeExplainerAgent.

Tests the code explanation functionality including prompt construction,
LLM generation, error handling, and response formatting.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import List

from src.rag_assistant.agents.code_explainer_agent import CodeExplainerAgent
from src.rag_assistant.models import CodeChunk, AgentState, create_agent_state


class TestCodeExplainerAgent:
    """Test cases for CodeExplainerAgent class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock Ollama to avoid actual model loading during tests
        with patch('src.rag_assistant.agents.code_explainer_agent.Ollama') as mock_ollama_class:
            # Create mock LLM instance
            self.mock_llm = Mock()
            self.mock_llm.invoke.return_value = "Test explanation response"
            mock_ollama_class.return_value = self.mock_llm
            
            # Create agent instance
            self.agent = CodeExplainerAgent(model_name="codellama")
            
            # Reset mock call count after initialization (which calls _validate_model_availability)
            self.mock_llm.invoke.reset_mock()
    
    def test_init_success(self):
        """Test successful initialization of CodeExplainerAgent."""
        with patch('src.rag_assistant.agents.code_explainer_agent.Ollama') as mock_ollama_class:
            mock_llm = Mock()
            mock_llm.invoke.return_value = "Hello response"
            mock_ollama_class.return_value = mock_llm
            
            agent = CodeExplainerAgent(model_name="codellama")
            
            assert agent.model_name == "codellama"
            assert agent.llm == mock_llm
            
            # Verify Ollama was initialized with correct parameters
            mock_ollama_class.assert_called_once_with(
                model="codellama",
                temperature=0.1,
                top_p=0.9,
                num_predict=2048,
                stop=["</explanation>", "Human:", "User:"]
            )
    
    def test_init_invalid_model_name(self):
        """Test initialization with invalid model name."""
        with pytest.raises(ValueError, match="model_name must be a non-empty string"):
            CodeExplainerAgent(model_name="")
        
        with pytest.raises(ValueError, match="model_name must be a non-empty string"):
            CodeExplainerAgent(model_name=None)
    
    def test_init_unsupported_model_warning(self):
        """Test initialization with unsupported model shows warning."""
        with patch('src.rag_assistant.agents.code_explainer_agent.Ollama') as mock_ollama_class:
            mock_llm = Mock()
            mock_llm.invoke.return_value = "Hello response"
            mock_ollama_class.return_value = mock_llm
            
            with patch('src.rag_assistant.agents.code_explainer_agent.logger') as mock_logger:
                agent = CodeExplainerAgent(model_name="unsupported_model")
                
                # Should log warning for unsupported model
                mock_logger.warning.assert_called_once()
                assert "not in recommended list" in str(mock_logger.warning.call_args)
    
    def test_init_ollama_failure(self):
        """Test initialization failure when Ollama is not available."""
        with patch('src.rag_assistant.agents.code_explainer_agent.Ollama') as mock_ollama_class:
            mock_ollama_class.side_effect = Exception("Ollama not available")
            
            with pytest.raises(RuntimeError, match="Could not initialize Ollama model"):
                CodeExplainerAgent(model_name="codellama")
    
    def test_explain_success(self):
        """Test successful code explanation."""
        # Setup test data
        query = "How does this authentication function work?"
        chunks = [
            CodeChunk(
                content="def authenticate(user, password):\n    return check_password(user, password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "authenticate",
                    "line_range": "10-12"
                },
                chunk_id="chunk_1"
            )
        ]
        state = create_agent_state(
            query=query,
            query_type="explanation",
            retrieved_chunks=chunks
        )
        
        # Mock LLM response
        self.mock_llm.invoke.return_value = "This function authenticates a user by checking their password."
        
        # Execute explanation
        result_state = self.agent.explain(state)
        
        # Verify LLM was called
        self.mock_llm.invoke.assert_called_once()
        
        # Verify result
        assert "response" in result_state
        assert "This function authenticates" in result_state["response"]
        assert "Code References:" in result_state["response"]
        assert "auth.py:authenticate (lines 10-12)" in result_state["response"]
        
        # Verify metadata
        assert "explanation_info" in result_state["metadata"]
        assert result_state["metadata"]["explanation_info"]["model_used"] == "codellama"
        assert result_state["metadata"]["explanation_info"]["chunks_processed"] == 1
    
    def test_explain_invalid_state(self):
        """Test explanation with invalid state."""
        with pytest.raises(ValueError, match="state must be a dictionary"):
            self.agent.explain("invalid_state")
    
    def test_explain_missing_query(self):
        """Test explanation with missing query in state."""
        state = {"query_type": "explanation", "retrieved_chunks": []}
        
        with pytest.raises(ValueError, match="state must contain a non-empty 'query' field"):
            self.agent.explain(state)
    
    def test_explain_empty_query(self):
        """Test explanation with empty query."""
        state = {
            "query": "",
            "query_type": "explanation",
            "retrieved_chunks": []
        }
        
        with pytest.raises(ValueError, match="state must contain a non-empty 'query' field"):
            self.agent.explain(state)
    
    def test_explain_invalid_chunks(self):
        """Test explanation with invalid retrieved_chunks."""
        state = {
            "query": "test query",
            "query_type": "explanation",
            "retrieved_chunks": "not_a_list"
        }
        
        with pytest.raises(ValueError, match="retrieved_chunks must be a list"):
            self.agent.explain(state)
    
    def test_explain_no_chunks(self):
        """Test explanation when no chunks are provided."""
        query = "How does this work?"
        state = create_agent_state(
            query=query,
            query_type="explanation",
            retrieved_chunks=[]
        )
        
        # Execute explanation
        result_state = self.agent.explain(state)
        
        # Verify response for no chunks
        assert "couldn't find any relevant code chunks" in result_state["response"]
        assert result_state["metadata"]["explanation_status"] == "no_chunks_found"
    
    def test_explain_llm_exception(self):
        """Test explanation handles LLM exceptions gracefully."""
        query = "How does this work?"
        chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test",
                    "line_range": "1-1"
                },
                chunk_id="chunk_1"
            )
        ]
        state = create_agent_state(
            query=query,
            query_type="explanation",
            retrieved_chunks=chunks
        )
        
        # Mock LLM exception
        self.mock_llm.invoke.side_effect = Exception("LLM failed")
        
        # Execute explanation
        result_state = self.agent.explain(state)
        
        # Verify error handling
        assert "encountered an error" in result_state["response"]
        assert "explanation_error" in result_state["metadata"]
        assert "LLM failed" in result_state["metadata"]["explanation_error"]
    
    def test_build_prompt_success(self):
        """Test successful prompt construction."""
        query = "How does authentication work?"
        chunks = [
            CodeChunk(
                content="def authenticate(user, password):\n    return check_password(user, password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "authenticate",
                    "line_range": "10-12"
                },
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="def check_password(user, password):\n    return user.password == hash(password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "check_password",
                    "line_range": "5-6"
                },
                chunk_id="chunk_2"
            )
        ]
        
        prompt = self.agent.build_prompt(query, chunks)
        
        # Verify prompt structure
        assert "You are a helpful code explanation assistant" in prompt
        assert "How does authentication work?" in prompt
        assert "Code Chunk 1:" in prompt
        assert "Code Chunk 2:" in prompt
        assert "File: auth.py" in prompt
        assert "Name: authenticate" in prompt
        assert "Type: function" in prompt
        assert "Lines: 10-12" in prompt
        assert "def authenticate(user, password):" in prompt
        assert "def check_password(user, password):" in prompt
    
    def test_build_prompt_empty_query(self):
        """Test prompt construction with empty query."""
        chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test",
                    "line_range": "1-1"
                },
                chunk_id="chunk_1"
            )
        ]
        
        with pytest.raises(ValueError, match="query must be non-empty"):
            self.agent.build_prompt("", chunks)
    
    def test_build_prompt_empty_chunks(self):
        """Test prompt construction with empty chunks."""
        with pytest.raises(ValueError, match="chunks list cannot be empty"):
            self.agent.build_prompt("test query", [])
    
    def test_generate_with_retry_success_first_attempt(self):
        """Test successful LLM generation on first attempt."""
        prompt = "Test prompt"
        self.mock_llm.invoke.return_value = "Generated explanation"
        
        result = self.agent._generate_with_retry(prompt)
        
        assert result == "Generated explanation"
        self.mock_llm.invoke.assert_called_once_with(prompt)
    
    def test_generate_with_retry_success_after_retry(self):
        """Test successful LLM generation after retry."""
        prompt = "Test prompt"
        
        # First call fails, second succeeds
        self.mock_llm.invoke.side_effect = [
            Exception("First attempt failed"),
            "Generated explanation"
        ]
        
        result = self.agent._generate_with_retry(prompt, max_retries=2)
        
        assert result == "Generated explanation"
        assert self.mock_llm.invoke.call_count == 2
    
    def test_generate_with_retry_all_attempts_fail(self):
        """Test LLM generation when all retry attempts fail."""
        prompt = "Test prompt"
        self.mock_llm.invoke.side_effect = Exception("LLM failed")
        
        with pytest.raises(RuntimeError, match="Failed to generate explanation after 3 attempts"):
            self.agent._generate_with_retry(prompt, max_retries=3)
        
        assert self.mock_llm.invoke.call_count == 3
    
    def test_generate_with_retry_empty_response(self):
        """Test LLM generation with empty response."""
        prompt = "Test prompt"
        self.mock_llm.invoke.return_value = ""
        
        with pytest.raises(RuntimeError, match="Failed to generate explanation"):
            self.agent._generate_with_retry(prompt, max_retries=1)
    
    def test_reduce_prompt_size(self):
        """Test prompt size reduction."""
        original_prompt = """Instructions here
```
line 1
line 2
line 3
line 4
line 5
line 6
line 7
line 8
line 9
line 10
line 11
line 12
line 13
line 14
line 15
line 16
line 17
line 18
line 19
line 20
line 21
line 22
line 23
line 24
line 25
```
More instructions"""
        
        reduced = self.agent._reduce_prompt_size(original_prompt)
        
        # Should truncate code after 20 lines
        assert "line 20" in reduced
        assert "line 25" not in reduced
        assert "... (code truncated for brevity) ..." in reduced
    
    def test_format_response_with_references(self):
        """Test response formatting with code references."""
        explanation = "This function does authentication."
        chunks = [
            CodeChunk(
                content="def authenticate(): pass",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "authenticate",
                    "line_range": "10-12"
                },
                chunk_id="chunk_1"
            ),
            CodeChunk(
                content="class User: pass",
                metadata={
                    "file_path": "models.py",
                    "node_type": "class",
                    "name": "User",
                    "line_range": "5-8"
                },
                chunk_id="chunk_2"
            )
        ]
        
        formatted = self.agent._format_response_with_references(explanation, chunks)
        
        assert "This function does authentication." in formatted
        assert "**Code References:**" in formatted
        assert "- auth.py:authenticate (lines 10-12)" in formatted
        assert "- models.py:User (lines 5-8)" in formatted
    
    def test_format_response_empty_explanation(self):
        """Test formatting with empty explanation."""
        chunks = [
            CodeChunk(
                content="def test(): pass",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test",
                    "line_range": "1-1"
                },
                chunk_id="chunk_1"
            )
        ]
        
        formatted = self.agent._format_response_with_references("", chunks)
        assert formatted == ""
    
    def test_format_response_no_chunks(self):
        """Test formatting with no chunks."""
        explanation = "Test explanation"
        
        formatted = self.agent._format_response_with_references(explanation, [])
        assert formatted == "Test explanation"
    
    def test_validate_model_availability_success(self):
        """Test successful model validation."""
        self.mock_llm.invoke.return_value = "Hello response"
        
        # Should not raise exception
        self.agent._validate_model_availability()
        
        self.mock_llm.invoke.assert_called_with("Hello")
    
    def test_validate_model_availability_failure(self):
        """Test model validation failure."""
        self.mock_llm.invoke.side_effect = Exception("Model not available")
        
        with pytest.raises(RuntimeError, match="Ollama model 'codellama' is not available"):
            self.agent._validate_model_availability()
    
    def test_validate_model_availability_empty_response(self):
        """Test model validation with empty response."""
        self.mock_llm.invoke.return_value = ""
        
        with pytest.raises(RuntimeError, match="Ollama model 'codellama' is not available"):
            self.agent._validate_model_availability()
    
    def test_get_model_info(self):
        """Test getting model information."""
        info = self.agent.get_model_info()
        
        expected = {
            "model_name": "codellama",
            "model_type": "ollama",
            "is_local": True,
            "is_free": True,
            "api_cost": 0.0
        }
        
        assert info == expected
    
    def test_validate_explainer_setup_success(self):
        """Test successful explainer setup validation."""
        self.mock_llm.invoke.return_value = "Hello response"
        
        result = self.agent.validate_explainer_setup()
        
        assert result is True
    
    def test_validate_explainer_setup_failure(self):
        """Test explainer setup validation failure."""
        self.mock_llm.invoke.side_effect = Exception("Setup failed")
        
        result = self.agent.validate_explainer_setup()
        
        assert result is False


if __name__ == "__main__":
    pytest.main([__file__])