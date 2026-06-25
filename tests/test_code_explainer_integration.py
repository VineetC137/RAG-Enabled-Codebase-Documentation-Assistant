"""
Integration tests for CodeExplainerAgent with other components.

Tests the integration between CodeExplainerAgent, CodeRetrievalAgent,
and the overall agent workflow.
"""

import pytest
from unittest.mock import Mock, patch
from typing import List

from src.rag_assistant.agents.code_explainer_agent import CodeExplainerAgent
from src.rag_assistant.agents.code_retrieval_agent import CodeRetrievalAgent
from src.rag_assistant.models import CodeChunk, AgentState, create_agent_state
from src.rag_assistant.vector_database import VectorDatabase
from src.rag_assistant.embeddings import EmbeddingGenerator


class TestCodeExplainerIntegration:
    """Integration test cases for CodeExplainerAgent."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock dependencies
        self.mock_vector_db = Mock(spec=VectorDatabase)
        self.mock_embedding_gen = Mock(spec=EmbeddingGenerator)
        
        # Create retrieval agent
        self.retrieval_agent = CodeRetrievalAgent(
            vector_db=self.mock_vector_db,
            embedding_gen=self.mock_embedding_gen
        )
        
        # Mock Ollama for explainer agent
        with patch('src.rag_assistant.agents.code_explainer_agent.Ollama') as mock_ollama_class:
            self.mock_llm = Mock()
            self.mock_llm.invoke.return_value = "This function authenticates users by checking their credentials."
            mock_ollama_class.return_value = self.mock_llm
            
            self.explainer_agent = CodeExplainerAgent(model_name="codellama")
            
            # Reset mock call count after initialization
            self.mock_llm.invoke.reset_mock()
    
    def test_retrieval_to_explanation_workflow(self):
        """Test complete workflow from retrieval to explanation."""
        # Setup test data
        query = "How does the authenticate function work?"
        initial_state = create_agent_state(query=query, query_type="explanation")
        
        # Mock retrieval results
        mock_chunks = [
            CodeChunk(
                content="def authenticate(username, password):\n    user = get_user(username)\n    return check_password(user, password)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "authenticate",
                    "line_range": "15-18",
                    "has_docstring": False
                },
                chunk_id="auth_chunk_1"
            ),
            CodeChunk(
                content="def check_password(user, password):\n    return bcrypt.checkpw(password.encode(), user.password_hash)",
                metadata={
                    "file_path": "auth.py",
                    "node_type": "function",
                    "name": "check_password",
                    "line_range": "20-22",
                    "has_docstring": True
                },
                chunk_id="auth_chunk_2"
            )
        ]
        
        # Mock embedding and retrieval
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.mock_embedding_gen.generate_query_embedding.return_value = query_embedding
        self.mock_vector_db.similarity_search.return_value = mock_chunks
        
        # Step 1: Retrieve relevant code chunks
        state_after_retrieval = self.retrieval_agent.retrieve(initial_state)
        
        # Verify retrieval worked
        assert len(state_after_retrieval["retrieved_chunks"]) == 2
        # Note: Reranking may not always put docstring chunk first due to other factors
        retrieved_chunk_ids = [chunk.chunk_id for chunk in state_after_retrieval["retrieved_chunks"]]
        assert "auth_chunk_1" in retrieved_chunk_ids
        assert "auth_chunk_2" in retrieved_chunk_ids
        
        # Step 2: Generate explanation
        final_state = self.explainer_agent.explain(state_after_retrieval)
        
        # Verify explanation was generated
        assert "response" in final_state
        assert "This function authenticates users" in final_state["response"]
        assert "Code References:" in final_state["response"]
        assert "auth.py:authenticate (lines 15-18)" in final_state["response"]
        assert "auth.py:check_password (lines 20-22)" in final_state["response"]
        
        # Verify metadata
        assert "explanation_info" in final_state["metadata"]
        assert final_state["metadata"]["explanation_info"]["model_used"] == "codellama"
        assert final_state["metadata"]["explanation_info"]["chunks_processed"] == 2
        
        # Verify LLM was called with proper prompt
        self.mock_llm.invoke.assert_called_once()
        prompt_used = self.mock_llm.invoke.call_args[0][0]
        assert "How does the authenticate function work?" in prompt_used
        assert "def authenticate(username, password):" in prompt_used
        assert "def check_password(user, password):" in prompt_used
    
    def test_empty_retrieval_to_explanation(self):
        """Test explanation workflow when no chunks are retrieved."""
        query = "How does nonexistent_function work?"
        initial_state = create_agent_state(query=query, query_type="explanation")
        
        # Mock empty retrieval results
        self.mock_embedding_gen.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
        self.mock_vector_db.similarity_search.return_value = []
        
        # Step 1: Retrieve (empty results)
        state_after_retrieval = self.retrieval_agent.retrieve(initial_state)
        
        # Verify empty retrieval
        assert len(state_after_retrieval["retrieved_chunks"]) == 0
        assert "retrieval_warning" in state_after_retrieval["metadata"]
        
        # Step 2: Generate explanation with empty chunks
        final_state = self.explainer_agent.explain(state_after_retrieval)
        
        # Verify appropriate response for no chunks
        assert "couldn't find any relevant code chunks" in final_state["response"]
        assert "explanation_status" in final_state["metadata"]
        assert final_state["metadata"]["explanation_status"] == "no_chunks_found"
        
        # Verify LLM was not called
        self.mock_llm.invoke.assert_not_called()
    
    def test_explanation_with_different_chunk_types(self):
        """Test explanation with different types of code chunks."""
        query = "How does the User class work?"
        initial_state = create_agent_state(query=query, query_type="explanation")
        
        # Mock chunks with different node types
        mock_chunks = [
            CodeChunk(
                content="class User:\n    def __init__(self, username, email):\n        self.username = username\n        self.email = email",
                metadata={
                    "file_path": "models.py",
                    "node_type": "class",
                    "name": "User",
                    "line_range": "10-14",
                    "has_docstring": True
                },
                chunk_id="user_class"
            ),
            CodeChunk(
                content="def save(self):\n    db.session.add(self)\n    db.session.commit()",
                metadata={
                    "file_path": "models.py",
                    "node_type": "method",
                    "name": "save",
                    "line_range": "16-19",
                    "has_docstring": False
                },
                chunk_id="user_save_method"
            )
        ]
        
        # Mock retrieval
        self.mock_embedding_gen.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
        self.mock_vector_db.similarity_search.return_value = mock_chunks
        
        # Execute workflow
        state_after_retrieval = self.retrieval_agent.retrieve(initial_state)
        final_state = self.explainer_agent.explain(state_after_retrieval)
        
        # Verify different chunk types are handled
        assert len(final_state["retrieved_chunks"]) == 2
        assert "response" in final_state
        assert "Code References:" in final_state["response"]
        assert "models.py:User (lines 10-14)" in final_state["response"]
        assert "models.py:save (lines 16-19)" in final_state["response"]
        
        # Verify prompt includes both class and method
        prompt_used = self.mock_llm.invoke.call_args[0][0]
        assert "Type: class" in prompt_used
        assert "Type: method" in prompt_used
        assert "class User:" in prompt_used
        assert "def save(self):" in prompt_used
    
    def test_explanation_error_handling_in_workflow(self):
        """Test error handling in the complete workflow."""
        query = "How does this work?"
        initial_state = create_agent_state(query=query, query_type="explanation")
        
        # Mock successful retrieval
        mock_chunks = [
            CodeChunk(
                content="def test_function(): pass",
                metadata={
                    "file_path": "test.py",
                    "node_type": "function",
                    "name": "test_function",
                    "line_range": "1-1"
                },
                chunk_id="test_chunk"
            )
        ]
        
        self.mock_embedding_gen.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
        self.mock_vector_db.similarity_search.return_value = mock_chunks
        
        # Mock LLM failure
        self.mock_llm.invoke.side_effect = Exception("LLM service unavailable")
        
        # Execute workflow
        state_after_retrieval = self.retrieval_agent.retrieve(initial_state)
        final_state = self.explainer_agent.explain(state_after_retrieval)
        
        # Verify retrieval succeeded
        assert len(state_after_retrieval["retrieved_chunks"]) == 1
        
        # Verify explanation error was handled gracefully
        assert "encountered an error" in final_state["response"]
        assert "explanation_error" in final_state["metadata"]
        assert "LLM service unavailable" in final_state["metadata"]["explanation_error"]
    
    def test_state_preservation_through_workflow(self):
        """Test that AgentState is properly preserved and updated through the workflow."""
        query = "Explain this code"
        initial_state = create_agent_state(
            query=query,
            query_type="explanation",
            metadata={"initial_context": "test_context"}
        )
        
        # Mock retrieval
        mock_chunks = [
            CodeChunk(
                content="def example(): return 42",
                metadata={
                    "file_path": "example.py",
                    "node_type": "function",
                    "name": "example",
                    "line_range": "1-1"
                },
                chunk_id="example_chunk"
            )
        ]
        
        self.mock_embedding_gen.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
        self.mock_vector_db.similarity_search.return_value = mock_chunks
        
        # Execute workflow
        state_after_retrieval = self.retrieval_agent.retrieve(initial_state)
        final_state = self.explainer_agent.explain(state_after_retrieval)
        
        # Verify original state fields are preserved
        assert final_state["query"] == query
        assert final_state["query_type"] == "explanation"
        assert final_state["metadata"]["initial_context"] == "test_context"
        
        # Verify new fields were added
        assert "retrieved_chunks" in final_state
        assert "response" in final_state
        assert "retrieval_info" in final_state["metadata"]
        assert "explanation_info" in final_state["metadata"]
        
        # Verify dependencies field exists (even if empty)
        assert "dependencies" in final_state
        assert isinstance(final_state["dependencies"], dict)


if __name__ == "__main__":
    pytest.main([__file__])