"""
Unit tests for AgentState TypedDict and validation.
"""

import pytest
from src.rag_assistant.models import AgentState, validate_agent_state, create_agent_state, CodeChunk


def test_create_agent_state_with_valid_data():
    """Test creating AgentState with valid data."""
    state = create_agent_state(
        query="How does authentication work?",
        query_type="explanation"
    )
    
    assert state["query"] == "How does authentication work?"
    assert state["query_type"] == "explanation"
    assert state["retrieved_chunks"] == []
    assert state["dependencies"] == {}
    assert state["response"] == ""
    assert state["metadata"] == {}


def test_create_agent_state_with_all_fields():
    """Test creating AgentState with all fields populated."""
    chunk = CodeChunk(
        content="def test(): pass",
        metadata={"file_path": "test.py", "node_type": "function", "name": "test"},
        chunk_id="test-1"
    )
    
    state = create_agent_state(
        query="Explain this function",
        query_type="explanation",
        retrieved_chunks=[chunk],
        dependencies={"module_a": ["module_b"]},
        response="This is a test function",
        metadata={"source": "test"}
    )
    
    assert state["query"] == "Explain this function"
    assert state["query_type"] == "explanation"
    assert len(state["retrieved_chunks"]) == 1
    assert state["dependencies"] == {"module_a": ["module_b"]}
    assert state["response"] == "This is a test function"
    assert state["metadata"] == {"source": "test"}


def test_validate_agent_state_empty_query():
    """Test validation fails for empty query."""
    state: AgentState = {
        "query": "",
        "query_type": "explanation",
        "retrieved_chunks": [],
        "dependencies": {},
        "response": "",
        "metadata": {}
    }
    
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        validate_agent_state(state)


def test_validate_agent_state_whitespace_query():
    """Test validation fails for whitespace-only query."""
    state: AgentState = {
        "query": "   ",
        "query_type": "explanation",
        "retrieved_chunks": [],
        "dependencies": {},
        "response": "",
        "metadata": {}
    }
    
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        validate_agent_state(state)


def test_validate_agent_state_invalid_query_type():
    """Test validation fails for invalid query_type."""
    state: AgentState = {
        "query": "test query",
        "query_type": "invalid_type",
        "retrieved_chunks": [],
        "dependencies": {},
        "response": "",
        "metadata": {}
    }
    
    with pytest.raises(ValueError, match="query_type must be one of"):
        validate_agent_state(state)


def test_validate_agent_state_all_valid_query_types():
    """Test validation passes for all valid query types."""
    valid_types = ["explanation", "docstring", "summary", "readme", "dependency"]
    
    for query_type in valid_types:
        state: AgentState = {
            "query": "test query",
            "query_type": query_type,
            "retrieved_chunks": [],
            "dependencies": {},
            "response": "",
            "metadata": {}
        }
        # Should not raise
        validate_agent_state(state)


def test_validate_agent_state_invalid_retrieved_chunks_type():
    """Test validation fails when retrieved_chunks is not a list."""
    state: AgentState = {
        "query": "test query",
        "query_type": "explanation",
        "retrieved_chunks": "not a list",  # type: ignore
        "dependencies": {},
        "response": "",
        "metadata": {}
    }
    
    with pytest.raises(ValueError, match="retrieved_chunks must be a list"):
        validate_agent_state(state)


def test_validate_agent_state_invalid_dependencies_type():
    """Test validation fails when dependencies is not a dict."""
    state: AgentState = {
        "query": "test query",
        "query_type": "explanation",
        "retrieved_chunks": [],
        "dependencies": "not a dict",  # type: ignore
        "response": "",
        "metadata": {}
    }
    
    with pytest.raises(ValueError, match="dependencies must be a dictionary"):
        validate_agent_state(state)


def test_validate_agent_state_invalid_response_type():
    """Test validation fails when response is not a string."""
    state: AgentState = {
        "query": "test query",
        "query_type": "explanation",
        "retrieved_chunks": [],
        "dependencies": {},
        "response": 123,  # type: ignore
        "metadata": {}
    }
    
    with pytest.raises(ValueError, match="response must be a string"):
        validate_agent_state(state)


def test_validate_agent_state_invalid_metadata_type():
    """Test validation fails when metadata is not a dict."""
    state: AgentState = {
        "query": "test query",
        "query_type": "explanation",
        "retrieved_chunks": [],
        "dependencies": {},
        "response": "",
        "metadata": "not a dict"  # type: ignore
    }
    
    with pytest.raises(ValueError, match="metadata must be a dictionary"):
        validate_agent_state(state)


def test_create_agent_state_validates_on_creation():
    """Test that create_agent_state validates the state."""
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        create_agent_state(query="", query_type="explanation")
    
    with pytest.raises(ValueError, match="query_type must be one of"):
        create_agent_state(query="test", query_type="invalid")
