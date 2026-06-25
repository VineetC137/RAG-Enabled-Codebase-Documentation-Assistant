"""
Unit tests for CodeChunk dataclass.
"""

import pytest
from src.rag_assistant.models import CodeChunk


def test_code_chunk_valid_creation():
    """Test creating a valid CodeChunk."""
    chunk = CodeChunk(
        content="def hello():\n    print('Hello')",
        metadata={
            "file_path": "test.py",
            "node_type": "function",
            "name": "hello",
            "line_range": (1, 2)
        },
        chunk_id="chunk_001"
    )
    
    assert chunk.content == "def hello():\n    print('Hello')"
    assert chunk.metadata["file_path"] == "test.py"
    assert chunk.chunk_id == "chunk_001"
    assert chunk.embedding is None


def test_code_chunk_with_embedding():
    """Test creating a CodeChunk with embedding."""
    chunk = CodeChunk(
        content="def hello():\n    print('Hello')",
        metadata={
            "file_path": "test.py",
            "node_type": "function",
            "name": "hello"
        },
        chunk_id="chunk_001",
        embedding=[0.1, 0.2, 0.3]
    )
    
    assert chunk.embedding == [0.1, 0.2, 0.3]


def test_code_chunk_empty_content():
    """Test that empty content raises ValueError."""
    with pytest.raises(ValueError, match="content must be a non-empty string"):
        CodeChunk(
            content="",
            metadata={
                "file_path": "test.py",
                "node_type": "function",
                "name": "hello"
            },
            chunk_id="chunk_001"
        )


def test_code_chunk_whitespace_content():
    """Test that whitespace-only content raises ValueError."""
    with pytest.raises(ValueError, match="content must be a non-empty string"):
        CodeChunk(
            content="   \n  ",
            metadata={
                "file_path": "test.py",
                "node_type": "function",
                "name": "hello"
            },
            chunk_id="chunk_001"
        )


def test_code_chunk_empty_chunk_id():
    """Test that empty chunk_id raises ValueError."""
    with pytest.raises(ValueError, match="chunk_id must be a non-empty string"):
        CodeChunk(
            content="def hello(): pass",
            metadata={
                "file_path": "test.py",
                "node_type": "function",
                "name": "hello"
            },
            chunk_id=""
        )


def test_code_chunk_missing_metadata_field():
    """Test that missing required metadata field raises ValueError."""
    with pytest.raises(ValueError, match="metadata must contain required fields"):
        CodeChunk(
            content="def hello(): pass",
            metadata={
                "file_path": "test.py",
                "node_type": "function"
                # Missing 'name' field
            },
            chunk_id="chunk_001"
        )


def test_code_chunk_empty_metadata_field():
    """Test that empty required metadata field raises ValueError."""
    with pytest.raises(ValueError, match="metadata field 'name' must be non-empty"):
        CodeChunk(
            content="def hello(): pass",
            metadata={
                "file_path": "test.py",
                "node_type": "function",
                "name": ""
            },
            chunk_id="chunk_001"
        )


def test_code_chunk_invalid_embedding_type():
    """Test that non-list embedding raises ValueError."""
    with pytest.raises(ValueError, match="embedding must be a list of floats or None"):
        CodeChunk(
            content="def hello(): pass",
            metadata={
                "file_path": "test.py",
                "node_type": "function",
                "name": "hello"
            },
            chunk_id="chunk_001",
            embedding="not a list"
        )


def test_code_chunk_invalid_embedding_values():
    """Test that embedding with non-numeric values raises ValueError."""
    with pytest.raises(ValueError, match="embedding must contain only numeric values"):
        CodeChunk(
            content="def hello(): pass",
            metadata={
                "file_path": "test.py",
                "node_type": "function",
                "name": "hello"
            },
            chunk_id="chunk_001",
            embedding=[0.1, "invalid", 0.3]
        )


def test_code_chunk_extra_metadata_fields():
    """Test that extra metadata fields are allowed."""
    chunk = CodeChunk(
        content="def hello(): pass",
        metadata={
            "file_path": "test.py",
            "node_type": "function",
            "name": "hello",
            "line_range": (1, 1),
            "extra_field": "extra_value"
        },
        chunk_id="chunk_001"
    )
    
    assert chunk.metadata["extra_field"] == "extra_value"
