"""
Data models for the RAG-Enabled Codebase Documentation Assistant.

This module contains core data structures used throughout the system.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, TypedDict, Any
from datetime import datetime


@dataclass
class CodeNode:
    """
    Structured representation of a code element (function, class, method, module).
    
    Attributes:
        node_type: Type of code element ("function", "class", "method", "module", "variable")
        name: Name of the code element
        content: Full source code content of the element
        docstring: Docstring/documentation if present
        start_line: Starting line number in the source file
        end_line: Ending line number in the source file
        file_path: Path to the source file
        parent: Name of parent element (e.g., class name for methods)
        dependencies: List of imported modules and called functions
        language: Programming language (python, javascript, typescript, etc.)
    """
    node_type: str
    name: str
    content: str
    docstring: Optional[str]
    start_line: int
    end_line: int
    file_path: str
    parent: Optional[str]
    dependencies: List[str] = field(default_factory=list)
    language: str = "python"
    
    def __post_init__(self):
        """Validate CodeNode fields after initialization."""
        # Validate node_type
        allowed_node_types = {"function", "class", "method", "module", "variable"}
        if self.node_type not in allowed_node_types:
            raise ValueError(
                f"node_type must be one of {allowed_node_types}, got '{self.node_type}'"
            )
        
        # Validate name is non-empty
        if not self.name or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        
        # Validate start_line <= end_line
        if self.start_line > self.end_line:
            raise ValueError(
                f"start_line ({self.start_line}) must be <= end_line ({self.end_line})"
            )


@dataclass
class CodeChunk:
    """
    Semantically meaningful code segment with metadata and embedding.
    
    Attributes:
        content: Source code content of the chunk
        metadata: Dictionary containing file_path, node_type, name, line_range
        chunk_id: Unique identifier for the chunk
        embedding: Optional vector embedding for semantic search
    """
    content: str
    metadata: dict
    chunk_id: str
    embedding: Optional[List[float]] = None
    
    def __post_init__(self):
        """Validate CodeChunk fields after initialization."""
        # Validate content is non-empty
        if not self.content or not self.content.strip():
            raise ValueError("content must be a non-empty string")
        
        # Validate chunk_id is non-empty
        if not self.chunk_id or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string")
        
        # Validate metadata contains required fields
        required_fields = {"file_path", "node_type", "name"}
        missing_fields = required_fields - set(self.metadata.keys())
        if missing_fields:
            raise ValueError(
                f"metadata must contain required fields: {required_fields}, "
                f"missing: {missing_fields}"
            )
        
        # Validate required metadata fields are non-empty
        for field in required_fields:
            value = self.metadata.get(field)
            if not value or (isinstance(value, str) and not value.strip()):
                raise ValueError(f"metadata field '{field}' must be non-empty")
        
        # Validate embedding if present
        if self.embedding is not None:
            if not isinstance(self.embedding, list):
                raise ValueError("embedding must be a list of floats or None")
            if self.embedding and not all(isinstance(x, (int, float)) for x in self.embedding):
                raise ValueError("embedding must contain only numeric values")


class AgentState(TypedDict):
    """
    State object passed between agents in the multi-agent pipeline.
    
    Attributes:
        query: User's natural language question
        query_type: Classification of query ("explanation", "docstring", "summary", "readme", "dependency")
        retrieved_chunks: List of code chunks retrieved from vector database
        dependencies: Dictionary mapping module names to their dependencies
        response: Generated response text (populated by agents)
        metadata: Additional metadata about the query and response
    """
    query: str
    query_type: str
    retrieved_chunks: List['CodeChunk']
    dependencies: Dict[str, List[str]]
    response: str
    metadata: Dict[str, Any]


def validate_agent_state(state: AgentState) -> None:
    """
    Validate AgentState fields.
    
    Args:
        state: AgentState dictionary to validate
        
    Raises:
        ValueError: If validation fails
    """
    # Validate query is non-empty
    if not state.get("query") or not state["query"].strip():
        raise ValueError("query must be a non-empty string")
    
    # Validate query_type is in allowed values
    allowed_query_types = {"explanation", "docstring", "summary", "readme", "dependency"}
    query_type = state.get("query_type")
    if query_type not in allowed_query_types:
        raise ValueError(
            f"query_type must be one of {allowed_query_types}, got '{query_type}'"
        )
    
    # Validate retrieved_chunks is a list (can be empty)
    if not isinstance(state.get("retrieved_chunks"), list):
        raise ValueError("retrieved_chunks must be a list")
    
    # Validate dependencies is a dict
    if not isinstance(state.get("dependencies"), dict):
        raise ValueError("dependencies must be a dictionary")
    
    # Validate response is a string (can be empty)
    if not isinstance(state.get("response"), str):
        raise ValueError("response must be a string")
    
    # Validate metadata is a dict
    if not isinstance(state.get("metadata"), dict):
        raise ValueError("metadata must be a dictionary")


def create_agent_state(
    query: str,
    query_type: str,
    retrieved_chunks: Optional[List['CodeChunk']] = None,
    dependencies: Optional[Dict[str, List[str]]] = None,
    response: str = "",
    metadata: Optional[Dict[str, Any]] = None
) -> AgentState:
    """
    Create and validate an AgentState.
    
    Args:
        query: User's natural language question
        query_type: Classification of query
        retrieved_chunks: List of retrieved code chunks (defaults to empty list)
        dependencies: Dependency graph (defaults to empty dict)
        response: Generated response (defaults to empty string)
        metadata: Additional metadata (defaults to empty dict)
        
    Returns:
        Validated AgentState
        
    Raises:
        ValueError: If validation fails
    """
    state: AgentState = {
        "query": query,
        "query_type": query_type,
        "retrieved_chunks": retrieved_chunks if retrieved_chunks is not None else [],
        "dependencies": dependencies if dependencies is not None else {},
        "response": response,
        "metadata": metadata if metadata is not None else {}
    }
    
    validate_agent_state(state)
    return state


@dataclass
class IngestionStats:
    """
    Statistics tracking for codebase ingestion process.
    
    Attributes:
        total_files: Total number of files discovered for ingestion
        processed_files: Number of files successfully processed
        total_chunks: Total number of code chunks created
        total_embeddings: Total number of embeddings generated
        failed_files: List of file paths that failed to process
        start_time: Timestamp when ingestion started
        end_time: Timestamp when ingestion completed (None if in progress)
        status: Current status ("in_progress", "completed", "failed")
    """
    total_files: int
    processed_files: int
    total_chunks: int
    total_embeddings: int
    failed_files: List[str]
    start_time: datetime
    end_time: Optional[datetime]
    status: str
    
    def __post_init__(self):
        """Validate IngestionStats fields after initialization."""
        # Validate total_files >= processed_files
        if self.total_files < self.processed_files:
            raise ValueError(
                f"total_files ({self.total_files}) must be >= processed_files ({self.processed_files})"
            )
        
        # Validate total_chunks >= 0
        if self.total_chunks < 0:
            raise ValueError(f"total_chunks must be >= 0, got {self.total_chunks}")
        
        # Validate total_embeddings >= 0
        if self.total_embeddings < 0:
            raise ValueError(f"total_embeddings must be >= 0, got {self.total_embeddings}")
        
        # Validate status is in allowed values
        allowed_statuses = {"in_progress", "completed", "failed"}
        if self.status not in allowed_statuses:
            raise ValueError(
                f"status must be one of {allowed_statuses}, got '{self.status}'"
            )
        
        # Validate end_time is after start_time if present
        if self.end_time is not None and self.end_time < self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be after start_time ({self.start_time})"
            )
