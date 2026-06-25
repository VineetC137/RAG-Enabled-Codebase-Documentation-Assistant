"""
RAG-Enabled Codebase Documentation Assistant

A 100% FREE and open-source system for understanding, documenting, and navigating
codebases using Retrieval-Augmented Generation (RAG) technology.

All processing happens locally with zero API costs.
"""

from .models import CodeNode, CodeChunk, AgentState, IngestionStats
from .parser import CodeParser
from .chunking import ChunkingEngine
from .embeddings import EmbeddingGenerator
from .vector_database import VectorDatabase, DatabaseConnectionError
from .ingestion import IngestionPipeline
from .query_classifier import classify_query_type
from .multi_agent_system import MultiAgentSystem
from .security import validate_file_path, validate_file_paths, sanitize_query, SecurityError

__version__ = "0.1.0"
__author__ = "Your Name"
__license__ = "MIT"

__all__ = [
    "CodeNode",
    "CodeChunk",
    "AgentState",
    "IngestionStats",
    "CodeParser",
    "ChunkingEngine",
    "EmbeddingGenerator",
    "VectorDatabase",
    "DatabaseConnectionError",
    "IngestionPipeline",
    "classify_query_type",
    "MultiAgentSystem",
    "validate_file_path",
    "validate_file_paths", 
    "sanitize_query",
    "SecurityError",
]
