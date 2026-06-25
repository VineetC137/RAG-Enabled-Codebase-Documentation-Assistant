"""
Tests for DependencyMapperAgent class.

This module contains comprehensive tests for the DependencyMapperAgent,
including unit tests for dependency extraction, graph building, and
circular dependency detection.
"""

import pytest
from unittest.mock import Mock, patch
from typing import Dict, List

from src.rag_assistant.agents.dependency_mapper_agent import DependencyMapperAgent
from src.rag_assistant.models import CodeChunk, AgentState
from src.rag_assistant.vector_database import VectorDatabase


class TestDependencyMapperAgent:
    """Test cases for DependencyMapperAgent class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock VectorDatabase
        self.mock_vector_db = Mock(spec=VectorDatabase)
        self.mock_vector_db.similarity_search.return_value = []
        
        # Create agent instance
        self.agent = DependencyMapperAgent(vector_db=self.mock_vector_db)
    
    def test_init_success(self):
        """Test successful initialization."""
        agent = DependencyMapperAgent(vector_db=self.mock_vector_db)
        
        assert agent.vector_db == self.mock_vector_db
        assert hasattr(agent, 'map_dependencies')
        assert hasattr(agent, 'build_dependency_graph')
        assert hasattr(agent, 'detect_circular_dependencies')
    
    def test_init_none_vector_db(self):
        """Test initialization with None vector_db."""
        with pytest.raises(ValueError, match="vector_db cannot be None"):
            DependencyMapperAgent(vector_db=None)
    
    def test_init_invalid_vector_db(self):
        """Test initialization with invalid vector_db."""
        invalid_db = Mock()
        # Remove similarity_search method
        del invalid_db.similarity_search
        
        with pytest.raises(ValueError, match="vector_db must have similarity_search method"):
            DependencyMapperAgent(vector_db=invalid_db)
    
    def test_map_dependencies_success(self):
        """Test successful dependency mapping."""
        # Create test chunks
        chunks = [
            CodeChunk(
                content="import os\nfrom typing import List\n\ndef test():\n    pass",
                metadata={
                    "file_path": "src/utils/helper.py",
                    "node_type": "function",
                    "name": "test",
                    "line_range": "1-4"
                },
                chunk_id="chunk1"
            ),
            CodeChunk(
                content="from src.utils import helper\n\ndef main():\n    helper.test()",
                metadata={
                    "file_path": "src/main.py",
                    "node_type": "function", 
                    "name": "main",
                    "line_range": "1-4"
                },
                chunk_id="chunk2"
            )
        ]
        
        state = {
            "query": "test query",
            "retrieved_chunks": chunks
        }
        
        result = self.agent.map_dependencies(state)
        
        # Verify result structure
        assert isinstance(result, dict)
        assert "dependencies" in result
        assert "metadata" in result
        assert "dependency_info" in result["metadata"]
        
        # Verify dependencies were extracted
        dependencies = result["dependencies"]
        assert isinstance(dependencies, dict)
        assert len(dependencies) >= 1
        
        # Verify metadata
        dep_info = result["metadata"]["dependency_info"]
        assert "total_modules" in dep_info
        assert "total_dependencies" in dep_info
        assert "circular_dependencies" in dep_info
        assert "has_circular_deps" in dep_info
    
    def test_map_dependencies_invalid_state(self):
        """Test map_dependencies with invalid state."""
        with pytest.raises(ValueError, match="state must be a dictionary"):
            self.agent.map_dependencies("invalid")
    
    def test_map_dependencies_invalid_chunks(self):
        """Test map_dependencies with invalid chunks."""
        state = {
            "query": "test query",
            "retrieved_chunks": "invalid"
        }
        
        with pytest.raises(ValueError, match="retrieved_chunks must be a list"):
            self.agent.map_dependencies(state)
    
    def test_map_dependencies_no_chunks(self):
        """Test map_dependencies with no chunks."""
        state = {
            "query": "test query",
            "retrieved_chunks": []
        }
        
        result = self.agent.map_dependencies(state)
        
        assert result["dependencies"] == {}
        assert result["metadata"]["dependency_status"] == "no_chunks_found"
    
    def test_build_dependency_graph_success(self):
        """Test successful dependency graph building."""
        chunks = [
            CodeChunk(
                content="import os\nfrom typing import List",
                metadata={
                    "file_path": "src/utils.py",
                    "node_type": "module",
                    "name": "utils",
                    "line_range": "1-2"
                },
                chunk_id="chunk1"
            ),
            CodeChunk(
                content="from src.utils import helper\nimport json",
                metadata={
                    "file_path": "src/main.py",
                    "node_type": "module", 
                    "name": "main",
                    "line_range": "1-2"
                },
                chunk_id="chunk2"
            )
        ]
        
        graph = self.agent.build_dependency_graph(chunks)
        
        assert isinstance(graph, dict)
        assert "src.utils" in graph
        assert "src.main" in graph
        
        # Check that imports were extracted
        utils_deps = graph["src.utils"]
        assert "os" in utils_deps
        assert "typing" in utils_deps
        
        main_deps = graph["src.main"]
        assert "src.utils" in main_deps
        assert "json" in main_deps
    
    def test_build_dependency_graph_empty_chunks(self):
        """Test dependency graph building with empty chunks."""
        graph = self.agent.build_dependency_graph([])
        assert graph == {}
    
    def test_detect_circular_dependencies_no_cycles(self):
        """Test circular dependency detection with no cycles."""
        graph = {
            "module_a": ["module_b"],
            "module_b": ["module_c"],
            "module_c": []
        }
        
        cycles = self.agent.detect_circular_dependencies(graph)
        assert cycles == []
    
    def test_detect_circular_dependencies_with_cycles(self):
        """Test circular dependency detection with cycles."""
        graph = {
            "module_a": ["module_b"],
            "module_b": ["module_c"],
            "module_c": ["module_a"]
        }
        
        cycles = self.agent.detect_circular_dependencies(graph)
        assert len(cycles) > 0
        
        # Verify cycle contains the expected modules
        cycle = cycles[0]
        assert "module_a" in cycle
        assert "module_b" in cycle
        assert "module_c" in cycle
    
    def test_detect_circular_dependencies_empty_graph(self):
        """Test circular dependency detection with empty graph."""
        cycles = self.agent.detect_circular_dependencies({})
        assert cycles == []
    
    def test_file_path_to_module_name(self):
        """Test file path to module name conversion."""
        # Test normal Python file
        assert self.agent._file_path_to_module_name("src/utils/helper.py") == "src.utils.helper"
        
        # Test file without extension
        assert self.agent._file_path_to_module_name("src/utils/helper") == "src.utils.helper"
        
        # Test Windows path separators
        assert self.agent._file_path_to_module_name("src\\utils\\helper.py") == "src.utils.helper"
        
        # Test empty path
        assert self.agent._file_path_to_module_name("") == ""
        
        # Test root level file
        assert self.agent._file_path_to_module_name("main.py") == "main"
    
    def test_extract_imports_from_content(self):
        """Test import extraction from code content."""
        content = """
import os
import sys, json
from typing import List, Dict
from src.utils import helper
from . import local_module
import numpy as np

# This is a comment
def test():
    pass
"""
        
        imports = self.agent._extract_imports_from_content(content)
        
        # Check that standard imports are extracted
        assert "os" in imports
        assert "sys" in imports
        assert "json" in imports
        assert "typing" in imports
        assert "src.utils" in imports
        assert "numpy" in imports
        
        # Check that relative imports are excluded
        assert "." not in imports
        assert "local_module" not in imports  # This would be relative
    
    def test_extract_imports_empty_content(self):
        """Test import extraction from empty content."""
        imports = self.agent._extract_imports_from_content("")
        assert imports == []
        
        imports = self.agent._extract_imports_from_content(None)
        assert imports == []
    
    def test_get_dependency_info(self):
        """Test getting dependency mapper info."""
        info = self.agent.get_dependency_info()
        
        assert info["agent_type"] == "dependency_mapper"
        assert info["is_local"] is True
        assert info["is_free"] is True
        assert info["api_cost"] == 0.0
        assert "capabilities" in info
        assert "import_extraction" in info["capabilities"]
    
    def test_validate_mapper_setup_success(self):
        """Test successful mapper setup validation."""
        result = self.agent.validate_mapper_setup()
        assert result is True
    
    def test_validate_mapper_setup_failure(self):
        """Test mapper setup validation failure."""
        # Create agent with invalid vector_db
        invalid_db = Mock()
        del invalid_db.similarity_search
        
        # This should fail during initialization, but let's test the validation method
        agent = DependencyMapperAgent.__new__(DependencyMapperAgent)
        agent.vector_db = invalid_db
        
        result = agent.validate_mapper_setup()
        assert result is False
    
    def test_map_dependencies_exception_handling(self):
        """Test exception handling in map_dependencies."""
        # Create chunks with valid metadata but content that might cause issues
        chunks = [
            CodeChunk(
                content="import os\n# This is valid content",
                metadata={
                    "file_path": "test.py",
                    "node_type": "module",
                    "name": "test",
                    "line_range": "1-2"
                },
                chunk_id="chunk1"
            )
        ]
        
        state = {
            "query": "test query", 
            "retrieved_chunks": chunks
        }
        
        # Should not raise exception and handle gracefully
        result = self.agent.map_dependencies(state)
        
        assert isinstance(result, dict)
        assert "dependencies" in result
        assert "metadata" in result
        # Should return valid result even with edge case chunks
        assert isinstance(result["dependencies"], dict)