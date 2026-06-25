"""
Unit tests for data models.
"""

import pytest
from src.rag_assistant.models import CodeNode


class TestCodeNode:
    """Test suite for CodeNode dataclass."""
    
    def test_valid_code_node_creation(self):
        """Test creating a valid CodeNode."""
        node = CodeNode(
            node_type="function",
            name="test_function",
            content="def test_function():\n    pass",
            docstring="Test function docstring",
            start_line=1,
            end_line=2,
            file_path="test.py",
            parent=None,
            dependencies=["os", "sys"],
            language="python"
        )
        
        assert node.node_type == "function"
        assert node.name == "test_function"
        assert node.content == "def test_function():\n    pass"
        assert node.docstring == "Test function docstring"
        assert node.start_line == 1
        assert node.end_line == 2
        assert node.file_path == "test.py"
        assert node.parent is None
        assert node.dependencies == ["os", "sys"]
        assert node.language == "python"
    
    def test_code_node_with_defaults(self):
        """Test creating a CodeNode with default values."""
        node = CodeNode(
            node_type="class",
            name="TestClass",
            content="class TestClass:\n    pass",
            docstring=None,
            start_line=5,
            end_line=10,
            file_path="module.py",
            parent=None
        )
        
        assert node.dependencies == []  # Default empty list
        assert node.language == "python"  # Default language
    
    def test_invalid_node_type(self):
        """Test that invalid node_type raises ValueError."""
        with pytest.raises(ValueError, match="node_type must be one of"):
            CodeNode(
                node_type="invalid_type",
                name="test",
                content="content",
                docstring=None,
                start_line=1,
                end_line=2,
                file_path="test.py",
                parent=None
            )
    
    def test_empty_name(self):
        """Test that empty name raises ValueError."""
        with pytest.raises(ValueError, match="name must be a non-empty string"):
            CodeNode(
                node_type="function",
                name="",
                content="content",
                docstring=None,
                start_line=1,
                end_line=2,
                file_path="test.py",
                parent=None
            )
    
    def test_whitespace_only_name(self):
        """Test that whitespace-only name raises ValueError."""
        with pytest.raises(ValueError, match="name must be a non-empty string"):
            CodeNode(
                node_type="function",
                name="   ",
                content="content",
                docstring=None,
                start_line=1,
                end_line=2,
                file_path="test.py",
                parent=None
            )
    
    def test_start_line_greater_than_end_line(self):
        """Test that start_line > end_line raises ValueError."""
        with pytest.raises(ValueError, match="start_line .* must be <= end_line"):
            CodeNode(
                node_type="function",
                name="test",
                content="content",
                docstring=None,
                start_line=10,
                end_line=5,
                file_path="test.py",
                parent=None
            )
    
    def test_start_line_equals_end_line(self):
        """Test that start_line == end_line is valid (single line)."""
        node = CodeNode(
            node_type="variable",
            name="x",
            content="x = 42",
            docstring=None,
            start_line=5,
            end_line=5,
            file_path="test.py",
            parent=None
        )
        
        assert node.start_line == 5
        assert node.end_line == 5
    
    def test_all_valid_node_types(self):
        """Test that all valid node types are accepted."""
        valid_types = ["function", "class", "method", "module", "variable"]
        
        for node_type in valid_types:
            node = CodeNode(
                node_type=node_type,
                name="test",
                content="content",
                docstring=None,
                start_line=1,
                end_line=2,
                file_path="test.py",
                parent=None
            )
            assert node.node_type == node_type
    
    def test_method_with_parent(self):
        """Test creating a method node with parent class."""
        node = CodeNode(
            node_type="method",
            name="test_method",
            content="def test_method(self):\n    pass",
            docstring="Method docstring",
            start_line=10,
            end_line=11,
            file_path="class_file.py",
            parent="TestClass",
            dependencies=[],
            language="python"
        )
        
        assert node.node_type == "method"
        assert node.parent == "TestClass"
    
    def test_code_node_with_no_docstring(self):
        """Test creating a CodeNode without docstring."""
        node = CodeNode(
            node_type="function",
            name="no_doc_function",
            content="def no_doc_function():\n    return 42",
            docstring=None,
            start_line=1,
            end_line=2,
            file_path="test.py",
            parent=None
        )
        
        assert node.docstring is None
    
    def test_code_node_with_multiple_dependencies(self):
        """Test creating a CodeNode with multiple dependencies."""
        deps = ["os", "sys", "pathlib", "typing"]
        node = CodeNode(
            node_type="function",
            name="complex_function",
            content="def complex_function():\n    pass",
            docstring=None,
            start_line=1,
            end_line=2,
            file_path="test.py",
            parent=None,
            dependencies=deps
        )
        
        assert node.dependencies == deps
        assert len(node.dependencies) == 4
