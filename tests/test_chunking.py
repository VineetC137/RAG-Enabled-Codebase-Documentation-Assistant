"""
Tests for the ChunkingEngine component.
"""

import pytest
from src.rag_assistant.models import CodeNode, CodeChunk
from src.rag_assistant.chunking import ChunkingEngine


class TestChunkingEngine:
    """Test suite for ChunkingEngine class."""
    
    def test_chunk_code_nodes_basic(self):
        """Test basic chunking of code nodes."""
        engine = ChunkingEngine()
        
        # Create sample code nodes
        nodes = [
            CodeNode(
                node_type="function",
                name="test_func",
                content="def test_func():\n    pass",
                docstring="Test function",
                start_line=1,
                end_line=2,
                file_path="test.py",
                parent=None,
                dependencies=[],
                language="python"
            ),
            CodeNode(
                node_type="class",
                name="TestClass",
                content="class TestClass:\n    pass",
                docstring="Test class",
                start_line=4,
                end_line=5,
                file_path="test.py",
                parent=None,
                dependencies=[],
                language="python"
            )
        ]
        
        # Chunk the nodes
        chunks = engine.chunk_code_nodes(nodes)
        
        # Verify results
        assert len(chunks) == 2
        assert all(isinstance(chunk, CodeChunk) for chunk in chunks)
        assert chunks[0].content == "def test_func():\n    pass"
        assert chunks[1].content == "class TestClass:\n    pass"
    
    def test_chunk_id_uniqueness(self):
        """Test that each chunk gets a unique ID."""
        engine = ChunkingEngine()
        
        nodes = [
            CodeNode(
                node_type="function",
                name=f"func_{i}",
                content=f"def func_{i}():\n    pass",
                docstring=None,
                start_line=i * 2,
                end_line=i * 2 + 1,
                file_path="test.py",
                parent=None,
                dependencies=[],
                language="python"
            )
            for i in range(10)
        ]
        
        chunks = engine.chunk_code_nodes(nodes)
        
        # Extract all chunk IDs
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        
        # Verify all IDs are unique
        assert len(chunk_ids) == len(set(chunk_ids))
        
        # Verify all IDs are non-empty
        assert all(chunk_id for chunk_id in chunk_ids)
    
    def test_create_chunk_metadata(self):
        """Test metadata creation for chunks."""
        engine = ChunkingEngine()
        
        node = CodeNode(
            node_type="method",
            name="test_method",
            content="def test_method(self):\n    return True",
            docstring="Test method docstring",
            start_line=10,
            end_line=11,
            file_path="/path/to/file.py",
            parent="TestClass",
            dependencies=["os", "sys"],
            language="python"
        )
        
        metadata = engine.create_chunk_metadata(node)
        
        # Verify required fields
        assert metadata["file_path"] == "/path/to/file.py"
        assert metadata["node_type"] == "method"
        assert metadata["name"] == "test_method"
        assert metadata["line_range"] == "10-11"
        assert metadata["start_line"] == 10
        assert metadata["end_line"] == 11
        assert metadata["language"] == "python"
        
        # Verify optional fields
        assert metadata["has_docstring"] is True
        assert metadata["docstring"] == "Test method docstring"
        assert metadata["parent"] == "TestClass"
        assert metadata["dependencies"] == ["os", "sys"]
    
    def test_create_chunk_metadata_without_optional_fields(self):
        """Test metadata creation when optional fields are absent."""
        engine = ChunkingEngine()
        
        node = CodeNode(
            node_type="function",
            name="simple_func",
            content="def simple_func():\n    pass",
            docstring=None,
            start_line=1,
            end_line=2,
            file_path="simple.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        metadata = engine.create_chunk_metadata(node)
        
        # Verify required fields
        assert metadata["file_path"] == "simple.py"
        assert metadata["node_type"] == "function"
        assert metadata["name"] == "simple_func"
        
        # Verify optional fields handling
        assert metadata["has_docstring"] is False
        assert "parent" not in metadata
        assert "dependencies" not in metadata or metadata["dependencies"] == []
    
    def test_chunk_code_nodes_empty_list(self):
        """Test chunking with empty node list."""
        engine = ChunkingEngine()
        
        chunks = engine.chunk_code_nodes([])
        
        assert chunks == []
    
    def test_chunk_code_nodes_invalid_input(self):
        """Test chunking with invalid input."""
        engine = ChunkingEngine()
        
        with pytest.raises(ValueError, match="nodes must be a list"):
            engine.chunk_code_nodes(None)
        
        with pytest.raises(ValueError, match="nodes must be a list"):
            engine.chunk_code_nodes("not a list")
    
    def test_chunk_preserves_boundaries(self):
        """Test that chunking respects function and class boundaries."""
        engine = ChunkingEngine()
        
        # Create a node representing a complete function
        node = CodeNode(
            node_type="function",
            name="complete_function",
            content="def complete_function(x, y):\n    result = x + y\n    return result",
            docstring="Adds two numbers",
            start_line=1,
            end_line=3,
            file_path="math_utils.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        # Verify the entire function is in one chunk
        assert len(chunks) == 1
        assert chunks[0].content == node.content
        assert chunks[0].metadata["start_line"] == 1
        assert chunks[0].metadata["end_line"] == 3
    
    def test_metadata_completeness_all_required_fields(self):
        """Test that all required metadata fields are populated."""
        engine = ChunkingEngine()
        
        node = CodeNode(
            node_type="function",
            name="test_func",
            content="def test_func():\n    pass",
            docstring=None,
            start_line=5,
            end_line=6,
            file_path="/project/module.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        metadata = chunks[0].metadata
        
        # Verify all required fields are present and non-empty
        assert "file_path" in metadata
        assert metadata["file_path"] == "/project/module.py"
        
        assert "node_type" in metadata
        assert metadata["node_type"] == "function"
        
        assert "name" in metadata
        assert metadata["name"] == "test_func"
        
        assert "line_range" in metadata
        assert metadata["line_range"] == "5-6"
    
    def test_metadata_includes_line_numbers(self):
        """Test that metadata includes both line_range and individual line numbers."""
        engine = ChunkingEngine()
        
        node = CodeNode(
            node_type="class",
            name="MyClass",
            content="class MyClass:\n    def __init__(self):\n        pass",
            docstring="A test class",
            start_line=10,
            end_line=12,
            file_path="classes.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        metadata = engine.create_chunk_metadata(node)
        
        # Verify line information
        assert metadata["line_range"] == "10-12"
        assert metadata["start_line"] == 10
        assert metadata["end_line"] == 12
    
    def test_metadata_with_all_optional_fields(self):
        """Test metadata when all optional fields are present."""
        engine = ChunkingEngine()
        
        node = CodeNode(
            node_type="method",
            name="process_data",
            content="def process_data(self, data):\n    return data.strip()",
            docstring="Process input data",
            start_line=20,
            end_line=21,
            file_path="processor.py",
            parent="DataProcessor",
            dependencies=["strip", "validate"],
            language="python"
        )
        
        metadata = engine.create_chunk_metadata(node)
        
        # Verify required fields
        assert metadata["file_path"] == "processor.py"
        assert metadata["node_type"] == "method"
        assert metadata["name"] == "process_data"
        
        # Verify optional fields
        assert metadata["has_docstring"] is True
        assert metadata["docstring"] == "Process input data"
        assert metadata["parent"] == "DataProcessor"
        assert metadata["dependencies"] == ["strip", "validate"]
        assert metadata["language"] == "python"
    
    def test_metadata_attachment_integration(self):
        """Test that metadata is properly attached during chunking."""
        engine = ChunkingEngine()
        
        nodes = [
            CodeNode(
                node_type="function",
                name="func1",
                content="def func1(): pass",
                docstring="First function",
                start_line=1,
                end_line=1,
                file_path="file1.py",
                parent=None,
                dependencies=["os"],
                language="python"
            ),
            CodeNode(
                node_type="function",
                name="func2",
                content="def func2(): pass",
                docstring=None,
                start_line=3,
                end_line=3,
                file_path="file1.py",
                parent=None,
                dependencies=[],
                language="python"
            )
        ]
        
        chunks = engine.chunk_code_nodes(nodes)
        
        # Verify first chunk metadata
        assert chunks[0].metadata["name"] == "func1"
        assert chunks[0].metadata["has_docstring"] is True
        assert chunks[0].metadata["dependencies"] == ["os"]
        
        # Verify second chunk metadata
        assert chunks[1].metadata["name"] == "func2"
        assert chunks[1].metadata["has_docstring"] is False
        assert "dependencies" not in chunks[1].metadata or chunks[1].metadata["dependencies"] == []


class TestLargeFunctionSplitting:
    """Test suite for intelligent splitting of large functions."""
    
    def test_small_function_not_split(self):
        """Test that small functions are not split."""
        engine = ChunkingEngine(max_tokens=1000)
        
        # Create a small function (well under 1000 tokens)
        small_content = "def small_func():\n    return 42"
        node = CodeNode(
            node_type="function",
            name="small_func",
            content=small_content,
            docstring=None,
            start_line=1,
            end_line=2,
            file_path="test.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        # Should create only one chunk
        assert len(chunks) == 1
        assert chunks[0].content == small_content
        assert "is_split" not in chunks[0].metadata or not chunks[0].metadata["is_split"]
    
    def test_large_function_is_split(self):
        """Test that large functions are split into multiple chunks."""
        engine = ChunkingEngine(max_tokens=100)  # Low threshold for testing
        
        # Create a large function (many lines to exceed token limit)
        lines = ["def large_func():"]
        lines.append('    """A large function."""')
        for i in range(50):
            lines.append(f"    result_{i} = process_data_{i}(input_value)")
        lines.append("    return result_0")
        
        large_content = '\n'.join(lines)
        
        node = CodeNode(
            node_type="function",
            name="large_func",
            content=large_content,
            docstring="A large function.",
            start_line=1,
            end_line=len(lines),
            file_path="large.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        # Should create multiple chunks
        assert len(chunks) > 1
        
        # All chunks should have split metadata
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["is_split"] is True
            assert chunk.metadata["split_index"] == i
            assert chunk.metadata["original_name"] == "large_func"
    
    def test_split_chunks_include_signature(self):
        """Test that split chunks include function signature (except first)."""
        engine = ChunkingEngine(max_tokens=100)
        
        # Create a large function
        lines = ["def my_function(x, y, z):"]
        for i in range(40):
            lines.append(f"    step_{i} = x + y + z + {i}")
        
        large_content = '\n'.join(lines)
        
        node = CodeNode(
            node_type="function",
            name="my_function",
            content=large_content,
            docstring=None,
            start_line=10,
            end_line=10 + len(lines) - 1,
            file_path="test.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        # First chunk should not have signature prepended
        assert chunks[0].content.startswith("def my_function(x, y, z):")
        assert "# ... (continued)" not in chunks[0].content
        
        # Subsequent chunks should include signature
        if len(chunks) > 1:
            for chunk in chunks[1:]:
                assert "def my_function(x, y, z):" in chunk.content
                assert "# ... (continued)" in chunk.content
    
    def test_split_preserves_line_numbers(self):
        """Test that split chunks have correct line number ranges."""
        engine = ChunkingEngine(max_tokens=100)
        
        lines = ["def func():"]
        for i in range(30):
            lines.append(f"    line_{i} = {i}")
        
        node = CodeNode(
            node_type="function",
            name="func",
            content='\n'.join(lines),
            docstring=None,
            start_line=100,
            end_line=100 + len(lines) - 1,
            file_path="test.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        # Verify line numbers are sequential and within original range
        for chunk in chunks:
            start = chunk.metadata["start_line"]
            end = chunk.metadata["end_line"]
            
            assert start >= 100
            assert end <= 100 + len(lines) - 1
            assert start <= end
    
    def test_split_chunk_metadata_completeness(self):
        """Test that split chunks have all required metadata."""
        engine = ChunkingEngine(max_tokens=80)
        
        lines = ["def test_func():"]
        for i in range(25):
            lines.append(f"    var_{i} = {i}")
        
        node = CodeNode(
            node_type="function",
            name="test_func",
            content='\n'.join(lines),
            docstring="Test function",
            start_line=1,
            end_line=len(lines),
            file_path="module.py",
            parent=None,
            dependencies=["os", "sys"],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        for chunk in chunks:
            # Verify required fields
            assert "file_path" in chunk.metadata
            assert "node_type" in chunk.metadata
            assert "name" in chunk.metadata
            assert "line_range" in chunk.metadata
            
            # Verify split-specific fields
            assert chunk.metadata["is_split"] is True
            assert "split_index" in chunk.metadata
            assert chunk.metadata["original_name"] == "test_func"
    
    def test_class_splitting(self):
        """Test that large classes can also be split."""
        engine = ChunkingEngine(max_tokens=100)
        
        lines = ["class LargeClass:"]
        lines.append('    """A large class."""')
        for i in range(40):
            lines.append(f"    def method_{i}(self):")
            lines.append(f"        return {i}")
        
        node = CodeNode(
            node_type="class",
            name="LargeClass",
            content='\n'.join(lines),
            docstring="A large class.",
            start_line=1,
            end_line=len(lines),
            file_path="classes.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([node])
        
        # Should split large class
        assert len(chunks) > 1
        
        # Subsequent chunks should include class signature
        if len(chunks) > 1:
            for chunk in chunks[1:]:
                assert "class LargeClass:" in chunk.content
    
    def test_mixed_small_and_large_nodes(self):
        """Test chunking with mix of small and large nodes."""
        engine = ChunkingEngine(max_tokens=100)
        
        # Small function
        small_node = CodeNode(
            node_type="function",
            name="small",
            content="def small():\n    return 1",
            docstring=None,
            start_line=1,
            end_line=2,
            file_path="test.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        # Large function
        large_lines = ["def large():"]
        for i in range(30):
            large_lines.append(f"    x_{i} = {i}")
        
        large_node = CodeNode(
            node_type="function",
            name="large",
            content='\n'.join(large_lines),
            docstring=None,
            start_line=10,
            end_line=10 + len(large_lines) - 1,
            file_path="test.py",
            parent=None,
            dependencies=[],
            language="python"
        )
        
        chunks = engine.chunk_code_nodes([small_node, large_node])
        
        # Should have at least 2 chunks (1 for small, 1+ for large)
        assert len(chunks) >= 2
        
        # First chunk should be the small function (not split)
        assert chunks[0].metadata["name"] == "small"
        assert "is_split" not in chunks[0].metadata or not chunks[0].metadata["is_split"]
        
        # Remaining chunks should be from large function (split)
        for chunk in chunks[1:]:
            assert chunk.metadata["original_name"] == "large"
            assert chunk.metadata["is_split"] is True
