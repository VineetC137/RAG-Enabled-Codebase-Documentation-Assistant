"""
Unit tests for the CodeParser class.
"""

import ast
import pytest
from pathlib import Path
from tempfile import NamedTemporaryFile
from src.rag_assistant.parser import CodeParser
from src.rag_assistant.models import CodeNode


@pytest.fixture
def parser():
    """Create a CodeParser instance for testing."""
    return CodeParser()


@pytest.fixture
def sample_python_file():
    """Create a temporary Python file with sample code."""
    code = '''"""Module docstring."""

import os
from typing import List

def simple_function():
    """A simple function."""
    return 42

def function_with_params(x: int, y: int) -> int:
    """Function with parameters."""
    result = x + y
    return result

class SimpleClass:
    """A simple class."""
    
    def __init__(self):
        """Initialize the class."""
        self.value = 0
    
    def method_one(self):
        """First method."""
        return self.value
    
    def method_two(self, x):
        """Second method."""
        self.value = x
        return self.value

class AnotherClass:
    """Another class without methods."""
    pass
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    yield temp_path
    
    # Cleanup
    temp_path.unlink()


def test_parse_file_basic(parser, sample_python_file):
    """Test basic file parsing."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    # Should extract 2 functions and 2 classes + 3 methods = 7 nodes
    assert len(nodes) == 7
    
    # Check node types
    node_types = [node.node_type for node in nodes]
    assert node_types.count("function") == 2
    assert node_types.count("class") == 2
    assert node_types.count("method") == 3


def test_parse_file_function_extraction(parser, sample_python_file):
    """Test function extraction."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    # Find the simple_function
    simple_func = next(n for n in nodes if n.name == "simple_function")
    
    assert simple_func.node_type == "function"
    assert simple_func.name == "simple_function"
    assert simple_func.docstring == "A simple function."
    assert simple_func.parent is None
    assert "return 42" in simple_func.content
    assert simple_func.start_line < simple_func.end_line


def test_parse_file_class_extraction(parser, sample_python_file):
    """Test class extraction."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    # Find SimpleClass
    simple_class = next(n for n in nodes if n.name == "SimpleClass" and n.node_type == "class")
    
    assert simple_class.node_type == "class"
    assert simple_class.name == "SimpleClass"
    assert simple_class.docstring == "A simple class."
    assert simple_class.parent is None
    assert "class SimpleClass:" in simple_class.content


def test_parse_file_method_extraction(parser, sample_python_file):
    """Test method extraction with parent reference."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    # Find methods from SimpleClass
    methods = [n for n in nodes if n.node_type == "method" and n.parent == "SimpleClass"]
    
    assert len(methods) == 3
    
    # Check __init__ method
    init_method = next(n for n in methods if n.name == "__init__")
    assert init_method.node_type == "method"
    assert init_method.parent == "SimpleClass"
    assert init_method.docstring == "Initialize the class."
    
    # Check method_one
    method_one = next(n for n in methods if n.name == "method_one")
    assert method_one.parent == "SimpleClass"
    assert method_one.docstring == "First method."


def test_parse_file_line_numbers(parser, sample_python_file):
    """Test that line numbers are correctly extracted."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    for node in nodes:
        assert node.start_line > 0
        assert node.end_line >= node.start_line
        assert isinstance(node.start_line, int)
        assert isinstance(node.end_line, int)


def test_parse_file_file_path(parser, sample_python_file):
    """Test that file path is correctly stored."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    for node in nodes:
        assert node.file_path == str(sample_python_file)


def test_parse_file_language(parser, sample_python_file):
    """Test that language is correctly stored."""
    nodes = parser.parse_file(sample_python_file, language="python")
    
    for node in nodes:
        assert node.language == "python"


def test_parse_file_unsupported_language(parser, sample_python_file):
    """Test that unsupported languages raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported language"):
        parser.parse_file(sample_python_file, language="javascript")


def test_parse_file_not_found(parser):
    """Test that missing files raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        parser.parse_file(Path("/nonexistent/file.py"), language="python")


def test_parse_file_syntax_error(parser):
    """Test that syntax errors are properly reported."""
    code = '''
def broken_function(
    # Missing closing parenthesis
    return 42
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(SyntaxError, match="Syntax error"):
            parser.parse_file(temp_path, language="python")
    finally:
        temp_path.unlink()


def test_extract_imports(parser, sample_python_file):
    """Test import extraction."""
    imports = parser.extract_imports(sample_python_file)
    
    assert "os" in imports
    assert "typing" in imports
    assert len(imports) == 2


def test_extract_imports_no_duplicates(parser):
    """Test that duplicate imports are removed."""
    code = '''
import os
import sys
import os
from typing import List
from typing import Dict
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        imports = parser.extract_imports(temp_path)
        assert imports.count("os") == 1
        assert imports.count("typing") == 1
        assert len(imports) == 3  # os, sys, typing
    finally:
        temp_path.unlink()


def test_extract_docstring(parser):
    """Test docstring extraction."""
    code = '''
def function_with_docstring():
    """This is a docstring."""
    pass
'''
    
    tree = ast.parse(code)
    func_node = tree.body[0]
    
    docstring = parser.extract_docstring(func_node)
    assert docstring == "This is a docstring."


def test_extract_docstring_none(parser):
    """Test docstring extraction when no docstring present."""
    code = '''
def function_without_docstring():
    pass
'''
    
    tree = ast.parse(code)
    func_node = tree.body[0]
    
    docstring = parser.extract_docstring(func_node)
    assert docstring is None


def test_parse_file_with_decorators(parser):
    """Test parsing functions with decorators."""
    code = '''
@decorator
def decorated_function():
    """A decorated function."""
    return 42

class MyClass:
    @property
    def my_property(self):
        """A property."""
        return self._value
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        nodes = parser.parse_file(temp_path, language="python")
        
        # Should extract function, class, and method
        assert len(nodes) == 3
        
        # Check decorated function
        decorated = next(n for n in nodes if n.name == "decorated_function")
        assert decorated.node_type == "function"
        assert decorated.docstring == "A decorated function."
    finally:
        temp_path.unlink()


def test_parse_file_with_async_functions(parser):
    """Test parsing async functions."""
    code = '''
async def async_function():
    """An async function."""
    await something()
    return 42

class MyClass:
    async def async_method(self):
        """An async method."""
        return await self.value
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        nodes = parser.parse_file(temp_path, language="python")
        
        # Should extract async function, class, and async method
        assert len(nodes) == 3
        
        # Check async function
        async_func = next(n for n in nodes if n.name == "async_function")
        assert async_func.node_type == "function"
        assert "async def" in async_func.content
    finally:
        temp_path.unlink()


def test_parse_file_with_nested_classes(parser):
    """Test parsing nested classes."""
    code = '''
class OuterClass:
    """Outer class."""
    
    def outer_method(self):
        """Outer method."""
        pass
    
    class InnerClass:
        """Inner class."""
        
        def inner_method(self):
            """Inner method."""
            pass
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        nodes = parser.parse_file(temp_path, language="python")
        
        # Should find OuterClass and outer_method
        # Note: Nested classes are not extracted in the current implementation
        assert len(nodes) >= 1  # At least OuterClass
        
        # Check that OuterClass is found
        class_names = [n.name for n in nodes if n.node_type == "class"]
        assert "OuterClass" in class_names
        
        # Check that outer_method is found
        method_names = [n.name for n in nodes if n.node_type == "method"]
        assert "outer_method" in method_names
    finally:
        temp_path.unlink()


def test_function_dependencies_extraction(parser):
    """Test extraction of function dependencies."""
    code = '''
def function_with_calls():
    """Function that calls other functions."""
    result = helper_function()
    value = another_function(result)
    obj.method_call()
    return value
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        nodes = parser.parse_file(temp_path, language="python")
        func = nodes[0]
        
        # Check that dependencies include function calls
        assert "helper_function" in func.dependencies
        assert "another_function" in func.dependencies
        assert "method_call" in func.dependencies
    finally:
        temp_path.unlink()


def test_class_dependencies_extraction(parser):
    """Test extraction of class dependencies (base classes)."""
    code = '''
class BaseClass:
    """Base class."""
    pass

class DerivedClass(BaseClass):
    """Derived class."""
    pass

class MultipleInheritance(BaseClass, AnotherBase):
    """Class with multiple inheritance."""
    pass
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        nodes = parser.parse_file(temp_path, language="python")
        
        # Find DerivedClass
        derived = next(n for n in nodes if n.name == "DerivedClass" and n.node_type == "class")
        assert "BaseClass" in derived.dependencies
        
        # Find MultipleInheritance
        multi = next(n for n in nodes if n.name == "MultipleInheritance" and n.node_type == "class")
        assert "BaseClass" in multi.dependencies
        assert "AnotherBase" in multi.dependencies
    finally:
        temp_path.unlink()


def test_detect_language_python():
    """Test language detection for Python files."""
    from src.rag_assistant.parser import detect_language
    
    assert detect_language(Path("test.py")) == "python"
    assert detect_language(Path("test.pyw")) == "python"
    assert detect_language(Path("/path/to/file.py")) == "python"


def test_detect_language_javascript():
    """Test language detection for JavaScript files."""
    from src.rag_assistant.parser import detect_language
    
    assert detect_language(Path("test.js")) == "javascript"
    assert detect_language(Path("test.jsx")) == "javascript"


def test_detect_language_typescript():
    """Test language detection for TypeScript files."""
    from src.rag_assistant.parser import detect_language
    
    assert detect_language(Path("test.ts")) == "typescript"
    assert detect_language(Path("test.tsx")) == "typescript"


def test_detect_language_other_languages():
    """Test language detection for various other languages."""
    from src.rag_assistant.parser import detect_language
    
    assert detect_language(Path("test.java")) == "java"
    assert detect_language(Path("test.go")) == "go"
    assert detect_language(Path("test.rs")) == "rust"
    assert detect_language(Path("test.c")) == "c"
    assert detect_language(Path("test.cpp")) == "cpp"
    assert detect_language(Path("test.rb")) == "ruby"
    assert detect_language(Path("test.php")) == "php"
    assert detect_language(Path("test.swift")) == "swift"
    assert detect_language(Path("test.kt")) == "kotlin"
    assert detect_language(Path("test.cs")) == "csharp"


def test_detect_language_case_insensitive():
    """Test that language detection is case-insensitive."""
    from src.rag_assistant.parser import detect_language
    
    assert detect_language(Path("test.PY")) == "python"
    assert detect_language(Path("test.Py")) == "python"
    assert detect_language(Path("test.JS")) == "javascript"


def test_detect_language_unsupported_extension():
    """Test that unsupported extensions raise ValueError."""
    from src.rag_assistant.parser import detect_language
    
    with pytest.raises(ValueError, match="Unsupported file extension"):
        detect_language(Path("test.txt"))
    
    with pytest.raises(ValueError, match="Unsupported file extension"):
        detect_language(Path("test.unknown"))


def test_parse_file_auto_detect_language(parser):
    """Test that parse_file auto-detects language when not provided."""
    code = '''
def test_function():
    """Test function."""
    return 42
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        # Call without language parameter
        nodes = parser.parse_file(temp_path)
        
        assert len(nodes) == 1
        assert nodes[0].name == "test_function"
        assert nodes[0].language == "python"
    finally:
        temp_path.unlink()


def test_parse_file_auto_detect_unsupported_extension(parser):
    """Test that auto-detection fails for unsupported extensions."""
    code = '''
def test_function():
    return 42
'''
    
    with NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(ValueError, match="Cannot detect language"):
            parser.parse_file(temp_path)
    finally:
        temp_path.unlink()


def test_parse_file_syntax_error_with_line_info(parser):
    """Test that syntax errors include detailed line and column information."""
    code = '''def good_function():
    return 42

def broken_function(
    # Missing closing parenthesis and colon
    return 99
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(SyntaxError) as exc_info:
            parser.parse_file(temp_path, language="python")
        
        error_msg = str(exc_info.value)
        # Check that error message includes file path
        assert str(temp_path) in error_msg
        # Check that error message includes line number
        assert "line" in error_msg.lower()
    finally:
        temp_path.unlink()


def test_parse_file_syntax_error_with_context(parser):
    """Test that syntax errors include code context."""
    code = '''
x = 1 +
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(SyntaxError) as exc_info:
            parser.parse_file(temp_path, language="python")
        
        error_msg = str(exc_info.value)
        # Check that error message includes file path and line number
        assert str(temp_path) in error_msg
        assert "line" in error_msg.lower()
    finally:
        temp_path.unlink()


def test_parse_file_unicode_decode_error(parser):
    """Test handling of files with invalid UTF-8 encoding."""
    # Create a file with invalid UTF-8 bytes
    with NamedTemporaryFile(mode='wb', suffix='.py', delete=False) as f:
        f.write(b'def test():\n    return "\xff\xfe"')  # Invalid UTF-8
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(IOError, match="Error decoding file"):
            parser.parse_file(temp_path, language="python")
    finally:
        temp_path.unlink()


def test_extract_imports_syntax_error_with_details(parser):
    """Test that extract_imports provides detailed syntax error messages."""
    code = '''
import os
import sys
def broken(
    return 42
'''
    
    with NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(SyntaxError) as exc_info:
            parser.extract_imports(temp_path)
        
        error_msg = str(exc_info.value)
        # Check that error message includes file path and line number
        assert str(temp_path) in error_msg
        assert "line" in error_msg.lower()
    finally:
        temp_path.unlink()


def test_extract_imports_unicode_decode_error(parser):
    """Test that extract_imports handles invalid UTF-8 encoding."""
    # Create a file with invalid UTF-8 bytes
    with NamedTemporaryFile(mode='wb', suffix='.py', delete=False) as f:
        f.write(b'import os\n# Invalid: \xff\xfe')  # Invalid UTF-8
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(IOError, match="Error decoding file"):
            parser.extract_imports(temp_path)
    finally:
        temp_path.unlink()
