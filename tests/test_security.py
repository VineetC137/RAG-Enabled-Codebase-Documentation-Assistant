"""
Tests for security validation utilities.

This module tests the security functions that validate inputs and prevent
common security vulnerabilities.
"""

import pytest
import tempfile
import os
from pathlib import Path

from src.rag_assistant.security import (
    validate_file_path,
    validate_file_paths,
    sanitize_query,
    validate_codebase_root,
    is_safe_filename,
    get_security_info,
    SecurityError
)


class TestValidateFilePath:
    """Test file path validation functionality."""
    
    @pytest.fixture
    def temp_codebase(self):
        """Create temporary codebase directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            codebase_path = Path(temp_dir) / "codebase"
            codebase_path.mkdir()
            
            # Create some test files
            (codebase_path / "test.py").write_text("print('hello')")
            (codebase_path / "subdir").mkdir()
            (codebase_path / "subdir" / "nested.py").write_text("def func(): pass")
            
            yield codebase_path
    
    def test_validate_file_path_success(self, temp_codebase):
        """Test successful file path validation."""
        result = validate_file_path("test.py", temp_codebase)
        assert result == temp_codebase / "test.py"
        
        result = validate_file_path("subdir/nested.py", temp_codebase)
        assert result == temp_codebase / "subdir" / "nested.py"
    
    def test_validate_file_path_directory_traversal(self, temp_codebase):
        """Test directory traversal attack prevention."""
        with pytest.raises(SecurityError, match="Directory traversal detected"):
            validate_file_path("../etc/passwd", temp_codebase)
        
        with pytest.raises(SecurityError, match="Directory traversal detected"):
            validate_file_path("subdir/../../etc/passwd", temp_codebase)
    
    def test_validate_file_path_outside_root(self, temp_codebase):
        """Test prevention of paths outside codebase root."""
        # Create a file outside the codebase
        outside_file = temp_codebase.parent / "outside.txt"
        outside_file.write_text("outside content")
        
        # This should fail even without .. because it resolves outside root
        with pytest.raises(SecurityError, match="outside the allowed codebase root"):
            validate_file_path(str(outside_file), temp_codebase)
    
    def test_validate_file_path_empty_inputs(self, temp_codebase):
        """Test validation with empty inputs."""
        with pytest.raises(ValueError, match="file_path cannot be empty"):
            validate_file_path("", temp_codebase)
        
        with pytest.raises(ValueError, match="codebase_root cannot be empty"):
            validate_file_path("test.py", "")
    
    def test_validate_file_paths_multiple(self, temp_codebase):
        """Test validation of multiple file paths."""
        paths = ["test.py", "subdir/nested.py"]
        results = validate_file_paths(paths, temp_codebase)
        
        assert len(results) == 2
        assert results[0] == temp_codebase / "test.py"
        assert results[1] == temp_codebase / "subdir" / "nested.py"
    
    def test_validate_file_paths_empty_list(self, temp_codebase):
        """Test validation with empty path list."""
        result = validate_file_paths([], temp_codebase)
        assert result == []
    
    def test_validate_file_paths_with_invalid(self, temp_codebase):
        """Test validation fails if any path is invalid."""
        paths = ["test.py", "../etc/passwd"]
        
        with pytest.raises(SecurityError, match="Directory traversal detected"):
            validate_file_paths(paths, temp_codebase)


class TestSanitizeQuery:
    """Test query sanitization functionality."""
    
    def test_sanitize_query_normal(self):
        """Test sanitization of normal queries."""
        query = "Explain how this function works"
        result = sanitize_query(query)
        assert result == query
    
    def test_sanitize_query_with_whitespace(self):
        """Test normalization of whitespace."""
        query = "  Explain   how    this   function   works  "
        result = sanitize_query(query)
        assert result == "Explain how this function works"
    
    def test_sanitize_query_remove_control_chars(self):
        """Test removal of control characters."""
        query = "Explain\x00how\x08this\x1Ffunction\x7Fworks"
        result = sanitize_query(query)
        assert result == "Explainhowthisfunctionworks"
    
    def test_sanitize_query_remove_script_tags(self):
        """Test removal of script tags."""
        query = "Explain <script>alert('xss')</script> how this works"
        result = sanitize_query(query)
        assert "script" not in result.lower()
        assert "alert" not in result.lower()
    
    def test_sanitize_query_remove_javascript(self):
        """Test removal of JavaScript URLs."""
        query = "Explain javascript:alert('xss') how this works"
        result = sanitize_query(query)
        assert "javascript:" not in result.lower()
    
    def test_sanitize_query_remove_dangerous_patterns(self):
        """Test removal of dangerous patterns."""
        dangerous_queries = [
            "eval(malicious_code)",
            "exec(dangerous_function)",
            "import os; os.system('rm -rf /')",
            "__import__('os').system('bad')",
            "subprocess.call(['rm', '-rf', '/'])"
        ]
        
        for dangerous_query in dangerous_queries:
            result = sanitize_query(dangerous_query)
            # Should remove the dangerous parts
            assert "eval(" not in result
            assert "exec(" not in result
            assert "import os" not in result
            assert "__import__" not in result
            assert "subprocess" not in result
    
    def test_sanitize_query_too_long(self):
        """Test rejection of overly long queries."""
        long_query = "A" * 10001  # Exceeds 10KB limit
        
        with pytest.raises(SecurityError, match="Query too long"):
            sanitize_query(long_query)
    
    def test_sanitize_query_empty_after_sanitization(self):
        """Test handling of queries that become empty after sanitization."""
        query = "<script>alert('xss')</script>"
        
        with pytest.raises(SecurityError, match="Query is empty after sanitization"):
            sanitize_query(query)
    
    def test_sanitize_query_invalid_input(self):
        """Test handling of invalid input types."""
        with pytest.raises(ValueError, match="query must be a string"):
            sanitize_query(None)
        
        with pytest.raises(ValueError, match="query must be a string"):
            sanitize_query(123)


class TestValidateCodebaseRoot:
    """Test codebase root validation."""
    
    def test_validate_codebase_root_success(self):
        """Test successful codebase root validation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result = validate_codebase_root(temp_dir)
            assert result == Path(temp_dir).resolve()
    
    def test_validate_codebase_root_nonexistent(self):
        """Test validation of non-existent directory."""
        with pytest.raises(SecurityError, match="does not exist"):
            validate_codebase_root("/nonexistent/directory")
    
    def test_validate_codebase_root_not_directory(self):
        """Test validation when path is not a directory."""
        with tempfile.NamedTemporaryFile() as temp_file:
            with pytest.raises(SecurityError, match="not a directory"):
                validate_codebase_root(temp_file.name)
    
    def test_validate_codebase_root_empty_input(self):
        """Test validation with empty input."""
        with pytest.raises(ValueError, match="codebase_root cannot be empty"):
            validate_codebase_root("")


class TestIsSafeFilename:
    """Test filename safety validation."""
    
    def test_is_safe_filename_valid(self):
        """Test validation of safe filenames."""
        safe_names = [
            "test.py",
            "my_file.txt",
            "data-file.json",
            "file123.md",
            "normal_filename.py"
        ]
        
        for name in safe_names:
            assert is_safe_filename(name) is True
    
    def test_is_safe_filename_dangerous_chars(self):
        """Test rejection of filenames with dangerous characters."""
        dangerous_names = [
            "file<test.py",
            "file>test.py", 
            "file:test.py",
            'file"test.py',
            "file|test.py",
            "file?test.py",
            "file*test.py",
            "file\x00test.py"
        ]
        
        for name in dangerous_names:
            assert is_safe_filename(name) is False
    
    def test_is_safe_filename_reserved_names(self):
        """Test rejection of Windows reserved names."""
        reserved_names = [
            "CON.txt",
            "PRN.py",
            "AUX.md",
            "NUL.json",
            "COM1.txt",
            "LPT1.py"
        ]
        
        for name in reserved_names:
            assert is_safe_filename(name) is False
    
    def test_is_safe_filename_control_chars(self):
        """Test rejection of filenames with control characters."""
        name_with_control = "file\x1ftest.py"
        assert is_safe_filename(name_with_control) is False
    
    def test_is_safe_filename_invalid_input(self):
        """Test handling of invalid inputs."""
        assert is_safe_filename("") is False
        assert is_safe_filename(None) is False
        assert is_safe_filename(123) is False


class TestGetSecurityInfo:
    """Test security information function."""
    
    def test_get_security_info(self):
        """Test security information retrieval."""
        info = get_security_info()
        
        assert isinstance(info, dict)
        assert info["security_enabled"] is True
        assert info["path_validation"] is True
        assert info["query_sanitization"] is True
        assert info["max_query_length"] == 10000
        assert info["sensitive_path_protection"] is True
        assert info["filename_validation"] is True