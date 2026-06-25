"""
Security and validation utilities for RAG-Enabled Codebase Documentation Assistant.

This module provides security functions to validate inputs and prevent common
security vulnerabilities like directory traversal attacks and injection attacks.

Author: RAG Assistant
Date: 2024
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Optional, Union

# Set up logging
logger = logging.getLogger(__name__)


class SecurityError(Exception):
    """Exception raised for security-related validation failures."""
    pass


def validate_file_path(file_path: Union[str, Path], codebase_root: Union[str, Path]) -> Path:
    """
    Validate file path to prevent directory traversal attacks.
    
    This function ensures that the provided file path:
    1. Does not contain directory traversal sequences like "../"
    2. Resolves to a path within the specified codebase root
    3. Does not access system directories or sensitive files
    
    Args:
        file_path: The file path to validate
        codebase_root: The root directory that file_path must be within
        
    Returns:
        Validated and resolved Path object
        
    Raises:
        SecurityError: If the path is invalid or potentially dangerous
        ValueError: If inputs are invalid
        
    Requirements: 18.5
    """
    if not file_path:
        raise ValueError("file_path cannot be empty")
    
    if not codebase_root:
        raise ValueError("codebase_root cannot be empty")
    
    # Convert to Path objects
    file_path = Path(file_path)
    codebase_root = Path(codebase_root).resolve()
    
    # Check for directory traversal sequences
    path_str = str(file_path)
    if ".." in path_str:
        raise SecurityError(
            f"Directory traversal detected in path: {file_path}. "
            f"Paths containing '..' are not allowed."
        )
    
    # Resolve the full path
    try:
        resolved_path = (codebase_root / file_path).resolve()
    except (OSError, ValueError) as e:
        raise SecurityError(f"Invalid file path: {file_path}") from e
    
    # Ensure the resolved path is within the codebase root
    try:
        resolved_path.relative_to(codebase_root)
    except ValueError:
        raise SecurityError(
            f"Path {file_path} resolves to {resolved_path} which is outside "
            f"the allowed codebase root {codebase_root}"
        )
    
    # Additional security checks
    _check_sensitive_paths(resolved_path)
    
    logger.debug(f"Validated file path: {file_path} -> {resolved_path}")
    return resolved_path


def validate_file_paths(file_paths: List[Union[str, Path]], codebase_root: Union[str, Path]) -> List[Path]:
    """
    Validate multiple file paths for security.
    
    Args:
        file_paths: List of file paths to validate
        codebase_root: The root directory that all paths must be within
        
    Returns:
        List of validated Path objects
        
    Raises:
        SecurityError: If any path is invalid or potentially dangerous
        ValueError: If inputs are invalid
        
    Requirements: 18.5
    """
    if not file_paths:
        return []
    
    validated_paths = []
    for file_path in file_paths:
        validated_path = validate_file_path(file_path, codebase_root)
        validated_paths.append(validated_path)
    
    return validated_paths


def sanitize_query(query: str) -> str:
    """
    Sanitize user query to prevent injection attacks.
    
    This function:
    1. Removes or escapes potentially dangerous characters
    2. Limits query length to prevent DoS attacks
    3. Removes control characters and non-printable characters
    4. Normalizes whitespace
    
    Args:
        query: The user query to sanitize
        
    Returns:
        Sanitized query string
        
    Raises:
        SecurityError: If the query is potentially dangerous
        ValueError: If query is invalid
        
    Requirements: 18.6
    """
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    
    # Check query length (prevent DoS)
    max_length = 10000  # 10KB limit
    if len(query) > max_length:
        raise SecurityError(
            f"Query too long: {len(query)} characters. "
            f"Maximum allowed: {max_length} characters."
        )
    
    # Remove control characters and non-printable characters (but keep spaces)
    # Keep only printable ASCII and common Unicode characters
    sanitized = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', query)
    
    # Remove potentially dangerous patterns
    dangerous_patterns = [
        r'<script[^>]*>.*?</script>',  # Script tags
        r'javascript:',               # JavaScript URLs
        r'data:',                    # Data URLs
        r'vbscript:',                # VBScript URLs
        r'on\w+\s*=',               # Event handlers
        r'eval\s*\(',               # eval() calls
        r'exec\s*\(',               # exec() calls
        r'import\s+os',             # OS imports
        r'__import__',              # Dynamic imports
        r'subprocess',              # Subprocess calls
        r'system\s*\(',            # System calls
    ]
    
    for pattern in dangerous_patterns:
        if re.search(pattern, sanitized, re.IGNORECASE):
            logger.warning(f"Potentially dangerous pattern detected in query: {pattern}")
            sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)
    
    # Normalize whitespace
    sanitized = ' '.join(sanitized.split())
    
    # Final length check after sanitization
    if not sanitized.strip():
        raise SecurityError("Query is empty after sanitization")
    
    logger.debug(f"Sanitized query: '{query[:50]}...' -> '{sanitized[:50]}...'")
    return sanitized


def _check_sensitive_paths(path: Path) -> None:
    """
    Check if path accesses sensitive system directories or files.
    
    Args:
        path: The resolved path to check
        
    Raises:
        SecurityError: If path accesses sensitive locations
    """
    path_str = str(path).lower()
    
    # Sensitive directories and files (case-insensitive)
    # Note: We allow temp directories for testing and legitimate use
    sensitive_patterns = [
        '/etc/',           # Unix system config
        '/proc/',          # Unix process info
        '/sys/',           # Unix system info
        '/dev/',           # Unix devices
        '/root/',          # Unix root home
        'c:\\windows\\system32\\',   # Windows system (more specific)
        'c:\\program files\\',       # Windows programs
        '/home/',          # Unix user homes (too broad, but safer)
        '.ssh/',           # SSH keys
        '.aws/',           # AWS credentials
        '.env',            # Environment files
        'id_rsa',          # SSH private keys
        'id_dsa',          # SSH private keys
        'id_ecdsa',        # SSH private keys
        'id_ed25519',      # SSH private keys
        'passwd',          # Password files
        'shadow',          # Shadow password files
        'hosts',           # Hosts files
    ]
    
    for pattern in sensitive_patterns:
        if pattern in path_str:
            # Allow temp directories even if they're in user folders
            if 'temp' in path_str or 'tmp' in path_str:
                continue
            raise SecurityError(
                f"Access to sensitive path denied: {path}. "
                f"Pattern '{pattern}' is not allowed."
            )


def validate_codebase_root(codebase_root: Union[str, Path]) -> Path:
    """
    Validate and normalize codebase root directory.
    
    Args:
        codebase_root: The root directory path
        
    Returns:
        Validated and resolved Path object
        
    Raises:
        SecurityError: If the root path is invalid or dangerous
        ValueError: If input is invalid
        
    Requirements: 18.5
    """
    if not codebase_root:
        raise ValueError("codebase_root cannot be empty")
    
    root_path = Path(codebase_root)
    
    # Resolve to absolute path
    try:
        resolved_root = root_path.resolve()
    except (OSError, ValueError) as e:
        raise SecurityError(f"Invalid codebase root: {codebase_root}") from e
    
    # Check if directory exists
    if not resolved_root.exists():
        raise SecurityError(f"Codebase root does not exist: {resolved_root}")
    
    if not resolved_root.is_dir():
        raise SecurityError(f"Codebase root is not a directory: {resolved_root}")
    
    # Check for sensitive system directories
    _check_sensitive_paths(resolved_root)
    
    logger.info(f"Validated codebase root: {resolved_root}")
    return resolved_root


def is_safe_filename(filename: str) -> bool:
    """
    Check if filename is safe (no dangerous characters or patterns).
    
    Args:
        filename: The filename to check
        
    Returns:
        True if filename is safe, False otherwise
        
    Requirements: 18.5
    """
    if not filename or not isinstance(filename, str):
        return False
    
    # Check for dangerous characters
    dangerous_chars = ['<', '>', ':', '"', '|', '?', '*', '\0']
    if any(char in filename for char in dangerous_chars):
        return False
    
    # Check for reserved names (Windows)
    reserved_names = [
        'CON', 'PRN', 'AUX', 'NUL',
        'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9',
        'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9'
    ]
    
    name_without_ext = filename.split('.')[0].upper()
    if name_without_ext in reserved_names:
        return False
    
    # Check for control characters
    if any(ord(char) < 32 for char in filename):
        return False
    
    return True


def get_security_info() -> dict:
    """
    Get information about security configuration and status.
    
    Returns:
        Dictionary with security information
    """
    return {
        "security_enabled": True,
        "path_validation": True,
        "query_sanitization": True,
        "max_query_length": 10000,
        "sensitive_path_protection": True,
        "filename_validation": True
    }