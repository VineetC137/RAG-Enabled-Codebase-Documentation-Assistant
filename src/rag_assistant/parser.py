"""
Code parsing module for extracting structured information from source files.

This module provides the CodeParser class for parsing Python source code
using the AST (Abstract Syntax Tree) module to extract functions, classes,
and methods with their metadata.
"""

import ast
from pathlib import Path
from typing import List, Optional, Union
from .models import CodeNode


def detect_language(file_path: Path) -> str:
    """
    Detect programming language from file extension.
    
    Args:
        file_path: Path to source file
        
    Returns:
        Language identifier string (e.g., "python", "javascript", "typescript")
        
    Raises:
        ValueError: If file extension is not recognized
    """
    extension = file_path.suffix.lower()
    
    # Map file extensions to language identifiers
    extension_map = {
        '.py': 'python',
        '.pyw': 'python',
        '.js': 'javascript',
        '.jsx': 'javascript',
        '.ts': 'typescript',
        '.tsx': 'typescript',
        '.java': 'java',
        '.go': 'go',
        '.rs': 'rust',
        '.c': 'c',
        '.cpp': 'cpp',
        '.cc': 'cpp',
        '.cxx': 'cpp',
        '.h': 'c',
        '.hpp': 'cpp',
        '.rb': 'ruby',
        '.php': 'php',
        '.swift': 'swift',
        '.kt': 'kotlin',
        '.kts': 'kotlin',
        '.cs': 'csharp',
        '.scala': 'scala',
        '.r': 'r',
        '.m': 'objective-c',
        '.sh': 'shell',
        '.bash': 'shell',
    }
    
    if extension not in extension_map:
        raise ValueError(f"Unsupported file extension: {extension}")
    
    return extension_map[extension]


class CodeParser:
    """
    Parser for extracting structured code elements from source files.
    
    Currently supports Python files using the ast module. Designed to be
    extensible for additional languages in the future.
    """
    
    def parse_file(self, file_path: Path, language: str = None) -> List[CodeNode]:
        """
        Parse source file into structured code nodes.
        
        Args:
            file_path: Path to source file
            language: Programming language (optional, auto-detected if not provided)
            
        Returns:
            List of CodeNode objects representing functions, classes, and methods
            
        Raises:
            ValueError: If language is not supported or cannot be detected
            SyntaxError: If file contains syntax errors (includes file path and line number)
            FileNotFoundError: If file does not exist
        """
        # Auto-detect language if not provided
        if language is None:
            try:
                language = detect_language(file_path)
            except ValueError as e:
                raise ValueError(f"Cannot detect language for {file_path}: {e}")
        
        if language != "python":
            raise ValueError(f"Unsupported language: {language}. Only 'python' is currently supported.")
        
        # Read file content
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {file_path}")
        except UnicodeDecodeError as e:
            raise IOError(f"Error decoding file {file_path}: {e}. File may not be valid UTF-8.")
        except Exception as e:
            raise IOError(f"Error reading file {file_path}: {e}")
        
        # Parse Python AST
        try:
            tree = ast.parse(content, filename=str(file_path))
        except SyntaxError as e:
            # Enhanced error message with file path and line number
            error_msg = f"Syntax error in {file_path}"
            if e.lineno:
                error_msg += f" at line {e.lineno}"
                if e.offset:
                    error_msg += f", column {e.offset}"
            if e.msg:
                error_msg += f": {e.msg}"
            if e.text:
                error_msg += f"\n  {e.text.rstrip()}"
                if e.offset:
                    error_msg += f"\n  {' ' * (e.offset - 1)}^"
            raise SyntaxError(error_msg) from e
        
        # Extract code nodes
        nodes = []
        file_path_str = str(file_path)
        
        # Only process top-level nodes (not nested)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                # Extract top-level function node
                code_node = self._extract_function_node(
                    node, content, file_path_str, language, parent=None
                )
                nodes.append(code_node)
            
            elif isinstance(node, ast.ClassDef):
                # Extract class node
                class_node = self._extract_class_node(
                    node, content, file_path_str, language
                )
                nodes.append(class_node)
                
                # Extract methods from the class
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) or isinstance(item, ast.AsyncFunctionDef):
                        method_node = self._extract_function_node(
                            item, content, file_path_str, language, parent=node.name
                        )
                        nodes.append(method_node)
        
        return nodes
    
    def _extract_function_node(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
        content: str,
        file_path: str,
        language: str,
        parent: Optional[str] = None
    ) -> CodeNode:
        """
        Extract a CodeNode from an AST function definition.
        
        Args:
            node: AST FunctionDef node
            content: Full file content
            file_path: Path to source file
            language: Programming language
            parent: Name of parent class (if this is a method)
            
        Returns:
            CodeNode representing the function or method
        """
        # Determine node type (function or method)
        node_type = "method" if parent else "function"
        
        # Extract function name
        name = node.name
        
        # Extract docstring
        docstring = ast.get_docstring(node)
        
        # Extract line numbers
        start_line = node.lineno
        end_line = node.end_lineno if node.end_lineno else start_line
        
        # Extract source code content
        func_content = ast.get_source_segment(content, node)
        if func_content is None:
            # Fallback: extract lines manually
            lines = content.split('\n')
            func_content = '\n'.join(lines[start_line - 1:end_line])
        
        # Extract dependencies (imports and function calls)
        dependencies = self._extract_function_dependencies(node)
        
        return CodeNode(
            node_type=node_type,
            name=name,
            content=func_content,
            docstring=docstring,
            start_line=start_line,
            end_line=end_line,
            file_path=file_path,
            parent=parent,
            dependencies=dependencies,
            language=language
        )
    
    def _extract_class_node(
        self,
        node: ast.ClassDef,
        content: str,
        file_path: str,
        language: str
    ) -> CodeNode:
        """
        Extract a CodeNode from an AST class definition.
        
        Args:
            node: AST ClassDef node
            content: Full file content
            file_path: Path to source file
            language: Programming language
            
        Returns:
            CodeNode representing the class
        """
        # Extract class name
        name = node.name
        
        # Extract docstring
        docstring = ast.get_docstring(node)
        
        # Extract line numbers
        start_line = node.lineno
        end_line = node.end_lineno if node.end_lineno else start_line
        
        # Extract source code content
        class_content = ast.get_source_segment(content, node)
        if class_content is None:
            # Fallback: extract lines manually
            lines = content.split('\n')
            class_content = '\n'.join(lines[start_line - 1:end_line])
        
        # Extract dependencies (base classes and imports)
        dependencies = self._extract_class_dependencies(node)
        
        return CodeNode(
            node_type="class",
            name=name,
            content=class_content,
            docstring=docstring,
            start_line=start_line,
            end_line=end_line,
            file_path=file_path,
            parent=None,
            dependencies=dependencies,
            language=language
        )
    
    def _extract_function_dependencies(self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> List[str]:
        """
        Extract dependencies from a function node.
        
        This includes function calls and name references within the function body.
        
        Args:
            node: AST FunctionDef node
            
        Returns:
            List of dependency names (function calls, variable references)
        """
        dependencies = []
        
        # Walk the function body to find Name and Call nodes
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                # Extract function call names
                if isinstance(child.func, ast.Name):
                    dependencies.append(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    # For method calls like obj.method(), extract the method name
                    dependencies.append(child.func.attr)
            elif isinstance(child, ast.Name):
                # Extract variable/function references
                if isinstance(child.ctx, (ast.Load, ast.Store)):
                    dependencies.append(child.id)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_dependencies = []
        for dep in dependencies:
            if dep not in seen:
                seen.add(dep)
                unique_dependencies.append(dep)
        
        return unique_dependencies
    
    def _extract_class_dependencies(self, node: ast.ClassDef) -> List[str]:
        """
        Extract dependencies from a class node.
        
        This includes base classes and any imports or references in the class body.
        
        Args:
            node: AST ClassDef node
            
        Returns:
            List of dependency names (base classes, etc.)
        """
        dependencies = []
        
        # Extract base classes
        for base in node.bases:
            if isinstance(base, ast.Name):
                dependencies.append(base.id)
            elif isinstance(base, ast.Attribute):
                # For qualified names like module.ClassName
                dependencies.append(base.attr)
        
        # Remove duplicates
        return list(set(dependencies))
    
    def extract_imports(self, file_path: Path) -> List[str]:
        """
        Extract import statements from a Python file.
        
        Args:
            file_path: Path to source file
            
        Returns:
            List of imported module names
            
        Raises:
            FileNotFoundError: If file does not exist
            SyntaxError: If file contains syntax errors (includes file path and line number)
        """
        # Read file content
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {file_path}")
        except UnicodeDecodeError as e:
            raise IOError(f"Error decoding file {file_path}: {e}. File may not be valid UTF-8.")
        
        # Parse Python AST
        try:
            tree = ast.parse(content, filename=str(file_path))
        except SyntaxError as e:
            # Enhanced error message with file path and line number
            error_msg = f"Syntax error in {file_path}"
            if e.lineno:
                error_msg += f" at line {e.lineno}"
                if e.offset:
                    error_msg += f", column {e.offset}"
            if e.msg:
                error_msg += f": {e.msg}"
            if e.text:
                error_msg += f"\n  {e.text.rstrip()}"
                if e.offset:
                    error_msg += f"\n  {' ' * (e.offset - 1)}^"
            raise SyntaxError(error_msg) from e
        
        imports = []
        
        # Extract import statements
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_imports = []
        for imp in imports:
            if imp not in seen:
                seen.add(imp)
                unique_imports.append(imp)
        
        return unique_imports
    
    def extract_docstring(self, node: ast.AST) -> Optional[str]:
        """
        Extract docstring from an AST node.
        
        Args:
            node: AST node (FunctionDef, ClassDef, or Module)
            
        Returns:
            Docstring text if present, None otherwise
        """
        return ast.get_docstring(node)
