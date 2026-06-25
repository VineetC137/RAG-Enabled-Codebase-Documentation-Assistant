"""
Chunking Engine for converting parsed code nodes into semantically meaningful chunks.

This module provides the ChunkingEngine class that converts CodeNode objects
into CodeChunk objects with metadata, respecting function and class boundaries.
"""

import uuid
from typing import List
from .models import CodeNode, CodeChunk


class ChunkingEngine:
    """
    Engine for converting parsed code nodes into chunks with metadata.
    
    The ChunkingEngine respects function and class boundaries, ensuring that
    code elements are not split mid-function. Each chunk is assigned a unique
    identifier and rich metadata for retrieval.
    
    For large functions (>1000 tokens), intelligent splitting is applied while
    preserving context and including the function signature in all chunks.
    """
    
    # Maximum tokens per chunk before splitting
    MAX_TOKENS_PER_CHUNK = 1000
    
    def __init__(self, max_tokens: int = 1000):
        """
        Initialize the ChunkingEngine.
        
        Args:
            max_tokens: Maximum tokens per chunk before splitting (default: 1000)
        """
        self.max_tokens = max_tokens
    
    def chunk_code_nodes(self, nodes: List[CodeNode]) -> List[CodeChunk]:
        """
        Convert a list of CodeNode objects into CodeChunk objects.
        
        This method respects function and class boundaries, ensuring that
        no code element is split in the middle. Each chunk receives a unique
        chunk_id and complete metadata.
        
        For large functions (>max_tokens), intelligent splitting is applied
        while preserving context.
        
        Args:
            nodes: List of parsed CodeNode objects
            
        Returns:
            List of CodeChunk objects with unique IDs and metadata
            
        Raises:
            ValueError: If nodes list is invalid
        """
        if not isinstance(nodes, list):
            raise ValueError("nodes must be a list")
        
        chunks = []
        
        for node in nodes:
            # Check if node is too large and needs splitting
            if self._should_split_node(node):
                # Split large node into multiple chunks
                node_chunks = self._split_large_node(node)
                chunks.extend(node_chunks)
            else:
                # Create single chunk for normal-sized node
                metadata = self.create_chunk_metadata(node)
                chunk_id = str(uuid.uuid4())
                
                chunk = CodeChunk(
                    content=node.content,
                    metadata=metadata,
                    chunk_id=chunk_id,
                    embedding=None
                )
                
                chunks.append(chunk)
        
        return chunks
    
    def create_chunk_metadata(self, node: CodeNode) -> dict:
        """
        Create metadata dictionary for a code chunk.
        
        Builds a complete metadata dictionary with all required fields
        (file_path, node_type, name, line_range) and optional fields
        (docstring, parent, dependencies) when available.
        
        Args:
            node: CodeNode to extract metadata from
            
        Returns:
            Dictionary with file_path, node_type, name, and line_range
            
        Raises:
            ValueError: If required metadata fields are missing or invalid
        """
        # Build metadata with required fields
        metadata = {
            "file_path": node.file_path,
            "node_type": node.node_type,
            "name": node.name,
            "line_range": f"{node.start_line}-{node.end_line}",
            "start_line": node.start_line,
            "end_line": node.end_line,
            "language": node.language,
        }
        
        # Validate required fields are populated
        self._validate_metadata(metadata)
        
        # Add optional fields if present
        if node.docstring:
            metadata["has_docstring"] = True
            metadata["docstring"] = node.docstring
        else:
            metadata["has_docstring"] = False
        
        if node.parent:
            metadata["parent"] = node.parent
        
        if node.dependencies:
            metadata["dependencies"] = node.dependencies
        
        return metadata
    
    def _validate_metadata(self, metadata: dict) -> None:
        """
        Validate that metadata contains all required fields.
        
        Args:
            metadata: Metadata dictionary to validate
            
        Raises:
            ValueError: If required fields are missing or empty
        """
        required_fields = {"file_path", "node_type", "name"}
        
        for field in required_fields:
            if field not in metadata:
                raise ValueError(f"Required metadata field '{field}' is missing")
            
            value = metadata[field]
            if not value or (isinstance(value, str) and not value.strip()):
                raise ValueError(f"Required metadata field '{field}' cannot be empty")
    
    def _should_split_node(self, node: CodeNode) -> bool:
        """
        Determine if a node should be split due to size.
        
        Args:
            node: CodeNode to check
            
        Returns:
            True if node should be split, False otherwise
        """
        # Estimate token count (rough approximation: 1 token ≈ 4 characters)
        estimated_tokens = len(node.content) / 4
        return estimated_tokens > self.max_tokens
    
    def _split_large_node(self, node: CodeNode) -> List[CodeChunk]:
        """
        Split a large code node into multiple chunks while preserving context.
        
        The function signature is included in all split chunks to maintain context.
        
        Args:
            node: Large CodeNode to split
            
        Returns:
            List of CodeChunk objects representing the split node
        """
        chunks = []
        
        # Extract function signature (first line for functions/methods)
        lines = node.content.split('\n')
        signature = self._extract_signature(lines, node.node_type)
        
        # Calculate tokens per line (rough estimate)
        tokens_per_line = [len(line) / 4 for line in lines]
        
        # Split into chunks
        current_chunk_lines = []
        current_tokens = 0
        chunk_index = 0
        signature_tokens = len(signature) / 4 if signature else 0
        
        for i, line in enumerate(lines):
            line_tokens = tokens_per_line[i]
            
            # Check if adding this line would exceed limit
            # Account for signature tokens in subsequent chunks
            effective_limit = self.max_tokens - (signature_tokens if chunk_index > 0 else 0)
            
            if current_tokens + line_tokens > effective_limit and current_chunk_lines:
                # Create chunk from accumulated lines
                chunk = self._create_split_chunk(
                    node=node,
                    lines=current_chunk_lines,
                    signature=signature if chunk_index > 0 else None,
                    chunk_index=chunk_index,
                    start_line_offset=len(lines[:i - len(current_chunk_lines)])
                )
                chunks.append(chunk)
                
                # Reset for next chunk
                current_chunk_lines = []
                current_tokens = 0
                chunk_index += 1
            
            current_chunk_lines.append(line)
            current_tokens += line_tokens
        
        # Add remaining lines as final chunk
        if current_chunk_lines:
            chunk = self._create_split_chunk(
                node=node,
                lines=current_chunk_lines,
                signature=signature if chunk_index > 0 else None,
                chunk_index=chunk_index,
                start_line_offset=len(lines) - len(current_chunk_lines)
            )
            chunks.append(chunk)
        
        return chunks
    
    def _extract_signature(self, lines: List[str], node_type: str) -> str:
        """
        Extract function/method signature from code lines.
        
        Args:
            lines: Lines of code
            node_type: Type of code node
            
        Returns:
            Function signature or empty string
        """
        if node_type in ("function", "method"):
            # Find the line with 'def' keyword
            for line in lines:
                stripped = line.strip()
                if stripped.startswith('def '):
                    return line
        elif node_type == "class":
            # Find the line with 'class' keyword
            for line in lines:
                stripped = line.strip()
                if stripped.startswith('class '):
                    return line
        
        return ""
    
    def _create_split_chunk(
        self,
        node: CodeNode,
        lines: List[str],
        signature: str,
        chunk_index: int,
        start_line_offset: int
    ) -> CodeChunk:
        """
        Create a chunk from split node lines.
        
        Args:
            node: Original CodeNode
            lines: Lines for this chunk
            signature: Function signature to prepend (if not first chunk)
            chunk_index: Index of this chunk in the split sequence
            start_line_offset: Line offset from original node start
            
        Returns:
            CodeChunk object
        """
        # Build content with signature if needed
        if signature and chunk_index > 0:
            content = signature + "\n    # ... (continued)\n" + '\n'.join(lines)
        else:
            content = '\n'.join(lines)
        
        # Create metadata
        metadata = self.create_chunk_metadata(node)
        
        # Add split-specific metadata
        metadata["is_split"] = True
        metadata["split_index"] = chunk_index
        metadata["original_name"] = node.name
        
        # Adjust line range for this chunk
        chunk_start = node.start_line + start_line_offset
        chunk_end = chunk_start + len(lines) - 1
        metadata["line_range"] = f"{chunk_start}-{chunk_end}"
        metadata["start_line"] = chunk_start
        metadata["end_line"] = chunk_end
        
        # Generate unique chunk ID
        chunk_id = str(uuid.uuid4())
        
        return CodeChunk(
            content=content,
            metadata=metadata,
            chunk_id=chunk_id,
            embedding=None
        )
