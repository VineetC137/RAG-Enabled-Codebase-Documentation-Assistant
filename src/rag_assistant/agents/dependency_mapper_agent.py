"""
Dependency Mapper Agent for RAG-Enabled Codebase Documentation Assistant.

This module implements the DependencyMapperAgent class that analyzes code chunks
to extract import relationships, build dependency graphs, and detect circular dependencies.
Uses 100% FREE local processing with no external API calls.

Author: RAG Assistant
Date: 2024
"""

import logging
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict, deque

from ..models import AgentState, CodeChunk
from ..vector_database import VectorDatabase

# Set up logging
logger = logging.getLogger(__name__)


class DependencyMapperAgent:
    """
    Agent responsible for mapping code dependencies and building dependency graphs.
    
    This agent analyzes retrieved code chunks to extract import relationships,
    build dependency graphs, and detect circular dependencies. All processing
    happens locally with no external API calls.
    
    Attributes:
        vector_db: Vector database instance for retrieving code chunks
    """
    
    def __init__(self, vector_db: VectorDatabase):
        """
        Initialize the DependencyMapperAgent with vector database.
        
        Args:
            vector_db: VectorDatabase instance for code retrieval
            
        Raises:
            ValueError: If vector_db is None or invalid
            
        Requirements: 9.1
        """
        if not vector_db:
            raise ValueError("vector_db cannot be None")
        
        if not hasattr(vector_db, 'similarity_search'):
            raise ValueError("vector_db must have similarity_search method")
        
        self.vector_db = vector_db
        
        logger.info("DependencyMapperAgent initialized successfully")
    
    def map_dependencies(self, state: AgentState) -> AgentState:
        """
        Map dependencies for retrieved code chunks and update AgentState.
        
        This method implements the core dependency mapping logic:
        1. Validate AgentState has retrieved chunks
        2. Extract import relationships from code chunks
        3. Build dependency graph
        4. Detect circular dependencies
        5. Update AgentState with dependency information
        
        Args:
            state: Agent state with retrieved chunks
            
        Returns:
            Updated AgentState with dependencies field populated
            
        Raises:
            ValueError: If state is invalid or missing required fields
            
        Requirements: 9.1, 9.4
        """
        # Validate input state
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary (AgentState)")
        
        retrieved_chunks = state.get("retrieved_chunks", [])
        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list")
        
        logger.info(f"Starting dependency mapping for {len(retrieved_chunks)} code chunks")
        
        try:
            # Handle case with no retrieved chunks
            if not retrieved_chunks:
                logger.warning("No code chunks provided for dependency mapping")
                updated_state = state.copy()
                updated_state["dependencies"] = {}
                
                if "metadata" not in updated_state:
                    updated_state["metadata"] = {}
                updated_state["metadata"]["dependency_status"] = "no_chunks_found"
                
                return updated_state
            
            # Step 1: Build dependency graph from chunks (Requirement 9.2)
            logger.debug("Building dependency graph from code chunks")
            dependency_graph = self.build_dependency_graph(retrieved_chunks)
            
            # Step 2: Detect circular dependencies (Requirement 9.3)
            logger.debug("Detecting circular dependencies")
            circular_deps = self.detect_circular_dependencies(dependency_graph)
            
            # Step 3: Update AgentState with dependency information (Requirement 9.4)
            updated_state = state.copy()
            updated_state["dependencies"] = dependency_graph
            
            # Add dependency metadata
            if "metadata" not in updated_state:
                updated_state["metadata"] = {}
            
            updated_state["metadata"]["dependency_info"] = {
                "total_modules": len(dependency_graph),
                "total_dependencies": sum(len(deps) for deps in dependency_graph.values()),
                "circular_dependencies": circular_deps,
                "has_circular_deps": len(circular_deps) > 0
            }
            
            logger.info(f"Dependency mapping completed: {len(dependency_graph)} modules, "
                       f"{len(circular_deps)} circular dependencies")
            return updated_state
            
        except Exception as e:
            logger.error(f"Dependency mapping failed: {e}")
            # Return state with error message
            error_state = state.copy()
            error_state["dependencies"] = {}
            
            if "metadata" not in error_state:
                error_state["metadata"] = {}
            error_state["metadata"]["dependency_error"] = str(e)
            
            return error_state
    
    def build_dependency_graph(self, chunks: List[CodeChunk]) -> Dict[str, List[str]]:
        """
        Build dependency graph from code chunks by extracting import relationships.
        
        Analyzes code chunks to extract import statements and build a dictionary
        mapping module names to their dependencies.
        
        Args:
            chunks: List of code chunks to analyze
            
        Returns:
            Dictionary mapping module names to lists of dependencies
            
        Requirements: 9.2
        """
        if not chunks:
            return {}
        
        logger.debug(f"Building dependency graph from {len(chunks)} chunks")
        
        dependency_graph = defaultdict(list)
        
        for chunk in chunks:
            try:
                # Get module name from chunk metadata
                metadata = chunk.metadata
                file_path = metadata.get("file_path", "")
                
                if not file_path:
                    continue
                
                # Convert file path to module name (e.g., "src/utils/helper.py" -> "src.utils.helper")
                module_name = self._file_path_to_module_name(file_path)
                
                # Extract imports from chunk content
                imports = self._extract_imports_from_content(chunk.content)
                
                # Add imports to dependency graph
                if imports:
                    dependency_graph[module_name].extend(imports)
                    # Remove duplicates while preserving order
                    dependency_graph[module_name] = list(dict.fromkeys(dependency_graph[module_name]))
                else:
                    # Ensure module exists in graph even if it has no dependencies
                    if module_name not in dependency_graph:
                        dependency_graph[module_name] = []
                
            except Exception as e:
                logger.warning(f"Failed to process chunk for dependency extraction: {e}")
                continue
        
        # Convert defaultdict to regular dict
        result = dict(dependency_graph)
        
        logger.debug(f"Built dependency graph with {len(result)} modules")
        return result
    
    def detect_circular_dependencies(self, dependency_graph: Dict[str, List[str]]) -> List[List[str]]:
        """
        Detect circular dependencies in the dependency graph using DFS.
        
        Uses depth-first search to detect cycles in the dependency graph.
        Returns all circular dependency chains found.
        
        Args:
            dependency_graph: Dictionary mapping modules to their dependencies
            
        Returns:
            List of circular dependency chains (each chain is a list of module names)
            
        Requirements: 9.3, 9.5
        """
        if not dependency_graph:
            return []
        
        logger.debug("Detecting circular dependencies using DFS")
        
        # Track visited nodes and recursion stack
        visited = set()
        rec_stack = set()
        circular_deps = []
        
        def dfs(node: str, path: List[str]) -> None:
            """Depth-first search to detect cycles."""
            if node in rec_stack:
                # Found a cycle - extract the circular part
                cycle_start = path.index(node)
                cycle = path[cycle_start:] + [node]
                circular_deps.append(cycle)
                return
            
            if node in visited:
                return
            
            visited.add(node)
            rec_stack.add(node)
            
            # Visit all dependencies
            for dependency in dependency_graph.get(node, []):
                if dependency in dependency_graph:  # Only follow dependencies that exist in our graph
                    dfs(dependency, path + [node])
            
            rec_stack.remove(node)
        
        # Run DFS from each unvisited node
        for module in dependency_graph:
            if module not in visited:
                dfs(module, [])
        
        logger.debug(f"Found {len(circular_deps)} circular dependencies")
        return circular_deps
    
    def _file_path_to_module_name(self, file_path: str) -> str:
        """
        Convert file path to Python module name.
        
        Args:
            file_path: File path (e.g., "src/utils/helper.py")
            
        Returns:
            Module name (e.g., "src.utils.helper")
        """
        if not file_path:
            return ""
        
        # Remove file extension
        if file_path.endswith('.py'):
            file_path = file_path[:-3]
        
        # Replace path separators with dots
        module_name = file_path.replace('/', '.').replace('\\', '.')
        
        # Remove leading dots
        module_name = module_name.lstrip('.')
        
        return module_name
    
    def _extract_imports_from_content(self, content: str) -> List[str]:
        """
        Extract import statements from code content.
        
        Parses code content to find import statements and extract module names.
        
        Args:
            content: Code content to analyze
            
        Returns:
            List of imported module names
        """
        if not content:
            return []
        
        imports = []
        lines = content.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            # Handle "import module" statements
            if line.startswith('import '):
                # Extract module name after "import "
                import_part = line[7:].strip()
                
                # Handle multiple imports (import a, b, c)
                if ',' in import_part:
                    modules = [m.strip() for m in import_part.split(',')]
                    imports.extend(modules)
                else:
                    # Handle "import module as alias"
                    if ' as ' in import_part:
                        module = import_part.split(' as ')[0].strip()
                        imports.append(module)
                    else:
                        imports.append(import_part)
            
            # Handle "from module import ..." statements
            elif line.startswith('from ') and ' import ' in line:
                # Extract module name between "from " and " import"
                from_part = line[5:].strip()
                import_index = from_part.find(' import ')
                if import_index > 0:
                    module = from_part[:import_index].strip()
                    imports.append(module)
        
        # Clean up imports - remove relative imports and invalid names
        cleaned_imports = []
        for imp in imports:
            imp = imp.strip()
            # Skip relative imports (starting with .) and empty imports
            if imp and not imp.startswith('.') and imp.replace('_', '').replace('.', '').isalnum():
                cleaned_imports.append(imp)
        
        return cleaned_imports
    
    def get_dependency_info(self) -> Dict[str, Any]:
        """
        Get information about the dependency mapper agent.
        
        Returns:
            Dictionary with agent information
        """
        return {
            "agent_type": "dependency_mapper",
            "is_local": True,
            "is_free": True,
            "api_cost": 0.0,
            "capabilities": [
                "import_extraction",
                "dependency_graph_building", 
                "circular_dependency_detection"
            ]
        }
    
    def validate_mapper_setup(self) -> bool:
        """
        Validate that the dependency mapper agent is properly configured.
        
        Returns:
            True if setup is valid, False otherwise
        """
        try:
            # Test vector database availability
            if not hasattr(self.vector_db, 'similarity_search'):
                return False
            
            # Test basic functionality with sample data
            test_chunks = [
                CodeChunk(
                    content="import os\nfrom typing import List",
                    metadata={
                        "file_path": "test.py",
                        "node_type": "module",
                        "name": "test",
                        "line_range": "1-2"
                    },
                    chunk_id="test_chunk"
                )
            ]
            
            dependency_graph = self.build_dependency_graph(test_chunks)
            if not isinstance(dependency_graph, dict):
                return False
            
            circular_deps = self.detect_circular_dependencies(dependency_graph)
            if not isinstance(circular_deps, list):
                return False
            
            logger.info("Dependency mapper agent setup validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Dependency mapper setup validation failed: {e}")
            return False