# Design Document: RAG-Enabled Codebase Documentation Assistant

## Overview

The RAG-Enabled Codebase Documentation Assistant is an intelligent system that leverages Retrieval-Augmented Generation (RAG) to help developers understand, document, and navigate codebases. The system ingests source code files, parses them with code-aware loaders, creates semantic embeddings, and stores them in a vector database. Using a multi-agent LangGraph pipeline, it retrieves relevant code snippets and generates human-readable explanations, missing docstrings, module summaries, and README drafts. The architecture combines LangChain's document processing capabilities with a specialized agent workflow to provide context-aware responses to natural language queries about code functionality, architecture, and usage patterns.

## Architecture

```mermaid
graph TD
    A[Codebase Input] --> B[Ingestion Pipeline]
    B --> C[Code Parser]
    C --> D[Chunking Engine]
    D --> E[Embedding Generator]
    E --> F[Vector Database]
    
    G[User Query] --> H[Query Router]
    H --> I[LangGraph Multi-Agent System]
    
    I --> J[Code Retrieval Agent]
    I --> K[Code Explainer Agent]
    I --> L[Dependency Mapper Agent]
    I --> M[Documentation Generator Agent]
    
    J --> F
    F --> J
    J --> K
    K --> N[LLM]
    L --> N
    M --> N
    
    N --> O[Response Formatter]
    O --> P[Output: Explanations/Docs/README]
```

## Sequence Diagrams

### Main Query Flow

```mermaid
sequenceDiagram
    participant User
    participant QueryRouter
    participant RetrievalAgent
    participant VectorDB
    participant ExplainerAgent
    participant LLM
    participant ResponseFormatter
    
    User->>QueryRouter: "How does authentication work?"
    QueryRouter->>RetrievalAgent: Route query
    RetrievalAgent->>VectorDB: Semantic search
    VectorDB-->>RetrievalAgent: Relevant code chunks
    RetrievalAgent->>ExplainerAgent: Code + Query
    ExplainerAgent->>LLM: Generate explanation
    LLM-->>ExplainerAgent: Explanation text
    ExplainerAgent->>ResponseFormatter: Format response
    ResponseFormatter-->>User: Formatted answer with code refs
```

### Ingestion Flow

```mermaid
sequenceDiagram
    participant Codebase
    participant IngestionPipeline
    participant CodeParser
    participant ChunkingEngine
    participant EmbeddingGenerator
    participant VectorDB
    
    Codebase->>IngestionPipeline: Source files
    IngestionPipeline->>CodeParser: Parse files
    CodeParser->>ChunkingEngine: AST nodes + metadata
    ChunkingEngine->>EmbeddingGenerator: Code chunks with metadata
    EmbeddingGenerator->>VectorDB: Store embeddings
    VectorDB-->>IngestionPipeline: Ingestion complete
```

## Components and Interfaces

### Component 1: Ingestion Pipeline

**Purpose**: Orchestrates the process of loading, parsing, chunking, and indexing codebase files

**Interface**:
```python
from typing import List, Dict
from pathlib import Path

class IngestionPipeline:
    def ingest_codebase(self, root_path: Path, file_patterns: List[str]) -> Dict[str, int]:
        """
        Ingest entire codebase from root directory
        
        Args:
            root_path: Root directory of codebase
            file_patterns: List of glob patterns (e.g., ["**/*.py", "**/*.md"])
            
        Returns:
            Statistics dict with counts of files, chunks, embeddings
        """
        pass
    
    def ingest_file(self, file_path: Path) -> bool:
        """Ingest single file"""
        pass
    
    def get_ingestion_status(self) -> Dict[str, any]:
        """Get current ingestion progress"""
        pass
```

**Responsibilities**:
- Discover source files matching patterns
- Coordinate parsing and chunking
- Track ingestion progress and statistics
- Handle errors and retries

### Component 2: Code Parser

**Purpose**: Parse source code files into structured AST representations with metadata

**Interface**:
```python
from typing import List, Optional
from dataclasses import dataclass

@dataclass
class CodeNode:
    node_type: str  # "function", "class", "method", "module"
    name: str
    content: str
    docstring: Optional[str]
    start_line: int
    end_line: int
    file_path: str
    parent: Optional[str]
    dependencies: List[str]

class CodeParser:
    def parse_file(self, file_path: Path, language: str) -> List[CodeNode]:
        """
        Parse source file into structured code nodes
        
        Args:
            file_path: Path to source file
            language: Programming language (python, javascript, etc.)
            
        Returns:
            List of CodeNode objects representing functions, classes, etc.
        """
        pass
    
    def extract_imports(self, file_path: Path) -> List[str]:
        """Extract import statements"""
        pass
    
    def extract_docstring(self, node: any) -> Optional[str]:
        """Extract docstring from AST node"""
        pass
```

**Responsibilities**:
- Parse Python files using AST
- Extract functions, classes, methods with boundaries
- Preserve docstrings and comments
- Extract import dependencies
- Support multiple languages (extensible)

### Component 3: Chunking Engine

**Purpose**: Split code into semantically meaningful chunks while preserving context

**Interface**:
```python
from typing import List
from dataclasses import dataclass

@dataclass
class CodeChunk:
    content: str
    metadata: Dict[str, any]  # file_path, function_name, class_name, module, line_range
    chunk_id: str
    embedding: Optional[List[float]] = None

class ChunkingEngine:
    def chunk_code_nodes(self, nodes: List[CodeNode]) -> List[CodeChunk]:
        """
        Convert code nodes into chunks with metadata
        
        Args:
            nodes: List of parsed code nodes
            
        Returns:
            List of code chunks ready for embedding
        """
        pass
    
    def create_chunk_metadata(self, node: CodeNode) -> Dict[str, any]:
        """Create metadata dict for chunk"""
        pass
```

**Responsibilities**:
- Respect function and class boundaries
- Attach rich metadata (file path, function name, module, line numbers)
- Handle large functions by splitting intelligently
- Preserve context for accurate retrieval

### Component 4: Embedding Generator

**Purpose**: Generate semantic embeddings for code chunks using FREE open-source models

**Interface**:
```python
from typing import List

class EmbeddingGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize with FREE open-source embedding model (sentence-transformers)"""
        pass
    
    def generate_embeddings(self, chunks: List[CodeChunk]) -> List[CodeChunk]:
        """
        Generate embeddings for code chunks using local model
        
        Args:
            chunks: List of code chunks without embeddings
            
        Returns:
            Same chunks with embeddings populated
        """
        pass
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for user query using local model"""
        pass
```

**Responsibilities**:
- Generate embeddings using FREE sentence-transformers models (runs locally)
- Batch processing for efficiency
- Cache embeddings to avoid recomputation
- No API costs or rate limits

### Component 5: Vector Database

**Purpose**: Store and retrieve code embeddings with metadata using FREE local database

**Interface**:
```python
from typing import List, Dict, Optional

class VectorDatabase:
    def __init__(self, db_type: str = "chroma", persist_directory: str = "./chroma_db"):
        """Initialize FREE local vector database (ChromaDB - no cloud costs)"""
        pass
    
    def store_chunks(self, chunks: List[CodeChunk]) -> bool:
        """Store code chunks with embeddings locally"""
        pass
    
    def similarity_search(
        self, 
        query_embedding: List[float], 
        k: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[CodeChunk]:
        """
        Search for similar code chunks in local database
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            filter_metadata: Optional metadata filters (e.g., {"file_path": "auth.py"})
            
        Returns:
            Top k most similar code chunks
        """
        pass
    
    def delete_by_file(self, file_path: str) -> bool:
        """Delete all chunks from a specific file"""
        pass
```

**Responsibilities**:
- Store embeddings with metadata locally (no cloud costs)
- Perform fast similarity search
- Support metadata filtering
- Persist data to disk
- Use FREE ChromaDB or FAISS (both run locally)

### Component 6: LangGraph Multi-Agent System

**Purpose**: Orchestrate multiple specialized agents to handle different query types

**Interface**:
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

class AgentState(TypedDict):
    query: str
    query_type: str  # "explanation", "docstring", "summary", "readme"
    retrieved_chunks: List[CodeChunk]
    dependencies: Dict[str, List[str]]
    response: str
    metadata: Dict[str, any]

class MultiAgentSystem:
    def __init__(self, vector_db: VectorDatabase, llm: any):
        """Initialize agent system with vector DB and LLM"""
        pass
    
    def build_graph(self) -> StateGraph:
        """Build LangGraph workflow"""
        pass
    
    def process_query(self, query: str) -> Dict[str, any]:
        """Process user query through agent pipeline"""
        pass
```

**Responsibilities**:
- Route queries to appropriate agents
- Manage agent state and transitions
- Coordinate agent collaboration
- Handle agent failures and retries

### Component 7: Code Retrieval Agent

**Purpose**: Retrieve relevant code chunks for a given query

**Interface**:
```python
class CodeRetrievalAgent:
    def __init__(self, vector_db: VectorDatabase, embedding_gen: EmbeddingGenerator):
        """Initialize retrieval agent"""
        pass
    
    def retrieve(self, state: AgentState) -> AgentState:
        """
        Retrieve relevant code chunks for query
        
        Args:
            state: Current agent state with query
            
        Returns:
            Updated state with retrieved_chunks populated
        """
        pass
    
    def rerank_results(self, chunks: List[CodeChunk], query: str) -> List[CodeChunk]:
        """Rerank retrieved chunks for relevance"""
        pass
```

**Responsibilities**:
- Generate query embeddings
- Perform similarity search
- Rerank results for relevance
- Filter by metadata if needed

### Component 8: Code Explainer Agent

**Purpose**: Generate human-readable explanations using FREE local LLM

**Interface**:
```python
class CodeExplainerAgent:
    def __init__(self, llm: any):
        """Initialize with FREE local language model (Ollama/LLaMA)"""
        pass
    
    def explain(self, state: AgentState) -> AgentState:
        """
        Generate explanation for retrieved code using local LLM
        
        Args:
            state: Agent state with query and retrieved chunks
            
        Returns:
            Updated state with response containing explanation
        """
        pass
    
    def build_prompt(self, query: str, chunks: List[CodeChunk]) -> str:
        """Build prompt for local LLM"""
        pass
```

**Responsibilities**:
- Construct prompts with code context
- Generate clear explanations using FREE local models
- Reference specific code locations
- Handle follow-up questions
- No API costs

### Component 9: Dependency Mapper Agent

**Purpose**: Map and visualize code dependencies and relationships

**Interface**:
```python
class DependencyMapperAgent:
    def __init__(self, vector_db: VectorDatabase):
        """Initialize dependency mapper"""
        pass
    
    def map_dependencies(self, state: AgentState) -> AgentState:
        """
        Map dependencies for retrieved code
        
        Args:
            state: Agent state with retrieved chunks
            
        Returns:
            Updated state with dependencies populated
        """
        pass
    
    def build_dependency_graph(self, chunks: List[CodeChunk]) -> Dict[str, List[str]]:
        """Build dependency graph from chunks"""
        pass
```

**Responsibilities**:
- Extract import relationships
- Build dependency graphs
- Identify circular dependencies
- Visualize module relationships

### Component 10: Documentation Generator Agent

**Purpose**: Generate missing docstrings, summaries, and README content using FREE local LLM

**Interface**:
```python
from typing import Literal

class DocumentationGeneratorAgent:
    def __init__(self, llm: any):
        """Initialize with FREE local language model (Ollama/LLaMA)"""
        pass
    
    def generate(self, state: AgentState) -> AgentState:
        """
        Generate documentation based on query type using local LLM
        
        Args:
            state: Agent state with query_type and retrieved chunks
            
        Returns:
            Updated state with generated documentation
        """
        pass
    
    def generate_docstring(self, code_chunk: CodeChunk) -> str:
        """Generate docstring for function/class using local model"""
        pass
    
    def generate_module_summary(self, chunks: List[CodeChunk]) -> str:
        """Generate module-level summary using local model"""
        pass
    
    def generate_readme(self, chunks: List[CodeChunk]) -> str:
        """Generate README draft using local model"""
        pass
```

**Responsibilities**:
- Generate Google/NumPy style docstrings using FREE models
- Create module summaries
- Draft README sections
- Follow documentation best practices
- No API costs

## Data Models

### Model 1: CodeNode

```python
from dataclasses import dataclass
from typing import Optional, List

@dataclass
class CodeNode:
    node_type: str  # "function", "class", "method", "module"
    name: str
    content: str
    docstring: Optional[str]
    start_line: int
    end_line: int
    file_path: str
    parent: Optional[str]
    dependencies: List[str]
    language: str
```

**Validation Rules**:
- node_type must be one of: "function", "class", "method", "module", "variable"
- name must be non-empty string
- start_line must be <= end_line
- file_path must be valid path
- language must be supported (python, javascript, typescript, etc.)

### Model 2: CodeChunk

```python
from dataclasses import dataclass
from typing import Optional, List, Dict

@dataclass
class CodeChunk:
    content: str
    metadata: Dict[str, any]
    chunk_id: str
    embedding: Optional[List[float]] = None
```

**Validation Rules**:
- content must be non-empty
- metadata must contain: file_path, node_type, name
- chunk_id must be unique
- embedding must be None or list of floats with consistent dimension

### Model 3: AgentState

```python
from typing import TypedDict, List, Dict, Optional

class AgentState(TypedDict):
    query: str
    query_type: str
    retrieved_chunks: List[CodeChunk]
    dependencies: Dict[str, List[str]]
    response: str
    metadata: Dict[str, any]
```

**Validation Rules**:
- query must be non-empty string
- query_type must be one of: "explanation", "docstring", "summary", "readme", "dependency"
- retrieved_chunks must be list (can be empty)
- response starts as empty string, populated by agents

### Model 4: IngestionStats

```python
from dataclasses import dataclass
from datetime import datetime

@dataclass
class IngestionStats:
    total_files: int
    processed_files: int
    total_chunks: int
    total_embeddings: int
    failed_files: List[str]
    start_time: datetime
    end_time: Optional[datetime]
    status: str  # "in_progress", "completed", "failed"
```

**Validation Rules**:
- total_files >= processed_files
- total_chunks >= 0
- status must be one of: "in_progress", "completed", "failed"
- end_time must be after start_time if present

## Algorithmic Pseudocode

### Main Processing Algorithm

```python
def process_query(query: str, vector_db: VectorDatabase, llm: any) -> Dict[str, any]:
    """
    Main algorithm for processing user queries through the RAG pipeline
    
    INPUT: query (user's natural language question)
           vector_db (initialized vector database)
           llm (language model instance)
    OUTPUT: result dictionary with response and metadata
    """
    # Step 1: Initialize agent state
    state = AgentState(
        query=query,
        query_type=classify_query_type(query),
        retrieved_chunks=[],
        dependencies={},
        response="",
        metadata={}
    )
    
    # Step 2: Generate query embedding
    embedding_gen = EmbeddingGenerator()
    query_embedding = embedding_gen.generate_query_embedding(query)
    
    # Step 3: Retrieve relevant code chunks
    retrieval_agent = CodeRetrievalAgent(vector_db, embedding_gen)
    state = retrieval_agent.retrieve(state)
    
    # Step 4: Route to appropriate agent based on query type
    if state["query_type"] == "explanation":
        explainer_agent = CodeExplainerAgent(llm)
        state = explainer_agent.explain(state)
    
    elif state["query_type"] == "dependency":
        dependency_agent = DependencyMapperAgent(vector_db)
        state = dependency_agent.map_dependencies(state)
    
    elif state["query_type"] in ["docstring", "summary", "readme"]:
        doc_agent = DocumentationGeneratorAgent(llm)
        state = doc_agent.generate(state)
    
    # Step 5: Format and return response
    result = {
        "response": state["response"],
        "sources": [chunk.metadata for chunk in state["retrieved_chunks"]],
        "dependencies": state["dependencies"],
        "metadata": state["metadata"]
    }
    
    return result
```

**Preconditions:**
- query is non-empty string
- vector_db is initialized and contains indexed code
- llm is properly configured (local model running via Ollama)

**Postconditions:**
- result contains non-empty response
- sources list references actual code locations
- No exceptions raised for valid inputs

**Loop Invariants:** N/A (no explicit loops in main algorithm)

### Ingestion Algorithm

```python
def ingest_codebase(root_path: Path, file_patterns: List[str]) -> IngestionStats:
    """
    Algorithm for ingesting entire codebase into vector database
    
    INPUT: root_path (root directory of codebase)
           file_patterns (list of glob patterns like ["**/*.py"])
    OUTPUT: IngestionStats with processing statistics
    """
    # Step 1: Initialize components
    stats = IngestionStats(
        total_files=0,
        processed_files=0,
        total_chunks=0,
        total_embeddings=0,
        failed_files=[],
        start_time=datetime.now(),
        end_time=None,
        status="in_progress"
    )
    
    parser = CodeParser()
    chunking_engine = ChunkingEngine()
    embedding_gen = EmbeddingGenerator()
    vector_db = VectorDatabase()
    
    # Step 2: Discover all files matching patterns
    files = []
    for pattern in file_patterns:
        files.extend(root_path.glob(pattern))
    
    stats.total_files = len(files)
    
    # Step 3: Process each file
    for file_path in files:
        try:
            # Parse file into code nodes
            language = detect_language(file_path)
            nodes = parser.parse_file(file_path, language)
            
            # Chunk code nodes
            chunks = chunking_engine.chunk_code_nodes(nodes)
            
            # Generate embeddings
            chunks_with_embeddings = embedding_gen.generate_embeddings(chunks)
            
            # Store in vector database
            vector_db.store_chunks(chunks_with_embeddings)
            
            # Update statistics
            stats.processed_files += 1
            stats.total_chunks += len(chunks)
            stats.total_embeddings += len(chunks_with_embeddings)
            
        except Exception as e:
            stats.failed_files.append(str(file_path))
            continue
    
    # Step 4: Finalize statistics
    stats.end_time = datetime.now()
    stats.status = "completed" if len(stats.failed_files) == 0 else "failed"
    
    return stats
```

**Preconditions:**
- root_path exists and is readable
- file_patterns is non-empty list
- Required components (parser, embedding_gen, vector_db) are available

**Postconditions:**
- All successfully processed files are indexed in vector_db
- stats.processed_files + len(stats.failed_files) <= stats.total_files
- stats.status reflects completion state
- stats.end_time > stats.start_time

**Loop Invariants:**
- stats.processed_files <= current iteration index
- All processed files have their chunks stored in vector_db
- stats.total_chunks equals sum of chunks from all processed files

### Code Parsing Algorithm

```python
def parse_file(file_path: Path, language: str) -> List[CodeNode]:
    """
    Algorithm for parsing source file into structured code nodes
    
    INPUT: file_path (path to source file)
           language (programming language identifier)
    OUTPUT: List of CodeNode objects
    """
    nodes = []
    
    # Step 1: Read file content
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Step 2: Parse into AST based on language
    if language == "python":
        import ast
        tree = ast.parse(content)
        
        # Step 3: Extract functions and classes
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                code_node = CodeNode(
                    node_type="function",
                    name=node.name,
                    content=ast.get_source_segment(content, node),
                    docstring=ast.get_docstring(node),
                    start_line=node.lineno,
                    end_line=node.end_lineno,
                    file_path=str(file_path),
                    parent=None,
                    dependencies=extract_function_dependencies(node),
                    language=language
                )
                nodes.append(code_node)
            
            elif isinstance(node, ast.ClassDef):
                code_node = CodeNode(
                    node_type="class",
                    name=node.name,
                    content=ast.get_source_segment(content, node),
                    docstring=ast.get_docstring(node),
                    start_line=node.lineno,
                    end_line=node.end_lineno,
                    file_path=str(file_path),
                    parent=None,
                    dependencies=extract_class_dependencies(node),
                    language=language
                )
                nodes.append(code_node)
                
                # Extract methods
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        method_node = CodeNode(
                            node_type="method",
                            name=method.name,
                            content=ast.get_source_segment(content, method),
                            docstring=ast.get_docstring(method),
                            start_line=method.lineno,
                            end_line=method.end_lineno,
                            file_path=str(file_path),
                            parent=node.name,
                            dependencies=extract_function_dependencies(method),
                            language=language
                        )
                        nodes.append(method_node)
    
    return nodes
```

**Preconditions:**
- file_path exists and is readable
- language is supported ("python", "javascript", etc.)
- File contains valid syntax for specified language

**Postconditions:**
- Returns list of CodeNode objects (may be empty for files with no functions/classes)
- Each CodeNode has valid line numbers (start_line <= end_line)
- All extracted nodes have non-empty content
- Docstrings are extracted when present

**Loop Invariants:**
- All nodes added to list have valid structure
- No duplicate nodes for same code element
- Parent-child relationships are correctly maintained

### Semantic Search Algorithm

```python
def similarity_search(
    query_embedding: List[float],
    k: int,
    vector_db: VectorDatabase,
    filter_metadata: Optional[Dict] = None
) -> List[CodeChunk]:
    """
    Algorithm for semantic similarity search in vector database
    
    INPUT: query_embedding (vector representation of query)
           k (number of results to return)
           vector_db (initialized vector database)
           filter_metadata (optional metadata filters)
    OUTPUT: List of top k most similar code chunks
    """
    # Step 1: Retrieve candidate chunks from vector database
    candidates = vector_db.query(
        query_embedding=query_embedding,
        n_results=k * 2,  # Retrieve more for reranking
        where=filter_metadata
    )
    
    # Step 2: Calculate similarity scores
    scored_chunks = []
    for chunk in candidates:
        similarity = cosine_similarity(query_embedding, chunk.embedding)
        scored_chunks.append((chunk, similarity))
    
    # Step 3: Sort by similarity score (descending)
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    
    # Step 4: Apply reranking based on metadata relevance
    reranked_chunks = []
    for chunk, score in scored_chunks[:k]:
        # Boost score if metadata matches query context
        boosted_score = score
        if chunk.metadata.get("has_docstring"):
            boosted_score *= 1.1
        if chunk.metadata.get("node_type") == "function":
            boosted_score *= 1.05
        
        reranked_chunks.append((chunk, boosted_score))
    
    # Step 5: Final sort and return top k
    reranked_chunks.sort(key=lambda x: x[1], reverse=True)
    results = [chunk for chunk, score in reranked_chunks[:k]]
    
    return results
```

**Preconditions:**
- query_embedding is non-empty list of floats
- k > 0
- vector_db is initialized and contains embeddings
- All embeddings have same dimensionality

**Postconditions:**
- Returns at most k chunks
- Results are sorted by relevance (highest first)
- All returned chunks have valid embeddings
- If filter_metadata provided, all results match filters

**Loop Invariants:**
- All processed chunks have valid similarity scores
- scored_chunks maintains descending order after sorting
- No duplicate chunks in results

## Key Functions with Formal Specifications

### Function 1: classify_query_type()

```python
def classify_query_type(query: str) -> str:
    """
    Classify user query into one of the supported query types
    
    Args:
        query: User's natural language question
        
    Returns:
        Query type: "explanation", "docstring", "summary", "readme", "dependency"
    """
    pass
```

**Preconditions:**
- query is non-empty string

**Postconditions:**
- Returns one of: "explanation", "docstring", "summary", "readme", "dependency"
- Classification is deterministic for same input
- No side effects

**Loop Invariants:** N/A

### Function 2: generate_embeddings()

```python
def generate_embeddings(chunks: List[CodeChunk]) -> List[CodeChunk]:
    """
    Generate embeddings for list of code chunks
    
    Args:
        chunks: List of code chunks without embeddings
        
    Returns:
        Same chunks with embeddings populated
    """
    pass
```

**Preconditions:**
- chunks is non-empty list
- All chunks have valid content
- Embedding model is initialized

**Postconditions:**
- All returned chunks have non-None embeddings
- Embedding dimension is consistent across all chunks
- Order of chunks is preserved
- No chunks are lost or duplicated

**Loop Invariants:**
- All processed chunks have embeddings
- Chunk count remains constant

### Function 3: build_prompt()

```python
def build_prompt(query: str, chunks: List[CodeChunk]) -> str:
    """
    Build prompt for LLM with query and retrieved code context
    
    Args:
        query: User's question
        chunks: Retrieved code chunks
        
    Returns:
        Formatted prompt string
    """
    pass
```

**Preconditions:**
- query is non-empty string
- chunks is non-empty list
- All chunks have valid content and metadata

**Postconditions:**
- Returns non-empty prompt string
- Prompt includes query and all chunk contents
- Prompt follows template format
- Code snippets are properly formatted

**Loop Invariants:**
- All chunks are included in prompt
- Prompt size stays within token limits

### Function 4: extract_function_dependencies()

```python
def extract_function_dependencies(node: ast.FunctionDef) -> List[str]:
    """
    Extract function dependencies from AST node
    
    Args:
        node: AST function definition node
        
    Returns:
        List of function/module names that this function depends on
    """
    pass
```

**Preconditions:**
- node is valid ast.FunctionDef
- node has been parsed from valid Python code

**Postconditions:**
- Returns list of dependency names (may be empty)
- All returned names are strings
- No duplicate dependencies
- Only direct dependencies included

**Loop Invariants:**
- All visited AST nodes are processed
- No dependency is added twice

## Example Usage

### Example 1: Ingest Codebase

```python
from pathlib import Path

# Initialize ingestion pipeline
pipeline = IngestionPipeline()

# Ingest Python codebase
stats = pipeline.ingest_codebase(
    root_path=Path("./my_project"),
    file_patterns=["**/*.py", "**/README.md"]
)

print(f"Processed {stats.processed_files}/{stats.total_files} files")
print(f"Created {stats.total_chunks} chunks")
print(f"Generated {stats.total_embeddings} embeddings")
```

### Example 2: Query for Code Explanation

```python
# Initialize multi-agent system with FREE local models
from langchain_community.llms import Ollama

vector_db = VectorDatabase(persist_directory="./chroma_db")
llm = Ollama(model="codellama")  # FREE local LLM via Ollama
agent_system = MultiAgentSystem(vector_db, llm)

# Ask question about code
result = agent_system.process_query(
    "How does the authentication module work?"
)

print(result["response"])
print("\nSources:")
for source in result["sources"]:
    print(f"  - {source['file_path']}:{source['name']}")
```

### Example 3: Generate Missing Docstrings

```python
# Query for functions without docstrings
result = agent_system.process_query(
    "Generate docstrings for all functions in auth.py"
)

# Result contains generated docstrings
for func_name, docstring in result["metadata"]["docstrings"].items():
    print(f"\n{func_name}:")
    print(docstring)
```

### Example 4: Create Module Summary

```python
# Generate module-level summary
result = agent_system.process_query(
    "Summarize the database module"
)

print(result["response"])
```

### Example 5: Generate README Draft

```python
# Generate README for entire codebase
result = agent_system.process_query(
    "Generate a README for this project"
)

# Save to file
with open("README_DRAFT.md", "w") as f:
    f.write(result["response"])
```

### Example 6: Map Dependencies

```python
# Visualize dependencies
result = agent_system.process_query(
    "Show me the dependencies for the API module"
)

# Result contains dependency graph
import json
print(json.dumps(result["dependencies"], indent=2))
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Embedding Dimension Consistency

*For any* set of code chunks processed by the Embedding_Generator, all generated embeddings must have identical dimensionality.

**Validates: Requirements 4.3, 15.5, 20.4**

### Property 2: Chunk Metadata Completeness

*For any* CodeChunk created by the Chunking_Engine, the metadata must contain all required fields (file_path, node_type, name, line_range) with non-empty values.

**Validates: Requirements 3.2, 3.5, 15.3**

### Property 3: Storage Round-Trip Preservation

*For any* set of CodeChunk objects with embeddings stored in the Vector_Database, retrieving all chunks should return the same number of chunks with identical content and metadata.

**Validates: Requirements 1.3, 5.2, 13.3, 20.6**

### Property 4: Parse Completeness

*For any* valid Python source file, the Code_Parser must extract all top-level functions and classes present in the file's AST.

**Validates: Requirements 2.1, 2.6**

### Property 5: CodeNode Structure Validity

*For any* CodeNode created by the Code_Parser, the node_type must be one of the valid types (function, class, method, module, variable), the name must be non-empty, and start_line must be less than or equal to end_line.

**Validates: Requirements 15.1, 15.2**

### Property 6: Chunk ID Uniqueness

*For any* set of CodeChunk objects created during ingestion, all chunk_id values must be unique within the set.

**Validates: Requirements 3.4, 15.4**

### Property 7: Query Response Completeness

*For any* valid user query processed by the Multi_Agent_System, the result must contain a non-empty response field, a sources list with at least one entry, and all required metadata fields.

**Validates: Requirements 12.1, 12.2, 20.7**

### Property 8: Zero-Cost Network Isolation

*For any* operation performed by the System during normal execution (embedding generation, vector storage, LLM inference), no network requests shall be made to external paid API services.

**Validates: Requirements 4.6, 5.7, 8.6, 10.6, 17.6, 18.1**

### Property 9: Agent State Transition Correctness

*For any* agent in the Multi_Agent_System that processes an AgentState, the agent must update the state with its results (retrieved_chunks, response, dependencies, or metadata) before returning.

**Validates: Requirements 7.5, 8.5, 9.4, 10.5**

### Property 10: Parse Idempotency

*For any* valid source file, parsing it multiple times with the Code_Parser must produce identical CodeNode results (same count, names, content, and line numbers).

**Validates: Requirement 20.5**

### Property 11: Similarity Search Result Ordering

*For any* query embedding and k value provided to the Vector_Database, the returned chunks must be ordered by decreasing similarity score to the query.

**Validates: Requirement 7.4**

### Property 12: Metadata Filter Compliance

*For any* similarity search with metadata filters provided to the Vector_Database, all returned chunks must satisfy the filter criteria.

**Validates: Requirement 5.4**

### Property 13: File Discovery Completeness

*For any* root directory and set of file patterns provided to the Ingestion_Pipeline, all files matching the patterns must be discovered recursively.

**Validates: Requirement 1.1**

### Property 14: Error Isolation During Ingestion

*For any* file that fails to parse during ingestion, the file must be added to the failed_files list, and the Ingestion_Pipeline must continue processing remaining files without termination.

**Validates: Requirements 1.5, 14.1**

### Property 15: Query Classification Validity

*For any* user query provided to the System, the classified query_type must be one of the valid types: explanation, docstring, summary, readme, or dependency.

**Validates: Requirements 6.1, 15.6**

### Property 16: Dependency Extraction Completeness

*For any* CodeNode representing a function or method, the Code_Parser must extract all import dependencies and function calls present in the node's AST.

**Validates: Requirement 2.3**

### Property 17: Parent-Child Relationship Preservation

*For any* class parsed by the Code_Parser, all methods within the class must be extracted as separate CodeNode objects with the parent field correctly referencing the class name.

**Validates: Requirement 2.4**

### Property 18: Incremental Update Correctness

*For any* file re-ingested through the Ingestion_Pipeline, the old chunks for that file must be deleted from the Vector_Database before new chunks are stored, ensuring no duplicate chunks exist for the same file.

**Validates: Requirements 13.1, 13.2**

### Property 19: Prompt Construction Completeness

*For any* query and set of retrieved chunks provided to the Code_Explainer_Agent, the constructed prompt must contain both the original query text and the content from all retrieved chunks.

**Validates: Requirement 8.2**

### Property 20: Dependency Graph Structure Validity

*For any* set of retrieved chunks processed by the Dependency_Mapper_Agent, the resulting dependency graph must be a valid dictionary mapping module names to lists of dependency names.

**Validates: Requirement 9.2**

### Property 21: Documentation Format Compliance

*For any* docstring generated by the Documentation_Generator_Agent, the output must follow either Google or NumPy docstring style conventions.

**Validates: Requirement 10.2**

### Property 22: README Section Completeness

*For any* README generated by the Documentation_Generator_Agent, the output must contain sections for overview, installation, usage, and architecture.

**Validates: Requirement 10.4**

### Property 23: Code Reference Format Consistency

*For any* code location referenced in a response, the System must format it as "file_path:function_name (lines X-Y)" where X and Y are valid line numbers.

**Validates: Requirement 12.5**

### Property 24: Retrieval Result Count Bounds

*For any* query processed by the Code_Retrieval_Agent, the number of retrieved chunks must be between 5 and 10 (or fewer if insufficient chunks exist in the database).

**Validates: Requirement 7.3**

### Property 25: Language Detection Correctness

*For any* file with a recognized extension (.py, .js, .ts, etc.), the Code_Parser must correctly detect the programming language from the file extension.

**Validates: Requirement 19.1**

### Property 26: Security Input Validation

*For any* file path provided to the System, the path must be validated to prevent directory traversal attacks (no "../" sequences that escape the codebase root).

**Validates: Requirement 18.5**

### Property 27: Query Sanitization

*For any* user query provided to the System, special characters that could enable injection attacks must be sanitized before processing.

**Validates: Requirement 18.6**

### Property 28: Offline Functionality

*For any* operation after initial model downloads, the System must function correctly with network connectivity disabled, demonstrating complete offline capability.

**Validates: Requirement 17.7**

### Property 29: Local Storage Verification

*For any* embedding or metadata stored by the System, the data must reside in the local Vector_Database directory and not be transmitted to external cloud services.

**Validates: Requirements 18.2, 18.3**

### Property 30: Performance Response Time

*For any* query processed against a codebase of up to 1000 files, the System must return results within 2 seconds.

**Validates: Requirement 16.4**

## Error Handling

### Error Scenario 1: File Parsing Failure

**Condition**: Source file contains syntax errors or unsupported language constructs
**Response**: Log error with file path and line number, skip file, continue processing
**Recovery**: Add file to failed_files list in IngestionStats, allow retry mechanism

### Error Scenario 2: Embedding Generation Failure

**Condition**: Local model loading error or insufficient memory
**Response**: Retry with smaller batch size or lighter model
**Recovery**: If all retries fail, cache chunks for later processing, continue with other files

### Error Scenario 3: Vector Database Connection Failure

**Condition**: Database unavailable or connection timeout
**Response**: Raise DatabaseConnectionError with clear message
**Recovery**: Implement connection pooling and automatic reconnection

### Error Scenario 4: Empty Retrieval Results

**Condition**: No relevant code chunks found for query
**Response**: Return helpful message suggesting query refinement
**Recovery**: Provide query suggestions based on available code structure

### Error Scenario 5: LLM Generation Failure

**Condition**: Local LLM returns error or runs out of memory
**Response**: Retry with smaller context window or lighter model
**Recovery**: If all retries fail, return cached response or fallback message

### Error Scenario 6: Invalid Query Type

**Condition**: Query cannot be classified into supported types
**Response**: Default to "explanation" type
**Recovery**: Log unclassified query for future training data

### Error Scenario 7: Malformed Code Chunk

**Condition**: Code chunk missing required metadata or content
**Response**: Skip chunk, log warning with chunk_id
**Recovery**: Continue processing other chunks, report in statistics

## Testing Strategy

### Unit Testing Approach

Test each component in isolation with mocked dependencies:

- **CodeParser**: Test with sample Python files containing various constructs (functions, classes, decorators, async functions)
- **ChunkingEngine**: Verify chunk boundaries respect function/class boundaries
- **EmbeddingGenerator**: Mock API calls, test batching and retry logic
- **VectorDatabase**: Test CRUD operations, similarity search, metadata filtering
- **Agents**: Test each agent with predefined state inputs and verify outputs

Coverage goals: 80% line coverage, 90% branch coverage for core components

### Property-Based Testing Approach

Use property-based testing to verify invariants across random inputs:

**Property Test Library**: hypothesis (Python)

**Test Properties**:
1. **Embedding Dimension Consistency**: For any list of chunks, all embeddings have same dimension
2. **Chunk Metadata Completeness**: Every chunk has required metadata fields
3. **Parse Idempotency**: Parsing same file twice produces identical results
4. **Retrieval Ordering**: Retrieved chunks are ordered by decreasing similarity
5. **No Data Loss**: Number of chunks stored equals number of chunks retrieved
6. **Query Response Non-Empty**: Any valid query produces non-empty response

**Example Property Test**:
```python
from hypothesis import given, strategies as st

@given(st.lists(st.text(min_size=10), min_size=1))
def test_embedding_dimension_consistency(code_contents):
    chunks = [CodeChunk(content=c, metadata={}, chunk_id=str(i)) 
              for i, c in enumerate(code_contents)]
    
    embedding_gen = EmbeddingGenerator()
    chunks_with_embeddings = embedding_gen.generate_embeddings(chunks)
    
    dimensions = [len(chunk.embedding) for chunk in chunks_with_embeddings]
    assert len(set(dimensions)) == 1
```

### Integration Testing Approach

Test end-to-end workflows with real components:

1. **Ingestion Pipeline Test**: Ingest small test codebase, verify all files processed
2. **Query Pipeline Test**: Run queries against test database, verify responses
3. **Multi-Agent Workflow Test**: Test agent coordination and state transitions
4. **Database Persistence Test**: Verify data persists across restarts

Use test fixtures with sample codebases of varying complexity.

## Performance Considerations

### Ingestion Performance
- **Batch Processing**: Process files in parallel using multiprocessing (4-8 workers)
- **Embedding Batching**: Generate embeddings in batches of 100 chunks to reduce API calls
- **Incremental Updates**: Support incremental ingestion for changed files only
- **Target**: Process 1000 Python files in under 10 minutes

### Query Performance
- **Vector Search Optimization**: Use approximate nearest neighbor (ANN) algorithms
- **Caching**: Cache frequent queries and embeddings
- **Result Limiting**: Retrieve top 5-10 chunks by default
- **Target**: Return query results in under 2 seconds

### Memory Management
- **Streaming**: Process large files in streaming mode
- **Chunk Size Limits**: Limit chunks to 1000 tokens max
- **Database Pagination**: Use pagination for large result sets
- **Target**: Support codebases up to 100K files with 16GB RAM

### Scalability
- **Horizontal Scaling**: Support distributed vector databases (Pinecone, Weaviate)
- **Load Balancing**: Distribute queries across multiple LLM instances
- **Async Processing**: Use async/await for I/O operations

## Security Considerations

### Code Privacy
- **Local Processing**: Support fully local deployment with open-source models
- **Data Encryption**: Encrypt vector database at rest
- **Access Control**: Implement authentication for API endpoints

### Local Model Security
- **Model Verification**: Verify model checksums before loading
- **Resource Limits**: Set memory and CPU limits for local models
- **Rate Limiting**: Implement rate limiting to prevent resource exhaustion

### Input Validation
- **Query Sanitization**: Sanitize user queries to prevent injection attacks
- **File Path Validation**: Validate file paths to prevent directory traversal
- **Content Filtering**: Filter sensitive information from code before embedding

### Dependency Security
- **Dependency Scanning**: Regularly scan dependencies for vulnerabilities
- **Minimal Dependencies**: Use minimal set of trusted dependencies
- **Version Pinning**: Pin dependency versions for reproducibility

## Dependencies (100% FREE & Open-Source)

### Core Dependencies (All FREE)
- **LangChain** (>=0.1.0): Document loaders, text splitters, embeddings - FREE
- **LangChain-Community** (>=0.0.20): Community integrations for Ollama - FREE
- **LangGraph** (>=0.0.20): Multi-agent workflow orchestration - FREE
- **sentence-transformers** (>=2.2.0): FREE local embeddings (all-MiniLM-L6-v2, all-mpnet-base-v2)
- **ChromaDB** (>=0.4.0): FREE local vector database (no cloud costs)
- **Ollama**: FREE local LLM runtime (codellama, llama2, mistral, etc.)
- **Python** (>=3.10): Runtime environment - FREE

### Language Support (All FREE)
- **ast** (stdlib): Python AST parsing - FREE (built-in)
- **tree-sitter** (optional): Multi-language parsing support - FREE
- **tree-sitter-python**: Python grammar for tree-sitter - FREE
- **tree-sitter-javascript**: JavaScript grammar (optional) - FREE

### Utilities (All FREE)
- **numpy**: Vector operations - FREE
- **pydantic**: Data validation - FREE
- **pytest**: Testing framework - FREE
- **hypothesis**: Property-based testing - FREE

### LLM Options (All FREE & Local)
- **Ollama Models**: codellama (7B/13B/34B), llama2, mistral, phi - FREE
- **Alternative**: llama-cpp-python with GGUF models - FREE
- **Alternative**: GPT4All for offline inference - FREE

### Vector Database Options (All FREE & Local)
- **ChromaDB**: Primary choice, runs locally - FREE
- **FAISS**: Facebook's similarity search library - FREE
- **Qdrant**: Can run locally in Docker - FREE

### Optional UI (All FREE)
- **Streamlit**: Web UI for demo - FREE
- **Gradio**: Alternative UI framework - FREE
- **FastAPI**: REST API server - FREE

### Development Dependencies (All FREE)
- **black**: Code formatting - FREE
- **mypy**: Type checking - FREE
- **ruff**: Linting - FREE
- **pre-commit**: Git hooks - FREE

### Installation Notes
**Zero-Cost Setup:**
1. Install Ollama: `curl -fsSL https://ollama.com/install.sh | sh` (FREE)
2. Pull a model: `ollama pull codellama` (FREE, ~4GB download)
3. Install Python packages: `pip install langchain langchain-community langgraph sentence-transformers chromadb` (FREE)
4. No API keys needed, no cloud costs, runs 100% locally
