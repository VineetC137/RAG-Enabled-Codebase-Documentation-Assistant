# Implementation Plan: RAG-Enabled Codebase Documentation Assistant

## Overview

This implementation plan breaks down the RAG-Enabled Codebase Documentation Assistant into discrete coding tasks. The system uses 100% FREE open-source technologies (Ollama, sentence-transformers, ChromaDB, LangChain, LangGraph) to provide zero-cost codebase documentation and querying capabilities. Implementation follows a bottom-up approach: core data models → parsing and chunking → embedding and storage → agents → orchestration → CLI interface.

## Tasks

- [x] 1. Set up project structure and core dependencies
  - Create project directory structure (src/, tests/, data/, models/)
  - Create pyproject.toml with all FREE dependencies (langchain, langchain-community, langgraph, sentence-transformers, chromadb, pytest, hypothesis)
  - Create requirements.txt for pip installation
  - Set up .gitignore for Python projects
  - Create README.md with installation instructions for Ollama and local models
  - _Requirements: 17.1, 17.2, 17.3, 17.4_

- [x] 2. Implement core data models with validation
  - [x] 2.1 Create CodeNode dataclass with validation
    - Implement CodeNode with fields: node_type, name, content, docstring, start_line, end_line, file_path, parent, dependencies, language
    - Add validation: node_type in allowed values, name non-empty, start_line <= end_line
    - _Requirements: 2.2, 15.1, 15.2_
  
  - [ ]* 2.2 Write property test for CodeNode validation
    - **Property 5: CodeNode Structure Validity**
    - **Validates: Requirements 15.1, 15.2**
  
  - [x] 2.3 Create CodeChunk dataclass with validation
    - Implement CodeChunk with fields: content, metadata, chunk_id, embedding
    - Add validation: content non-empty, metadata contains required fields, chunk_id unique
    - _Requirements: 3.2, 15.3, 15.4_
  
  - [ ]* 2.4 Write property test for CodeChunk metadata completeness
    - **Property 2: Chunk Metadata Completeness**
    - **Validates: Requirements 3.2, 3.5, 15.3**
  
  - [x] 2.5 Create AgentState TypedDict with validation
    - Implement AgentState with fields: query, query_type, retrieved_chunks, dependencies, response, metadata
    - Add validation: query non-empty, query_type in allowed values
    - _Requirements: 11.1, 15.6_
  
  - [x] 2.6 Create IngestionStats dataclass
    - Implement IngestionStats with fields: total_files, processed_files, total_chunks, total_embeddings, failed_files, start_time, end_time, status
    - Add validation: total_files >= processed_files, status in allowed values
    - _Requirements: 1.4, 1.6_

- [ ] 3. Implement Code Parser component
  - [x] 3.1 Create CodeParser class with Python AST parsing
    - Implement parse_file() method using ast module to extract functions, classes, methods
    - Extract node metadata: name, content, docstring, line numbers, file path
    - Handle ast.FunctionDef and ast.ClassDef nodes
    - _Requirements: 2.1, 2.2, 19.2_
  
  - [x] 3.2 Implement dependency extraction
    - Implement extract_imports() to extract import statements from AST
    - Implement extract_function_dependencies() to find function calls within nodes
    - Store dependencies in CodeNode.dependencies list
    - _Requirements: 2.3, 16.1_
  
  - [x] 3.3 Implement parent-child relationship tracking
    - Extract methods from classes and set parent field to class name
    - Ensure all methods reference their containing class
    - _Requirements: 2.4_
  
  - [x] 3.4 Add language detection and error handling
    - Implement detect_language() based on file extension
    - Handle syntax errors with descriptive error messages including file path and line number
    - _Requirements: 2.5, 19.1_
  
  - [ ]* 3.5 Write property test for parse completeness
    - **Property 4: Parse Completeness**
    - **Validates: Requirements 2.1, 2.6**
  
  - [ ]* 3.6 Write property test for parse idempotency
    - **Property 10: Parse Idempotency**
    - **Validates: Requirement 20.5**
  
  - [ ]* 3.7 Write property test for parent-child relationship preservation
    - **Property 17: Parent-Child Relationship Preservation**
    - **Validates: Requirement 2.4**
  
  - [ ]* 3.8 Write unit tests for CodeParser edge cases
    - Test parsing files with decorators, async functions, nested classes
    - Test error handling for syntax errors
    - _Requirements: 2.5, 20.1_

- [ ] 4. Implement Chunking Engine component
  - [x] 4.1 Create ChunkingEngine class
    - Implement chunk_code_nodes() to convert CodeNode list to CodeChunk list
    - Respect function and class boundaries (no splitting mid-function)
    - Generate unique chunk_id for each chunk using UUID
    - _Requirements: 3.1, 3.4_
  
  - [x] 4.2 Implement metadata attachment
    - Implement create_chunk_metadata() to build metadata dict with file_path, node_type, name, line_range
    - Ensure all required metadata fields are populated
    - _Requirements: 3.2_
  
  - [x] 4.3 Add intelligent splitting for large functions
    - Split functions larger than 1000 tokens while preserving context
    - Include function signature in all split chunks
    - _Requirements: 3.3_
  
  - [ ]* 4.4 Write property test for chunk ID uniqueness
    - **Property 6: Chunk ID Uniqueness**
    - **Validates: Requirements 3.4, 15.4**
  
  - [ ]* 4.5 Write unit tests for ChunkingEngine
    - Test boundary respect, metadata completeness, large function splitting
    - _Requirements: 3.5, 20.1_

- [x] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement Embedding Generator component with FREE local models
  - [x] 6.1 Create EmbeddingGenerator class using sentence-transformers
    - Initialize with FREE model "all-MiniLM-L6-v2" (runs locally, no API)
    - Implement generate_embeddings() for batch processing of CodeChunk list
    - Implement generate_query_embedding() for single query strings
    - _Requirements: 4.1, 4.2, 4.4, 17.2_
  
  - [x] 6.2 Implement batch processing for efficiency
    - Process chunks in batches of 100 to optimize performance
    - Add progress tracking for large batches
    - _Requirements: 4.5, 16.2_
  
  - [x] 6.3 Add embedding dimension validation
    - Validate all embeddings have consistent dimensionality
    - Raise error if dimension mismatch detected
    - _Requirements: 4.3_
  
  - [x] 6.4 Ensure zero-cost operation
    - Verify no API keys required, no external API calls made
    - Add assertion to prevent network requests during embedding generation
    - _Requirements: 4.6, 17.6, 18.1_
  
  - [ ]* 6.5 Write property test for embedding dimension consistency
    - **Property 1: Embedding Dimension Consistency**
    - **Validates: Requirements 4.3, 15.5, 20.4**
  
  - [ ]* 6.6 Write unit tests for EmbeddingGenerator
    - Test batch processing, query embedding, error handling
    - _Requirements: 20.1_

- [ ] 7. Implement Vector Database component with FREE local storage
  - [x] 7.1 Create VectorDatabase class using ChromaDB
    - Initialize ChromaDB with local persistence directory
    - Implement store_chunks() to store CodeChunk list with embeddings and metadata
    - Implement similarity_search() with query embedding, k, and optional metadata filters
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 17.3_
  
  - [x] 7.2 Implement metadata filtering
    - Support filtering by file_path, node_type, name during similarity search
    - Apply filters using ChromaDB's where clause
    - _Requirements: 5.4_
  
  - [x] 7.3 Implement file deletion for incremental updates
    - Implement delete_by_file() to remove all chunks for a specific file path
    - _Requirements: 5.5, 13.1_
  
  - [x] 7.4 Add persistence and reload functionality
    - Ensure data persists to disk automatically
    - Verify data reloads correctly on restart
    - _Requirements: 5.6_
  
  - [x] 7.5 Ensure zero-cost operation
    - Verify no cloud services or external connections required
    - Add assertion to prevent network requests during database operations
    - _Requirements: 5.7, 17.6, 18.2_
  
  - [ ]* 7.6 Write property test for storage round-trip preservation
    - **Property 3: Storage Round-Trip Preservation**
    - **Validates: Requirements 1.3, 5.2, 13.3, 20.6**
  
  - [ ]* 7.7 Write property test for similarity search result ordering
    - **Property 11: Similarity Search Result Ordering**
    - **Validates: Requirement 7.4**
  
  - [ ]* 7.8 Write property test for metadata filter compliance
    - **Property 12: Metadata Filter Compliance**
    - **Validates: Requirement 5.4**
  
  - [ ]* 7.9 Write unit tests for VectorDatabase
    - Test CRUD operations, similarity search, metadata filtering, persistence
    - _Requirements: 20.1_

- [x] 8. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 9. Implement Ingestion Pipeline component
  - [x] 9.1 Create IngestionPipeline class
    - Implement ingest_codebase() to orchestrate file discovery, parsing, chunking, embedding, storage
    - Implement ingest_file() for single file ingestion
    - Implement get_ingestion_status() to track progress
    - _Requirements: 1.1, 1.2, 1.3, 1.6_
  
  - [x] 9.2 Implement file discovery with glob patterns
    - Use pathlib.Path.glob() to discover files matching patterns recursively
    - Support multiple patterns (e.g., ["**/*.py", "**/*.md"])
    - _Requirements: 1.1_
  
  - [x] 9.3 Implement parallel processing for performance
    - Use multiprocessing with 4-8 worker processes to process files in parallel
    - Coordinate workers to update shared statistics
    - _Requirements: 16.1_
  
  - [x] 9.4 Implement error handling and recovery
    - Catch parsing errors, add failed files to failed_files list, continue processing
    - Implement retry logic for embedding generation failures with smaller batch sizes
    - _Requirements: 1.5, 14.1, 14.2, 14.3_
  
  - [x] 9.5 Implement incremental update support
    - Delete existing chunks for file before re-ingesting
    - Return statistics for updated file only
    - _Requirements: 13.1, 13.2, 13.3, 13.4_
  
  - [ ]* 9.6 Write property test for file discovery completeness
    - **Property 13: File Discovery Completeness**
    - **Validates: Requirement 1.1**
  
  - [ ]* 9.7 Write property test for error isolation during ingestion
    - **Property 14: Error Isolation During Ingestion**
    - **Validates: Requirements 1.5, 14.1**
  
  - [ ]* 9.8 Write property test for incremental update correctness
    - **Property 18: Incremental Update Correctness**
    - **Validates: Requirements 13.1, 13.2**
  
  - [ ]* 9.9 Write integration test for end-to-end ingestion
    - Test ingestion of sample codebase, verify all files processed, chunks stored
    - _Requirements: 20.3_

- [ ] 10. Implement query classification
  - [x] 10.1 Create classify_query_type() function
    - Classify queries into: explanation, docstring, summary, readme, dependency
    - Use keyword matching: "how does", "explain" → explanation
    - Use keyword matching: "generate docstring", "add documentation" → docstring
    - Use keyword matching: "summarize", "overview" → summary
    - Use keyword matching: "create README", "generate README" → readme
    - Use keyword matching: "dependencies", "imports" → dependency
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_
  
  - [ ]* 10.2 Write property test for query classification validity
    - **Property 15: Query Classification Validity**
    - **Validates: Requirements 6.1, 15.6**
  
  - [ ]* 10.3 Write unit tests for query classification
    - Test various query phrasings for each category
    - _Requirements: 20.1_

- [ ] 11. Implement Code Retrieval Agent
  - [x] 11.1 Create CodeRetrievalAgent class
    - Initialize with VectorDatabase and EmbeddingGenerator
    - Implement retrieve() method that takes AgentState and returns updated AgentState
    - Generate query embedding, perform similarity search, retrieve top 5-10 chunks
    - _Requirements: 7.1, 7.2, 7.3_
  
  - [x] 11.2 Implement reranking based on metadata
    - Implement rerank_results() to boost scores for chunks with docstrings or specific node types
    - Apply boosting: has_docstring → 1.1x, node_type=function → 1.05x
    - _Requirements: 7.4_
  
  - [x] 11.3 Update AgentState with retrieved chunks
    - Populate retrieved_chunks field in AgentState
    - Handle empty results with warning log
    - _Requirements: 7.5, 7.6_
  
  - [ ]* 11.4 Write property test for retrieval result count bounds
    - **Property 24: Retrieval Result Count Bounds**
    - **Validates: Requirement 7.3**
  
  - [ ]* 11.5 Write unit tests for CodeRetrievalAgent
    - Test retrieval, reranking, state updates, empty results
    - _Requirements: 20.1_

- [x] 12. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 13. Implement Code Explainer Agent with FREE local LLM
  - [x] 13.1 Create CodeExplainerAgent class using Ollama
    - Initialize with FREE local LLM via Ollama (codellama model)
    - Implement explain() method that takes AgentState and returns updated AgentState
    - _Requirements: 8.1, 8.6, 17.4_
  
  - [x] 13.2 Implement prompt construction
    - Implement build_prompt() to create prompt with query and retrieved code chunks
    - Include code context with file paths and line numbers
    - _Requirements: 8.2_
  
  - [x] 13.3 Implement LLM generation with error handling
    - Send prompt to Local_LLM via Ollama API
    - Handle generation failures with retry using smaller context window
    - Implement fallback message if all retries fail
    - _Requirements: 8.3, 14.6, 14.7_
  
  - [x] 13.4 Format response with code references
    - Format code locations as "file_path:function_name (lines X-Y)"
    - Update AgentState response field
    - _Requirements: 8.4, 8.5, 12.5_
  
  - [x] 13.5 Ensure zero-cost operation
    - Verify no paid APIs used, only local Ollama
    - _Requirements: 8.6, 17.6, 18.3_
  
  - [ ]* 13.6 Write property test for prompt construction completeness
    - **Property 19: Prompt Construction Completeness**
    - **Validates: Requirement 8.2**
  
  - [ ]* 13.7 Write unit tests for CodeExplainerAgent
    - Test prompt building, LLM generation, error handling, response formatting
    - _Requirements: 20.1_

- [ ] 14. Implement Dependency Mapper Agent
  - [x] 14.1 Create DependencyMapperAgent class
    - Initialize with VectorDatabase
    - Implement map_dependencies() method that takes AgentState and returns updated AgentState
    - _Requirements: 9.1_
  
  - [x] 14.2 Implement dependency graph construction
    - Implement build_dependency_graph() to extract import relationships from chunks
    - Build dictionary mapping module names to lists of dependencies
    - _Requirements: 9.2_
  
  - [x] 14.3 Implement circular dependency detection
    - Detect circular dependencies using graph traversal
    - Include circular dependencies in response metadata
    - _Requirements: 9.3, 9.5_
  
  - [x] 14.4 Update AgentState with dependency graph
    - Populate dependencies field in AgentState
    - _Requirements: 9.4_
  
  - [ ]* 14.5 Write property test for dependency graph structure validity
    - **Property 20: Dependency Graph Structure Validity**
    - **Validates: Requirement 9.2**
  
  - [ ]* 14.6 Write property test for dependency extraction completeness
    - **Property 16: Dependency Extraction Completeness**
    - **Validates: Requirement 2.3**
  
  - [ ]* 14.7 Write unit tests for DependencyMapperAgent
    - Test dependency extraction, graph building, circular dependency detection
    - _Requirements: 20.1_

- [ ] 15. Implement Documentation Generator Agent with FREE local LLM
  - [x] 15.1 Create DocumentationGeneratorAgent class using Ollama
    - Initialize with FREE local LLM via Ollama (codellama model)
    - Implement generate() method that takes AgentState and returns updated AgentState
    - Route to appropriate generation method based on query_type
    - _Requirements: 10.1, 10.6, 17.4_
  
  - [x] 15.2 Implement docstring generation
    - Implement generate_docstring() to create Google or NumPy style docstrings
    - Generate docstrings for functions and classes from retrieved chunks
    - _Requirements: 10.2_
  
  - [x] 15.3 Implement module summary generation
    - Implement generate_module_summary() to create module-level summaries
    - Describe purpose and key components
    - _Requirements: 10.3_
  
  - [x] 15.4 Implement README generation
    - Implement generate_readme() to create README drafts
    - Include sections: overview, installation, usage, architecture
    - _Requirements: 10.4_
  
  - [x] 15.5 Update AgentState with generated documentation
    - Populate response field with generated content
    - _Requirements: 10.5_
  
  - [x] 15.6 Ensure zero-cost operation
    - Verify no paid APIs used, only local Ollama
    - _Requirements: 10.6, 17.6, 18.3_
  
  - [ ]* 15.7 Write property test for documentation format compliance
    - **Property 21: Documentation Format Compliance**
    - **Validates: Requirement 10.2**
  
  - [ ]* 15.8 Write property test for README section completeness
    - **Property 22: README Section Completeness**
    - **Validates: Requirement 10.4**
  
  - [ ]* 15.9 Write unit tests for DocumentationGeneratorAgent
    - Test docstring generation, module summary, README generation
    - _Requirements: 20.1_

- [ ] 16. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 17. Implement Multi-Agent System with LangGraph
  - [x] 17.1 Create MultiAgentSystem class
    - Initialize with VectorDatabase and Local_LLM
    - Implement process_query() method to orchestrate agent pipeline
    - _Requirements: 11.1, 11.7_
  
  - [x] 17.2 Implement LangGraph workflow
    - Implement build_graph() to create StateGraph with agent nodes
    - Add nodes: retrieval_agent, explainer_agent, dependency_agent, doc_agent
    - Define edges based on query_type routing
    - _Requirements: 11.2, 11.3_
  
  - [x] 17.3 Implement query type routing
    - Route explanation queries to Code_Explainer_Agent
    - Route dependency queries to Dependency_Mapper_Agent
    - Route docstring/summary/readme queries to Documentation_Generator_Agent
    - _Requirements: 11.4, 11.5, 11.6_
  
  - [x] 17.4 Implement result formatting
    - Build result dictionary with response, sources, dependencies, metadata
    - Extract sources from retrieved_chunks metadata
    - _Requirements: 11.7, 12.1, 12.2, 12.3, 12.4_
  
  - [ ]* 17.5 Write property test for agent state transition correctness
    - **Property 9: Agent State Transition Correctness**
    - **Validates: Requirements 7.5, 8.5, 9.4, 10.5**
  
  - [ ]* 17.6 Write property test for query response completeness
    - **Property 7: Query Response Completeness**
    - **Validates: Requirements 12.1, 12.2, 20.7**
  
  - [ ]* 17.7 Write integration test for multi-agent workflow
    - Test end-to-end query processing through all agents
    - _Requirements: 20.3_

- [ ] 18. Implement security and validation
  - [x] 18.1 Add input validation for file paths
    - Validate file paths to prevent directory traversal attacks
    - Reject paths containing "../" sequences that escape codebase root
    - _Requirements: 18.5_
  
  - [x] 18.2 Add query sanitization
    - Sanitize user queries to prevent injection attacks
    - Escape special characters before processing
    - _Requirements: 18.6_
  
  - [x] 18.3 Add encryption support for vector database
    - Implement optional encryption at rest for ChromaDB persistence
    - _Requirements: 18.4_
  
  - [ ]* 18.4 Write property test for security input validation
    - **Property 26: Security Input Validation**
    - **Validates: Requirement 18.5**
  
  - [ ]* 18.5 Write property test for query sanitization
    - **Property 27: Query Sanitization**
    - **Validates: Requirement 18.6**

- [ ] 19. Implement CLI interface
  - [ ] 19.1 Create CLI entry point with argparse
    - Create main.py with commands: ingest, query, update, status
    - Add arguments: --root-path, --patterns, --query, --file-path
    - _Requirements: 1.1, 1.2, 13.1_
  
  - [ ] 19.2 Implement ingest command
    - Call IngestionPipeline.ingest_codebase() with provided root path and patterns
    - Display progress and statistics
    - _Requirements: 1.1, 1.2, 1.4_
  
  - [ ] 19.3 Implement query command
    - Call MultiAgentSystem.process_query() with provided query
    - Display formatted response with sources
    - _Requirements: 11.7, 12.1, 12.2_
  
  - [ ] 19.4 Implement update command for incremental updates
    - Call IngestionPipeline.ingest_file() for specific file
    - Display update statistics
    - _Requirements: 13.1, 13.2, 13.3, 13.4_
  
  - [ ] 19.5 Implement status command
    - Call IngestionPipeline.get_ingestion_status()
    - Display current ingestion progress
    - _Requirements: 1.6_
  
  - [ ]* 19.6 Write integration test for CLI commands
    - Test all CLI commands with sample inputs
    - _Requirements: 20.3_

- [ ] 20. Implement performance optimizations
  - [ ] 20.1 Add caching for frequent queries
    - Implement query result caching with LRU cache
    - Cache query embeddings to avoid recomputation
    - _Requirements: 16.3_
  
  - [ ] 20.2 Add streaming mode for large files
    - Process large files in streaming mode to limit memory usage
    - _Requirements: 16.5_
  
  - [ ] 20.3 Optimize vector search with ANN algorithms
    - Configure ChromaDB to use approximate nearest neighbor algorithms
    - _Requirements: 16.3_
  
  - [ ]* 20.4 Write property test for performance response time
    - **Property 30: Performance Response Time**
    - **Validates: Requirement 16.4**

- [ ] 21. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 22. Implement zero-cost verification and offline functionality
  - [ ] 22.1 Add network isolation verification
    - Implement test to verify no network requests made during normal operation
    - Mock network layer and assert no external API calls
    - _Requirements: 17.6, 18.1_
  
  - [ ] 22.2 Add offline functionality test
    - Test system functionality with network disabled
    - Verify all operations work after initial model downloads
    - _Requirements: 17.7_
  
  - [ ] 22.3 Add local storage verification
    - Verify all embeddings and metadata stored locally
    - Assert no data transmitted to external services
    - _Requirements: 18.2, 18.3_
  
  - [ ]* 22.4 Write property test for zero-cost network isolation
    - **Property 8: Zero-Cost Network Isolation**
    - **Validates: Requirements 4.6, 5.7, 8.6, 10.6, 17.6, 18.1**
  
  - [ ]* 22.5 Write property test for offline functionality
    - **Property 28: Offline Functionality**
    - **Validates: Requirement 17.7**
  
  - [ ]* 22.6 Write property test for local storage verification
    - **Property 29: Local Storage Verification**
    - **Validates: Requirements 18.2, 18.3**

- [ ] 23. Add multi-language support foundation
  - [ ] 23.1 Implement language detection
    - Extend detect_language() to support .js, .ts, .java, .go, .rs extensions
    - _Requirements: 19.1_
  
  - [ ] 23.2 Add extensible parser architecture
    - Create abstract Parser base class
    - Implement PythonParser as concrete implementation
    - Document how to add parsers for other languages using tree-sitter
    - _Requirements: 19.2, 19.3, 19.5_
  
  - [ ] 23.3 Add unsupported language handling
    - Log warning and skip files with unsupported languages
    - _Requirements: 19.4_
  
  - [ ]* 23.4 Write property test for language detection correctness
    - **Property 25: Language Detection Correctness**
    - **Validates: Requirement 19.1**
  
  - [ ]* 23.5 Write unit tests for multi-language support
    - Test language detection, parser extensibility, unsupported language handling
    - _Requirements: 20.1_

- [ ] 24. Create comprehensive documentation
  - [ ] 24.1 Write installation guide
    - Document Ollama installation steps
    - Document model download steps (ollama pull codellama)
    - Document Python package installation (pip install -r requirements.txt)
    - Emphasize zero-cost setup
    - _Requirements: 17.1, 17.2, 17.3, 17.4_
  
  - [ ] 24.2 Write usage guide
    - Document CLI commands with examples
    - Document ingestion workflow
    - Document query examples for each query type
    - _Requirements: 1.1, 11.7_
  
  - [ ] 24.3 Write architecture documentation
    - Document component interactions
    - Document data flow through the system
    - Document agent workflow
    - _Requirements: 11.1, 11.2, 11.3_
  
  - [ ] 24.4 Write developer guide
    - Document how to add support for new languages
    - Document how to extend with new agents
    - Document testing strategy
    - _Requirements: 19.5, 20.1, 20.2, 20.3_

- [ ] 25. Final integration and validation
  - [ ] 25.1 Run full test suite
    - Execute all unit tests, property tests, integration tests
    - Verify 80% line coverage achieved
    - _Requirements: 20.1, 20.2, 20.3_
  
  - [ ] 25.2 Test with real codebase
    - Ingest a real Python codebase (e.g., a popular open-source project)
    - Run various query types and validate responses
    - Measure performance metrics
    - _Requirements: 16.4, 16.6_
  
  - [ ] 25.3 Verify zero-cost constraint
    - Confirm no API keys required
    - Confirm no network requests to paid services
    - Confirm full offline functionality
    - _Requirements: 17.5, 17.6, 17.7_
  
  - [ ] 25.4 Verify privacy and security
    - Confirm all processing happens locally
    - Confirm no data sent to external services
    - Confirm input validation prevents attacks
    - _Requirements: 18.1, 18.2, 18.3, 18.5, 18.6_

- [ ] 26. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- All components use 100% FREE open-source technologies (zero API costs)
- Property tests validate universal correctness properties across random inputs
- Unit tests validate specific examples and edge cases
- Integration tests validate end-to-end workflows
- Checkpoints ensure incremental validation at reasonable breaks
- Each task references specific requirements for traceability
- Implementation uses Python throughout (as specified in design document)
- Local models: sentence-transformers for embeddings, Ollama/codellama for LLM
- Local storage: ChromaDB for vector database
- No paid APIs: OpenAI, Anthropic, Cohere, etc. are NOT used
