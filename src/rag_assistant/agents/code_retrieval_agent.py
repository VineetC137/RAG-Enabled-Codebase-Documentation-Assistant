"""
Code Retrieval Agent for the RAG-Enabled Codebase Documentation Assistant.

This module contains the CodeRetrievalAgent class that retrieves relevant code chunks
for user queries using semantic similarity search in the vector database.
"""

import logging
from typing import List, Optional, Dict, Any

from ..models import AgentState, CodeChunk
from ..vector_database import VectorDatabase
from ..embeddings import EmbeddingGenerator


logger = logging.getLogger(__name__)


class CodeRetrievalAgent:
    """
    Agent responsible for retrieving relevant code chunks for user queries.
    
    This agent generates query embeddings and performs similarity search in the
    vector database to find the most relevant code chunks. It also implements
    reranking based on metadata to improve result quality.
    
    Attributes:
        vector_db: VectorDatabase instance for similarity search
        embedding_gen: EmbeddingGenerator for creating query embeddings
    """
    
    def __init__(self, vector_db: VectorDatabase, embedding_gen: EmbeddingGenerator):
        """
        Initialize the CodeRetrievalAgent with required components.
        
        Args:
            vector_db: VectorDatabase instance for storing and retrieving code chunks
            embedding_gen: EmbeddingGenerator for creating semantic embeddings
            
        Raises:
            ValueError: If vector_db or embedding_gen is None
        """
        if vector_db is None:
            raise ValueError("vector_db cannot be None")
        if embedding_gen is None:
            raise ValueError("embedding_gen cannot be None")
            
        self.vector_db = vector_db
        self.embedding_gen = embedding_gen
        
        logger.info("CodeRetrievalAgent initialized successfully")
    
    def retrieve(self, state: AgentState) -> AgentState:
        """
        Retrieve relevant code chunks for the query in AgentState.
        
        This method implements the core retrieval logic:
        1. Generate query embedding using EmbeddingGenerator
        2. Perform similarity search in VectorDatabase  
        3. Retrieve top 5-10 most relevant chunks
        4. Rerank results based on metadata relevance
        5. Update AgentState with retrieved chunks
        
        Args:
            state: Current agent state containing the user query
            
        Returns:
            Updated AgentState with retrieved_chunks populated
            
        Raises:
            ValueError: If state is invalid or missing required fields
            
        Requirements: 7.1, 7.2, 7.3
        """
        # Validate input state
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary (AgentState)")
        
        query = state.get("query")
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty 'query' field")
        
        logger.info(f"Starting code retrieval for query: '{query[:100]}...'")
        
        try:
            # Step 1: Generate query embedding (Requirement 7.1)
            logger.debug("Generating query embedding")
            query_embedding = self.embedding_gen.generate_query_embedding(query)
            
            # Step 2: Perform similarity search (Requirement 7.2)
            # Retrieve top 5-10 chunks as specified in Requirement 7.3
            k = 10  # Retrieve 10 chunks for better reranking options
            logger.debug(f"Performing similarity search for top {k} chunks")
            
            retrieved_chunks = self.vector_db.similarity_search(
                query_embedding=query_embedding,
                k=k
            )
            
            # Step 3: Rerank results based on metadata relevance (Requirement 7.4)
            logger.debug(f"Reranking {len(retrieved_chunks)} retrieved chunks")
            reranked_chunks = self.rerank_results(retrieved_chunks, query)
            
            # Limit to top 5-10 chunks after reranking (Requirement 7.3)
            final_chunks = reranked_chunks[:8]  # Take top 8 as a good middle ground
            
            # Step 4: Update AgentState with retrieved chunks (Requirement 7.5)
            updated_state = state.copy()
            updated_state["retrieved_chunks"] = final_chunks
            
            # Add retrieval metadata
            if "metadata" not in updated_state:
                updated_state["metadata"] = {}
            
            updated_state["metadata"]["retrieval_info"] = {
                "total_retrieved": len(retrieved_chunks),
                "after_reranking": len(final_chunks),
                "query_embedding_dimension": len(query_embedding)
            }
            
            logger.info(f"Successfully retrieved {len(final_chunks)} relevant code chunks")
            
            # Handle empty results (Requirement 7.6)
            if not final_chunks:
                logger.warning("No relevant chunks found for query")
                updated_state["metadata"]["retrieval_warning"] = (
                    "No relevant code chunks found. Consider refining your query or "
                    "checking if the codebase has been properly ingested."
                )
            
            return updated_state
            
        except Exception as e:
            logger.error(f"Code retrieval failed: {e}")
            # Return state with empty results and error info
            error_state = state.copy()
            error_state["retrieved_chunks"] = []
            if "metadata" not in error_state:
                error_state["metadata"] = {}
            error_state["metadata"]["retrieval_error"] = str(e)
            return error_state
    
    def rerank_results(self, chunks: List[CodeChunk], query: str) -> List[CodeChunk]:
        """
        Rerank retrieved chunks based on metadata relevance.
        
        This method applies boosting factors to improve result quality:
        - Chunks with docstrings get 1.1x boost (more likely to be well-documented)
        - Function chunks get 1.05x boost (often more relevant than classes)
        - Query-specific boosting based on keywords
        
        Args:
            chunks: List of retrieved code chunks to rerank
            query: Original user query for context-aware boosting
            
        Returns:
            Reranked list of code chunks, ordered by relevance score
            
        Requirement: 7.4
        """
        if not chunks:
            return chunks
        
        logger.debug(f"Reranking {len(chunks)} chunks based on metadata relevance")
        
        # Calculate boosted scores for each chunk
        scored_chunks = []
        query_lower = query.lower()
        
        for chunk in chunks:
            # Start with base score of 1.0
            score = 1.0
            metadata = chunk.metadata
            
            # Boost for chunks with docstrings (Requirement 7.4)
            if metadata.get("has_docstring", False):
                score *= 1.1
                logger.debug(f"Applied docstring boost to chunk {chunk.chunk_id}")
            
            # Boost for function chunks (Requirement 7.4)
            if metadata.get("node_type") == "function":
                score *= 1.05
                logger.debug(f"Applied function boost to chunk {chunk.chunk_id}")
            
            # Query-specific boosting
            chunk_name = metadata.get("name", "").lower()
            file_path = metadata.get("file_path", "").lower()
            
            # Boost if query contains chunk name
            if chunk_name and chunk_name in query_lower:
                score *= 1.15
                logger.debug(f"Applied name match boost to chunk {chunk.chunk_id}")
            
            # Boost if query mentions file-related terms and chunk is from relevant file
            file_keywords = ["auth", "database", "api", "util", "helper", "config", "test"]
            for keyword in file_keywords:
                if keyword in query_lower and keyword in file_path:
                    score *= 1.08
                    logger.debug(f"Applied file relevance boost to chunk {chunk.chunk_id}")
                    break
            
            # Boost for method chunks if query asks about class behavior
            if (metadata.get("node_type") == "method" and 
                any(word in query_lower for word in ["how does", "what does", "behavior", "method"])):
                score *= 1.03
                logger.debug(f"Applied method behavior boost to chunk {chunk.chunk_id}")
            
            scored_chunks.append((chunk, score))
        
        # Sort by score (descending) and return chunks
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        reranked_chunks = [chunk for chunk, score in scored_chunks]
        
        logger.debug("Reranking completed")
        return reranked_chunks
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector database for retrieval.
        
        Returns:
            Dictionary with collection information and statistics
        """
        try:
            return self.vector_db.get_collection_info()
        except Exception as e:
            logger.error(f"Failed to get retrieval stats: {e}")
            return {"error": str(e)}
    
    def validate_retrieval_setup(self) -> bool:
        """
        Validate that the retrieval agent is properly configured.
        
        Returns:
            True if setup is valid, False otherwise
        """
        try:
            # Check vector database
            db_info = self.vector_db.get_collection_info()
            if db_info.get("total_chunks", 0) == 0:
                logger.warning("Vector database contains no chunks - ingestion may be required")
                return False
            
            # Check embedding generator
            dimension = self.embedding_gen.get_embedding_dimension()
            if dimension <= 0:
                logger.error("Invalid embedding dimension")
                return False
            
            logger.info("Retrieval agent setup validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Retrieval setup validation failed: {e}")
            return False