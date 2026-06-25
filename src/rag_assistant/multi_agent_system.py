"""
Multi-Agent System for RAG-Enabled Codebase Documentation Assistant.

This module implements the MultiAgentSystem class that orchestrates multiple specialized
agents using LangGraph to process queries and generate comprehensive responses.
Uses 100% FREE local processing with no external API calls.

Author: RAG Assistant
Date: 2024
"""

import os
import logging
from typing import Dict, List, Any, Optional
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama

from .models import AgentState, CodeChunk
from .vector_database import VectorDatabase
from .query_classifier import classify_query_type
from .agents import (
    CodeRetrievalAgent,
    CodeExplainerAgent,
    DependencyMapperAgent,
    DocumentationGeneratorAgent
)

# Set up logging
logger = logging.getLogger(__name__)


class MultiAgentSystem:
    """
    Multi-agent system that orchestrates specialized agents using LangGraph.
    
    This system coordinates multiple agents to process user queries:
    1. Query classification to determine intent
    2. Code retrieval to find relevant chunks
    3. Specialized processing based on query type:
       - Code explanation for "explanation" queries
       - Dependency mapping for "dependency" queries
       - Documentation generation for "docstring", "summary", "readme" queries
    4. Result formatting with sources and metadata
    
    Uses 100% FREE local models and processing with no API costs.
    
    Attributes:
        vector_db: Vector database for code storage and retrieval
        llm: Local language model via Ollama
        retrieval_agent: Agent for retrieving relevant code chunks
        explainer_agent: Agent for generating code explanations
        dependency_agent: Agent for mapping code dependencies
        doc_agent: Agent for generating documentation
        graph: LangGraph StateGraph for workflow orchestration
    """
    
    def __init__(self, vector_db: VectorDatabase, model_name: str = "codellama"):
        """
        Initialize the MultiAgentSystem with VectorDatabase and Local LLM.
        
        Args:
            vector_db: VectorDatabase instance for code storage and retrieval
            model_name: Name of Ollama model to use (codellama, llama2, mistral)
            
        Raises:
            ValueError: If vector_db is None or invalid
            RuntimeError: If Ollama is not available or model not found
            
        Requirements: 11.1, 11.7
        """
        if not vector_db:
            raise ValueError("vector_db cannot be None")
        
        if not hasattr(vector_db, 'similarity_search'):
            raise ValueError("vector_db must have similarity_search method")
        
        if not model_name or not isinstance(model_name, str):
            raise ValueError("model_name must be a non-empty string")
        
        self.vector_db = vector_db
        self.model_name = model_name
        
        try:
            # Initialize LLM (supports multiple providers)
            from .llm_provider import LLMProvider
            
            # Check for provider configuration
            provider = os.getenv("LLM_PROVIDER", "ollama")
            api_key = os.getenv("LLM_API_KEY")
            
            self.llm = LLMProvider.create_llm(
                provider=provider,
                model_name=model_name,
                api_key=api_key,
                temperature=0.1
            )
            
            # Initialize specialized agents
            from .embeddings import EmbeddingGenerator
            embedding_generator = EmbeddingGenerator()
            
            self.retrieval_agent = CodeRetrievalAgent(
                vector_db=vector_db,
                embedding_gen=embedding_generator
            )
            
            self.explainer_agent = CodeExplainerAgent(model_name=model_name)
            self.dependency_agent = DependencyMapperAgent(vector_db=vector_db)
            self.doc_agent = DocumentationGeneratorAgent(model_name=model_name)
            
            # Build LangGraph workflow
            self.graph = self._build_graph()
            
            logger.info(f"MultiAgentSystem initialized with model '{model_name}'")
            
        except Exception as e:
            logger.error(f"Failed to initialize MultiAgentSystem: {e}")
            raise RuntimeError(
                f"Could not initialize MultiAgentSystem with model '{model_name}'. "
                f"Please ensure Ollama is installed and the model is available. "
                f"Run: ollama pull {model_name}"
            ) from e
    
    def process_query(self, query: str, max_chunks: int = 10) -> Dict[str, Any]:
        """
        Process user query through the multi-agent pipeline.
        
        This method orchestrates the complete query processing workflow:
        1. Classify query type to determine processing approach
        2. Retrieve relevant code chunks from vector database
        3. Route to appropriate specialized agent based on query type
        4. Format and return comprehensive response with sources
        
        Args:
            query: User's question or request
            max_chunks: Maximum number of code chunks to retrieve
            
        Returns:
            Dictionary with response, sources, dependencies, and metadata
            
        Raises:
            ValueError: If query is empty or invalid
            
        Requirements: 11.1, 11.7
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        
        # Sanitize query for security
        from .security import sanitize_query
        try:
            sanitized_query = sanitize_query(query)
        except Exception as e:
            logger.error(f"Query sanitization failed: {e}")
            return {
                "response": f"Query validation failed: {str(e)}",
                "sources": [],
                "dependencies": {},
                "metadata": {
                    "error": str(e),
                    "query_type": "unknown",
                    "processing_failed": True,
                    "security_error": True
                }
            }
        
        logger.info(f"Processing query: '{sanitized_query[:100]}...'")
        
        try:
            # Step 1: Classify query type
            query_type = classify_query_type(sanitized_query)
            logger.debug(f"Classified query type: {query_type}")
            
            # Step 2: Initialize agent state
            initial_state = {
                "query": sanitized_query,
                "query_type": query_type,
                "retrieved_chunks": [],
                "dependencies": {},
                "response": "",
                "metadata": {
                    "query_type": query_type,
                    "max_chunks": max_chunks,
                    "processing_steps": [],
                    "original_query_length": len(query),
                    "sanitized_query_length": len(sanitized_query)
                }
            }
            
            # Step 3: Process through LangGraph workflow
            logger.debug("Starting LangGraph workflow execution")
            final_state = self.graph.invoke(initial_state)
            
            # Step 4: Format final result
            result = self._format_result(final_state)
            
            logger.info(f"Query processing completed for type: {query_type}")
            return result
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return {
                "response": f"I encountered an error while processing your query: {str(e)}",
                "sources": [],
                "dependencies": {},
                "metadata": {
                    "error": str(e),
                    "query_type": "unknown",
                    "processing_failed": True
                }
            }
    
    def _build_graph(self) -> StateGraph:
        """
        Build LangGraph StateGraph with agent nodes and routing logic.
        
        Creates a workflow graph that:
        1. Starts with code retrieval (always needed)
        2. Routes to specialized agents based on query type
        3. Handles different query types with appropriate agents
        4. Ends with result formatting
        
        Returns:
            Configured StateGraph for multi-agent workflow
            
        Requirements: 11.2, 11.3
        """
        # Create StateGraph
        workflow = StateGraph(AgentState)
        
        # Add agent nodes
        workflow.add_node("retrieval", self._retrieval_node)
        workflow.add_node("explanation", self._explanation_node)
        workflow.add_node("dependency", self._dependency_node)
        workflow.add_node("documentation", self._documentation_node)
        
        # Define entry point - always start with retrieval
        workflow.set_entry_point("retrieval")
        
        # Add conditional routing from retrieval based on query type
        workflow.add_conditional_edges(
            "retrieval",
            self._route_query_type,
            {
                "explanation": "explanation",
                "dependency": "dependency", 
                "docstring": "documentation",
                "summary": "documentation",
                "readme": "documentation",
                "default": "explanation"  # Default to explanation for unknown types
            }
        )
        
        # All specialized nodes end the workflow
        workflow.add_edge("explanation", END)
        workflow.add_edge("dependency", END)
        workflow.add_edge("documentation", END)
        
        # Compile the graph
        return workflow.compile()
    
    def _retrieval_node(self, state: AgentState) -> AgentState:
        """
        Execute code retrieval agent to find relevant chunks.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with retrieved chunks
        """
        logger.debug("Executing retrieval node")
        
        try:
            updated_state = self.retrieval_agent.retrieve(state)
            
            # Add processing step to metadata
            if "metadata" not in updated_state:
                updated_state["metadata"] = {}
            if "processing_steps" not in updated_state["metadata"]:
                updated_state["metadata"]["processing_steps"] = []
            
            updated_state["metadata"]["processing_steps"].append({
                "step": "retrieval",
                "chunks_found": len(updated_state.get("retrieved_chunks", []))
            })
            
            return updated_state
            
        except Exception as e:
            logger.error(f"Retrieval node failed: {e}")
            state["metadata"]["retrieval_error"] = str(e)
            return state
    
    def _explanation_node(self, state: AgentState) -> AgentState:
        """
        Execute code explainer agent to generate explanations.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with explanation response
        """
        logger.debug("Executing explanation node")
        
        try:
            updated_state = self.explainer_agent.explain(state)
            
            # Add processing step to metadata
            updated_state["metadata"]["processing_steps"].append({
                "step": "explanation",
                "agent": "CodeExplainerAgent"
            })
            
            return updated_state
            
        except Exception as e:
            logger.error(f"Explanation node failed: {e}")
            state["response"] = f"Error generating explanation: {str(e)}"
            state["metadata"]["explanation_error"] = str(e)
            return state
    
    def _dependency_node(self, state: AgentState) -> AgentState:
        """
        Execute dependency mapper agent to analyze dependencies.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with dependency information
        """
        logger.debug("Executing dependency node")
        
        try:
            updated_state = self.dependency_agent.map_dependencies(state)
            
            # Add processing step to metadata
            updated_state["metadata"]["processing_steps"].append({
                "step": "dependency_mapping",
                "agent": "DependencyMapperAgent"
            })
            
            return updated_state
            
        except Exception as e:
            logger.error(f"Dependency node failed: {e}")
            state["response"] = f"Error analyzing dependencies: {str(e)}"
            state["metadata"]["dependency_error"] = str(e)
            return state
    
    def _documentation_node(self, state: AgentState) -> AgentState:
        """
        Execute documentation generator agent to create documentation.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with generated documentation
        """
        logger.debug("Executing documentation node")
        
        try:
            updated_state = self.doc_agent.generate(state)
            
            # Add processing step to metadata
            updated_state["metadata"]["processing_steps"].append({
                "step": "documentation_generation",
                "agent": "DocumentationGeneratorAgent"
            })
            
            return updated_state
            
        except Exception as e:
            logger.error(f"Documentation node failed: {e}")
            state["response"] = f"Error generating documentation: {str(e)}"
            state["metadata"]["documentation_error"] = str(e)
            return state
    
    def _route_query_type(self, state: AgentState) -> str:
        """
        Route to appropriate agent based on query type.
        
        Args:
            state: Current agent state
            
        Returns:
            Next node name to execute
            
        Requirements: 11.4, 11.5, 11.6
        """
        query_type = state.get("query_type", "explanation")
        
        # Route explanation queries to Code_Explainer_Agent
        if query_type == "explanation":
            return "explanation"
        
        # Route dependency queries to Dependency_Mapper_Agent  
        elif query_type == "dependency":
            return "dependency"
        
        # Route docstring/summary/readme queries to Documentation_Generator_Agent
        elif query_type in ["docstring", "summary", "readme"]:
            return query_type  # This maps to "documentation" in the routing dict
        
        # Default to explanation for unknown types
        else:
            logger.warning(f"Unknown query type '{query_type}', routing to explanation")
            return "default"
    
    def _format_result(self, state: AgentState) -> Dict[str, Any]:
        """
        Format final result with response, sources, dependencies, and metadata.
        
        Args:
            state: Final agent state from workflow
            
        Returns:
            Formatted result dictionary
            
        Requirements: 11.7, 12.1, 12.2, 12.3, 12.4
        """
        # Extract sources from retrieved chunks metadata
        sources = []
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        for chunk in retrieved_chunks:
            metadata = chunk.metadata
            source = {
                "file_path": metadata.get("file_path", "unknown"),
                "name": metadata.get("name", "unknown"),
                "node_type": metadata.get("node_type", "unknown"),
                "line_range": metadata.get("line_range", "unknown")
            }
            sources.append(source)
        
        # Build comprehensive result dictionary
        result = {
            "response": state.get("response", "No response generated"),
            "sources": sources,
            "dependencies": state.get("dependencies", {}),
            "metadata": {
                "query_type": state.get("query_type", "unknown"),
                "model_used": self.model_name,
                "chunks_processed": len(retrieved_chunks),
                "processing_steps": state.get("metadata", {}).get("processing_steps", []),
                "has_dependencies": len(state.get("dependencies", {})) > 0,
                "sources_count": len(sources)
            }
        }
        
        # Add any additional metadata from the state
        state_metadata = state.get("metadata", {})
        for key, value in state_metadata.items():
            if key not in result["metadata"]:
                result["metadata"][key] = value
        
        return result
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Get information about the multi-agent system.
        
        Returns:
            Dictionary with system information
        """
        return {
            "system_type": "multi_agent",
            "model_name": self.model_name,
            "is_local": True,
            "is_free": True,
            "api_cost": 0.0,
            "agents": [
                "CodeRetrievalAgent",
                "CodeExplainerAgent", 
                "DependencyMapperAgent",
                "DocumentationGeneratorAgent"
            ],
            "supported_query_types": [
                "explanation",
                "dependency",
                "docstring",
                "summary",
                "readme"
            ]
        }
    
    def validate_system_setup(self) -> bool:
        """
        Validate that the multi-agent system is properly configured.
        
        Returns:
            True if setup is valid, False otherwise
        """
        try:
            # Test all agents
            if not self.retrieval_agent.validate_retrieval_setup():
                return False
            
            if not self.explainer_agent.validate_explainer_setup():
                return False
            
            if not self.dependency_agent.validate_mapper_setup():
                return False
            
            if not self.doc_agent.validate_generator_setup():
                return False
            
            # Test basic query processing
            test_result = self.process_query("test query")
            if not isinstance(test_result, dict) or "response" not in test_result:
                return False
            
            logger.info("Multi-agent system setup validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Multi-agent system setup validation failed: {e}")
            return False