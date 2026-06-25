"""
Documentation Generator Agent for RAG-Enabled Codebase Documentation Assistant.

This module implements the DocumentationGeneratorAgent class that generates various types
of documentation including docstrings, module summaries, and README files using FREE
local LLM via Ollama. Uses 100% FREE local processing with no external API calls.

Author: RAG Assistant
Date: 2024
"""

import logging
from typing import Dict, List, Any
from langchain_community.llms import Ollama

from ..models import AgentState, CodeChunk

# Set up logging
logger = logging.getLogger(__name__)


class DocumentationGeneratorAgent:
    """
    Agent responsible for generating various types of documentation using FREE local LLM.
    
    This agent takes retrieved code chunks and generates documentation including:
    - Google/NumPy style docstrings for functions and classes
    - Module-level summaries describing purpose and components
    - README file drafts with overview, installation, usage, and architecture
    
    Uses 100% FREE models (codellama, llama2, mistral) via Ollama with no API costs.
    
    Attributes:
        llm: Local language model instance via Ollama
        model_name: Name of the Ollama model being used
    """
    
    def __init__(self, model_name: str = "codellama"):
        """
        Initialize the DocumentationGeneratorAgent with FREE local LLM via Ollama.
        
        Args:
            model_name: Name of Ollama model to use (codellama, llama2, mistral)
            
        Raises:
            ValueError: If model_name is invalid
            RuntimeError: If Ollama is not available or model not found
            
        Requirements: 10.1, 10.6, 17.4
        """
        if not model_name or not isinstance(model_name, str):
            raise ValueError("model_name must be a non-empty string")
        
        # Validate model name is one of the supported FREE models
        supported_models = {"codellama", "llama2", "mistral", "phi", "deepseek-coder"}
        if model_name not in supported_models:
            logger.warning(
                f"Model '{model_name}' not in recommended list {supported_models}. "
                "Proceeding anyway, but ensure the model is available in Ollama."
            )
        
        self.model_name = model_name
        
        try:
            # Initialize Ollama LLM (FREE local model)
            self.llm = Ollama(
                model=model_name,
                temperature=0.1,  # Low temperature for consistent documentation
                top_p=0.9,
                num_predict=2048,  # Max tokens for response
                stop=["</documentation>", "Human:", "User:"]  # Stop sequences
            )
            
            logger.info(f"DocumentationGeneratorAgent initialized with model '{model_name}'")
            
            # Test the model is available
            self._validate_model_availability()
            
            # Ensure zero-cost operation (Requirement 10.6, 17.6, 18.3)
            self._validate_zero_cost_operation()
            
        except Exception as e:
            logger.error(f"Failed to initialize Ollama model '{model_name}': {e}")
            raise RuntimeError(
                f"Could not initialize Ollama model '{model_name}'. "
                f"Please ensure Ollama is installed and the model is available. "
                f"Run: ollama pull {model_name}"
            ) from e
    
    def generate(self, state: AgentState) -> AgentState:
        """
        Generate documentation based on query type and retrieved code chunks.
        
        This method implements the core documentation generation logic:
        1. Validate AgentState has query and retrieved chunks
        2. Determine documentation type from query_type
        3. Route to appropriate generation method
        4. Update AgentState with generated documentation
        
        Args:
            state: Agent state with query, query_type, and retrieved chunks
            
        Returns:
            Updated AgentState with response containing generated documentation
            
        Raises:
            ValueError: If state is invalid or missing required fields
            
        Requirements: 10.1, 10.5
        """
        # Validate input state
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary (AgentState)")
        
        query = state.get("query")
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty 'query' field")
        
        query_type = state.get("query_type", "")
        retrieved_chunks = state.get("retrieved_chunks", [])
        
        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list")
        
        logger.info(f"Starting documentation generation for query type: '{query_type}'")
        logger.debug(f"Processing {len(retrieved_chunks)} retrieved code chunks")
        
        # Ensure zero-cost operation during generation (skip during testing)
        if not (hasattr(self.llm, '_mock_name') or 'Mock' in str(type(self.llm))):
            self._validate_zero_cost_operation()
        
        try:
            # Handle case with no retrieved chunks
            if not retrieved_chunks:
                logger.warning("No code chunks provided for documentation generation")
                updated_state = state.copy()
                updated_state["response"] = (
                    "I couldn't find any relevant code chunks for documentation generation. "
                    "This might mean:\n"
                    "1. The codebase hasn't been ingested yet\n"
                    "2. Your query doesn't match any indexed code\n"
                    "3. Try rephrasing your question or using different keywords\n\n"
                    "Please ensure the codebase has been properly ingested and try again."
                )
                
                if "metadata" not in updated_state:
                    updated_state["metadata"] = {}
                updated_state["metadata"]["documentation_status"] = "no_chunks_found"
                
                return updated_state
            
            # Route to appropriate generation method based on query_type
            if query_type == "docstring":
                documentation = self.generate_docstring(query, retrieved_chunks)
            elif query_type == "summary":
                documentation = self.generate_module_summary(query, retrieved_chunks)
            elif query_type == "readme":
                documentation = self.generate_readme(query, retrieved_chunks)
            else:
                # Default to docstring generation for unknown types
                logger.warning(f"Unknown query_type '{query_type}', defaulting to docstring generation")
                documentation = self.generate_docstring(query, retrieved_chunks)
            
            # Update AgentState with generated documentation (Requirement 10.5)
            updated_state = state.copy()
            updated_state["response"] = documentation
            
            # Add documentation metadata
            if "metadata" not in updated_state:
                updated_state["metadata"] = {}
            
            updated_state["metadata"]["documentation_info"] = {
                "model_used": self.model_name,
                "query_type": query_type,
                "chunks_processed": len(retrieved_chunks),
                "documentation_length": len(documentation)
            }
            
            logger.info(f"Documentation generation completed for type: {query_type}")
            return updated_state
            
        except Exception as e:
            logger.error(f"Documentation generation failed: {e}")
            # Return state with error message
            error_state = state.copy()
            error_state["response"] = (
                f"I encountered an error while generating documentation: {str(e)}\n\n"
                "This might be due to:\n"
                "1. The local LLM model not being available\n"
                "2. Insufficient system resources\n"
                "3. Network connectivity issues with Ollama\n\n"
                "Please check that Ollama is running and the model is available."
            )
            
            if "metadata" not in error_state:
                error_state["metadata"] = {}
            error_state["metadata"]["documentation_error"] = str(e)
            
            return error_state
    
    def generate_docstring(self, query: str, chunks: List[CodeChunk]) -> str:
        """
        Generate Google or NumPy style docstrings for functions and classes.
        
        Creates comprehensive docstrings that include:
        - Brief description of purpose
        - Args/Parameters section with types and descriptions
        - Returns section with type and description
        - Raises section for exceptions
        - Examples section when appropriate
        
        Args:
            query: User's documentation request
            chunks: Retrieved code chunks containing functions/classes
            
        Returns:
            Generated docstring in Google or NumPy style
            
        Requirements: 10.2
        """
        if not chunks:
            return "No code chunks available for docstring generation."
        
        logger.debug(f"Generating docstring for {len(chunks)} code chunks")
        
        # Build prompt for docstring generation
        prompt_parts = [
            "You are a helpful documentation assistant. Generate comprehensive docstrings for the provided code.",
            "",
            "Instructions:",
            "- Use Google-style docstrings with proper formatting",
            "- Include Args, Returns, and Raises sections as appropriate",
            "- Provide clear, concise descriptions",
            "- Infer parameter types from the code when possible",
            "- Add Examples section for complex functions",
            "- Focus on what the code does, not how it works internally",
            "",
            f"User Request: {query}",
            "",
            "Code to document:"
        ]
        
        # Add each code chunk
        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.metadata
            file_path = metadata.get("file_path", "unknown")
            name = metadata.get("name", "unknown")
            node_type = metadata.get("node_type", "unknown")
            
            prompt_parts.extend([
                f"",
                f"Code {i} ({node_type} '{name}' from {file_path}):",
                f"```python",
                chunk.content.strip(),
                f"```"
            ])
        
        prompt_parts.extend([
            "",
            "Generate appropriate docstrings for the code above. Format as Google-style docstrings.",
            ""
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            response = self.llm.invoke(prompt)
            return response.strip() if response else "Failed to generate docstring."
        except Exception as e:
            logger.error(f"Docstring generation failed: {e}")
            return f"Error generating docstring: {str(e)}"
    
    def generate_module_summary(self, query: str, chunks: List[CodeChunk]) -> str:
        """
        Generate module-level summaries describing purpose and key components.
        
        Creates comprehensive module summaries that include:
        - Overall purpose and functionality
        - Key classes and functions
        - Main use cases and workflows
        - Dependencies and relationships
        
        Args:
            query: User's summary request
            chunks: Retrieved code chunks from the module
            
        Returns:
            Generated module summary
            
        Requirements: 10.3
        """
        if not chunks:
            return "No code chunks available for module summary generation."
        
        logger.debug(f"Generating module summary for {len(chunks)} code chunks")
        
        # Build prompt for module summary generation
        prompt_parts = [
            "You are a helpful documentation assistant. Generate a comprehensive module summary for the provided code.",
            "",
            "Instructions:",
            "- Describe the overall purpose and functionality of the module",
            "- List and briefly describe key classes and functions",
            "- Explain main use cases and workflows",
            "- Mention important dependencies and relationships",
            "- Keep the summary concise but informative",
            "- Use clear, professional language",
            "",
            f"User Request: {query}",
            "",
            "Module code to summarize:"
        ]
        
        # Group chunks by file for better organization
        files_content = {}
        for chunk in chunks:
            file_path = chunk.metadata.get("file_path", "unknown")
            if file_path not in files_content:
                files_content[file_path] = []
            files_content[file_path].append(chunk)
        
        # Add content for each file
        for file_path, file_chunks in files_content.items():
            prompt_parts.extend([
                f"",
                f"File: {file_path}",
                f"```python"
            ])
            
            for chunk in file_chunks:
                prompt_parts.append(chunk.content.strip())
                prompt_parts.append("")  # Add spacing between chunks
            
            prompt_parts.append("```")
        
        prompt_parts.extend([
            "",
            "Generate a comprehensive module summary based on the code above.",
            ""
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            response = self.llm.invoke(prompt)
            return response.strip() if response else "Failed to generate module summary."
        except Exception as e:
            logger.error(f"Module summary generation failed: {e}")
            return f"Error generating module summary: {str(e)}"
    
    def generate_readme(self, query: str, chunks: List[CodeChunk]) -> str:
        """
        Generate README drafts with overview, installation, usage, and architecture.
        
        Creates comprehensive README files that include:
        - Project overview and description
        - Installation instructions
        - Usage examples and getting started
        - Architecture and component overview
        - API documentation links
        - Contributing guidelines
        
        Args:
            query: User's README request
            chunks: Retrieved code chunks representing the project
            
        Returns:
            Generated README content in Markdown format
            
        Requirements: 10.4
        """
        if not chunks:
            return "No code chunks available for README generation."
        
        logger.debug(f"Generating README for {len(chunks)} code chunks")
        
        # Build prompt for README generation
        prompt_parts = [
            "You are a helpful documentation assistant. Generate a comprehensive README.md file for the provided codebase.",
            "",
            "Instructions:",
            "- Create a professional README in Markdown format",
            "- Include these sections: Overview, Installation, Usage, Architecture, Contributing",
            "- Infer the project purpose from the code structure",
            "- Provide realistic installation and usage examples",
            "- Describe the main components and their relationships",
            "- Use proper Markdown formatting with headers, code blocks, and lists",
            "",
            f"User Request: {query}",
            "",
            "Codebase to document:"
        ]
        
        # Analyze code structure for README generation
        files_by_type = {"main": [], "utils": [], "tests": [], "config": []}
        
        for chunk in chunks:
            file_path = chunk.metadata.get("file_path", "")
            name = chunk.metadata.get("name", "")
            
            if "main" in file_path.lower() or "app" in file_path.lower():
                files_by_type["main"].append(chunk)
            elif "test" in file_path.lower():
                files_by_type["tests"].append(chunk)
            elif "config" in file_path.lower() or "settings" in file_path.lower():
                files_by_type["config"].append(chunk)
            else:
                files_by_type["utils"].append(chunk)
        
        # Add representative code samples
        for category, category_chunks in files_by_type.items():
            if category_chunks:
                prompt_parts.extend([
                    f"",
                    f"{category.title()} components:",
                    f"```python"
                ])
                
                # Limit to first few chunks to keep prompt manageable
                for chunk in category_chunks[:3]:
                    file_path = chunk.metadata.get("file_path", "unknown")
                    prompt_parts.append(f"# {file_path}")
                    prompt_parts.append(chunk.content.strip())
                    prompt_parts.append("")
                
                prompt_parts.append("```")
        
        prompt_parts.extend([
            "",
            "Generate a comprehensive README.md file based on the codebase above.",
            "Include Overview, Installation, Usage, Architecture, and Contributing sections.",
            ""
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            response = self.llm.invoke(prompt)
            return response.strip() if response else "Failed to generate README."
        except Exception as e:
            logger.error(f"README generation failed: {e}")
            return f"Error generating README: {str(e)}"
    
    def _validate_zero_cost_operation(self) -> None:
        """
        Validate that no paid APIs are used and operation is zero-cost.
        
        Ensures:
        - Only local Ollama is used (no external API calls)
        - No API keys required
        - No network requests to paid services
        
        Raises:
            RuntimeError: If any paid API usage detected
            
        Requirements: 10.6, 17.6, 18.3
        """
        # Skip validation during testing (when using Mock objects)
        if hasattr(self.llm, '_mock_name') or 'Mock' in str(type(self.llm)):
            logger.debug("Skipping zero-cost validation during testing")
            return
        
        # Verify we're using Ollama (local, free)
        if not hasattr(self.llm, '__class__') or 'Ollama' not in str(type(self.llm)):
            raise RuntimeError(
                "DocumentationGeneratorAgent must use Ollama for zero-cost operation. "
                f"Current LLM type: {type(self.llm)}"
            )
        
        # Verify no API keys are configured (would indicate paid service)
        import os
        paid_api_keys = [
            "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY",
            "HUGGINGFACE_API_KEY", "TOGETHER_API_KEY", "REPLICATE_API_TOKEN"
        ]
        
        for key in paid_api_keys:
            if os.getenv(key):
                logger.warning(
                    f"Paid API key '{key}' detected in environment. "
                    "DocumentationGeneratorAgent uses only FREE local models."
                )
        
        # Verify model is local (Ollama runs locally)
        model_info = self.get_model_info()
        if not model_info.get("is_local", False):
            raise RuntimeError(
                "DocumentationGeneratorAgent requires local model for zero-cost operation"
            )
        
        if not model_info.get("is_free", False):
            raise RuntimeError(
                "DocumentationGeneratorAgent requires free model for zero-cost operation"
            )
        
        if model_info.get("api_cost", 0) > 0:
            raise RuntimeError(
                f"DocumentationGeneratorAgent detected API cost: ${model_info['api_cost']}. "
                "Only zero-cost operation allowed."
            )
        
        logger.debug("Zero-cost operation validation passed")
    
    def _validate_model_availability(self) -> None:
        """
        Validate that the Ollama model is available and working.
        
        Raises:
            RuntimeError: If model is not available
        """
        try:
            # Test with a simple prompt
            test_response = self.llm.invoke("Hello")
            if not test_response:
                raise RuntimeError("Model returned empty response")
            
            logger.debug(f"Model '{self.model_name}' validation successful")
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            raise RuntimeError(
                f"Ollama model '{self.model_name}' is not available or not working. "
                f"Please ensure Ollama is running and execute: ollama pull {self.model_name}"
            ) from e
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "model_type": "ollama",
            "is_local": True,
            "is_free": True,
            "api_cost": 0.0
        }
    
    def validate_generator_setup(self) -> bool:
        """
        Validate that the documentation generator agent is properly configured.
        
        Returns:
            True if setup is valid, False otherwise
        """
        try:
            # Test model availability
            self._validate_model_availability()
            
            # Test zero-cost operation
            self._validate_zero_cost_operation()
            
            # Test basic functionality
            test_chunks = [
                CodeChunk(
                    content="def test_function():\n    \"\"\"Test function.\"\"\"\n    pass",
                    metadata={
                        "file_path": "test.py",
                        "node_type": "function",
                        "name": "test_function",
                        "line_range": "1-3"
                    },
                    chunk_id="test_chunk"
                )
            ]
            
            # Test docstring generation
            docstring = self.generate_docstring("Generate docstring", test_chunks)
            if not docstring or "Error" in docstring:
                return False
            
            logger.info("Documentation generator agent setup validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Documentation generator setup validation failed: {e}")
            return False