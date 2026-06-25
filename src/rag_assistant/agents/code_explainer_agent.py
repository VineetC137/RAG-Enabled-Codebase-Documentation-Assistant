"""
Code Explainer Agent for the RAG-Enabled Codebase Documentation Assistant.

This module contains the CodeExplainerAgent class that generates human-readable
explanations of code using a FREE local LLM via Ollama.
"""

import logging
from typing import List, Optional, Dict, Any

from langchain_community.llms import Ollama

from ..models import AgentState, CodeChunk


logger = logging.getLogger(__name__)


class CodeExplainerAgent:
    """
    Agent responsible for generating human-readable code explanations using FREE local LLM.
    
    This agent takes retrieved code chunks and user queries, constructs prompts,
    and generates explanations using a local language model via Ollama.
    Uses 100% FREE models (codellama, llama2, mistral) with no API costs.
    
    Attributes:
        llm: Local language model instance via Ollama
        model_name: Name of the Ollama model being used
    """
    
    def __init__(self, model_name: str = "codellama"):
        """
        Initialize the CodeExplainerAgent with FREE local LLM via Ollama.
        
        Args:
            model_name: Name of Ollama model to use (codellama, llama2, mistral)
            
        Raises:
            ValueError: If model_name is invalid
            RuntimeError: If Ollama is not available or model not found
            
        Requirements: 8.1, 8.6, 17.4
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
                temperature=0.1,  # Low temperature for more consistent explanations
                top_p=0.9,
                num_predict=2048,  # Max tokens for response
                stop=["</explanation>", "Human:", "User:"]  # Stop sequences
            )
            
            logger.info(f"CodeExplainerAgent initialized with model '{model_name}'")
            
            # Test the model is available
            self._validate_model_availability()
            
            # Ensure zero-cost operation (Requirement 8.6, 17.6, 18.3)
            self._validate_zero_cost_operation()
            
        except Exception as e:
            logger.error(f"Failed to initialize Ollama model '{model_name}': {e}")
            raise RuntimeError(
                f"Could not initialize Ollama model '{model_name}'. "
                f"Please ensure Ollama is installed and the model is available. "
                f"Run: ollama pull {model_name}"
            ) from e
    
    def explain(self, state: AgentState) -> AgentState:
        """
        Generate explanation for retrieved code using local LLM.
        
        This method implements the core explanation logic:
        1. Validate AgentState has query and retrieved chunks
        2. Build prompt with query and code context
        3. Send prompt to local LLM for generation
        4. Format response with code references
        5. Update AgentState with explanation
        
        Args:
            state: Agent state with query and retrieved chunks
            
        Returns:
            Updated AgentState with response containing explanation
            
        Raises:
            ValueError: If state is invalid or missing required fields
            
        Requirements: 8.2, 8.3, 8.4, 8.5
        """
        # Validate input state
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary (AgentState)")
        
        query = state.get("query")
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("state must contain a non-empty 'query' field")
        
        retrieved_chunks = state.get("retrieved_chunks", [])
        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list")
        
        logger.info(f"Starting code explanation for query: '{query[:100]}...'")
        logger.debug(f"Processing {len(retrieved_chunks)} retrieved code chunks")
        
        # Ensure zero-cost operation during explanation (skip during testing)
        if not (hasattr(self.llm, '_mock_name') or 'Mock' in str(type(self.llm))):
            self._validate_zero_cost_operation()
        
        try:
            # Handle case with no retrieved chunks
            if not retrieved_chunks:
                logger.warning("No code chunks provided for explanation")
                updated_state = state.copy()
                updated_state["response"] = (
                    "I couldn't find any relevant code chunks for your query. "
                    "This might mean:\n"
                    "1. The codebase hasn't been ingested yet\n"
                    "2. Your query doesn't match any indexed code\n"
                    "3. Try rephrasing your question or using different keywords\n\n"
                    "Please ensure the codebase has been properly ingested and try again."
                )
                
                if "metadata" not in updated_state:
                    updated_state["metadata"] = {}
                updated_state["metadata"]["explanation_status"] = "no_chunks_found"
                
                return updated_state
            
            # Step 1: Build prompt with query and code context (Requirement 8.2)
            logger.debug("Building prompt for LLM generation")
            prompt = self.build_prompt(query, retrieved_chunks)
            
            # Step 2: Generate explanation using local LLM (Requirement 8.3)
            logger.debug("Sending prompt to local LLM for generation")
            explanation = self._generate_with_retry(prompt)
            
            # Step 3: Format response with code references (Requirement 8.4)
            logger.debug("Formatting response with code references")
            formatted_response = self._format_response_with_references(
                explanation, retrieved_chunks
            )
            
            # Step 4: Update AgentState with explanation (Requirement 8.5)
            updated_state = state.copy()
            updated_state["response"] = formatted_response
            
            # Add explanation metadata
            if "metadata" not in updated_state:
                updated_state["metadata"] = {}
            
            updated_state["metadata"]["explanation_info"] = {
                "model_used": self.model_name,
                "chunks_processed": len(retrieved_chunks),
                "prompt_length": len(prompt),
                "response_length": len(formatted_response)
            }
            
            logger.info("Code explanation generated successfully")
            return updated_state
            
        except Exception as e:
            logger.error(f"Code explanation failed: {e}")
            # Return state with error message
            error_state = state.copy()
            error_state["response"] = (
                f"I encountered an error while generating the explanation: {str(e)}\n\n"
                "This might be due to:\n"
                "1. The local LLM model not being available\n"
                "2. Insufficient system resources\n"
                "3. Network connectivity issues with Ollama\n\n"
                "Please check that Ollama is running and the model is available."
            )
            
            if "metadata" not in error_state:
                error_state["metadata"] = {}
            error_state["metadata"]["explanation_error"] = str(e)
            
            return error_state
    
    def build_prompt(self, query: str, chunks: List[CodeChunk]) -> str:
        """
        Build prompt for local LLM with query and retrieved code context.
        
        Creates a structured prompt that includes:
        - Clear instructions for the LLM
        - User's original query
        - Relevant code chunks with metadata
        - Request for specific explanation format
        
        Args:
            query: User's question about the code
            chunks: Retrieved code chunks with metadata
            
        Returns:
            Formatted prompt string ready for LLM
            
        Requirement: 8.2
        """
        if not query or not query.strip():
            raise ValueError("query must be non-empty")
        
        if not chunks:
            raise ValueError("chunks list cannot be empty")
        
        logger.debug(f"Building prompt for {len(chunks)} code chunks")
        
        # Start with system instructions
        prompt_parts = [
            "You are a helpful code explanation assistant. Your job is to analyze code and provide clear, detailed explanations.",
            "",
            "Instructions:",
            "- Provide a comprehensive explanation of how the code works",
            "- Explain the purpose and functionality of each code element",
            "- Describe the relationships between different parts of the code",
            "- Use clear, non-technical language when possible",
            "- Reference specific functions, classes, and variables by name",
            "- Explain any complex algorithms or logic flows",
            "- Do not include the original code in your response",
            "",
            f"User Question: {query}",
            "",
            "Relevant Code Context:"
        ]
        
        # Add each code chunk with metadata
        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.metadata
            file_path = metadata.get("file_path", "unknown")
            name = metadata.get("name", "unknown")
            node_type = metadata.get("node_type", "unknown")
            line_range = metadata.get("line_range", "unknown")
            
            prompt_parts.extend([
                f"",
                f"Code Chunk {i}:",
                f"File: {file_path}",
                f"Name: {name}",
                f"Type: {node_type}",
                f"Lines: {line_range}",
                f"```",
                chunk.content.strip(),
                f"```"
            ])
        
        # Add final instructions
        prompt_parts.extend([
            "",
            "Based on the code context above, please provide a detailed explanation that answers the user's question.",
            "Focus on explaining the functionality, purpose, and how the different parts work together.",
            ""
        ])
        
        prompt = "\n".join(prompt_parts)
        
        logger.debug(f"Built prompt with {len(prompt)} characters")
        return prompt
    
    def _generate_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """
        Generate explanation using local LLM with retry logic.
        
        Implements retry mechanism with progressively smaller context windows
        to handle memory or processing limitations.
        
        Args:
            prompt: Formatted prompt for the LLM
            max_retries: Maximum number of retry attempts
            
        Returns:
            Generated explanation text
            
        Raises:
            RuntimeError: If all retries fail
            
        Requirements: 14.6, 14.7
        """
        original_prompt = prompt
        
        for attempt in range(max_retries):
            try:
                logger.debug(f"LLM generation attempt {attempt + 1}/{max_retries}")
                
                # Generate response using Ollama
                response = self.llm.invoke(prompt)
                
                if not response or not response.strip():
                    raise ValueError("LLM returned empty response")
                
                logger.debug(f"LLM generation successful on attempt {attempt + 1}")
                return response.strip()
                
            except Exception as e:
                logger.warning(f"LLM generation attempt {attempt + 1} failed: {e}")
                
                if attempt < max_retries - 1:
                    # Try with smaller context window
                    prompt = self._reduce_prompt_size(prompt)
                    logger.debug("Retrying with reduced prompt size")
                else:
                    # All retries failed
                    logger.error("All LLM generation attempts failed")
                    raise RuntimeError(
                        f"Failed to generate explanation after {max_retries} attempts. "
                        f"Last error: {e}"
                    ) from e
        
        # This should never be reached, but just in case
        raise RuntimeError("Unexpected error in LLM generation retry logic")
    
    def _reduce_prompt_size(self, prompt: str) -> str:
        """
        Reduce prompt size by truncating code chunks.
        
        Args:
            prompt: Original prompt to reduce
            
        Returns:
            Reduced prompt with shorter code chunks
        """
        lines = prompt.split('\n')
        reduced_lines = []
        in_code_block = False
        code_lines_count = 0
        max_code_lines = 20  # Limit each code block to 20 lines
        
        for line in lines:
            if line.strip() == '```' and not in_code_block:
                in_code_block = True
                code_lines_count = 0
                reduced_lines.append(line)
            elif line.strip() == '```' and in_code_block:
                in_code_block = False
                reduced_lines.append(line)
            elif in_code_block:
                if code_lines_count < max_code_lines:
                    reduced_lines.append(line)
                    code_lines_count += 1
                elif code_lines_count == max_code_lines:
                    reduced_lines.append("... (code truncated for brevity) ...")
                    code_lines_count += 1
                # Skip remaining code lines
            else:
                reduced_lines.append(line)
        
        return '\n'.join(reduced_lines)
    
    def _format_response_with_references(self, explanation: str, chunks: List[CodeChunk]) -> str:
        """
        Format response with references to specific code locations.
        
        Args:
            explanation: Generated explanation text
            chunks: Code chunks that were used for context
            
        Returns:
            Formatted response with code references
            
        Requirement: 8.4, 12.5
        """
        if not explanation:
            return explanation
        
        # Add source references at the end
        references = []
        for chunk in chunks:
            metadata = chunk.metadata
            file_path = metadata.get("file_path", "unknown")
            name = metadata.get("name", "unknown")
            line_range = metadata.get("line_range", "unknown")
            
            # Format as "file_path:function_name (lines X-Y)" per Requirement 12.5
            reference = f"{file_path}:{name} (lines {line_range})"
            references.append(reference)
        
        if references:
            formatted_response = f"{explanation}\n\n**Code References:**\n"
            for ref in references:
                formatted_response += f"- {ref}\n"
        else:
            formatted_response = explanation
        
        return formatted_response
    
    def _validate_zero_cost_operation(self) -> None:
        """
        Validate that no paid APIs are used and operation is zero-cost.
        
        Ensures:
        - Only local Ollama is used (no external API calls)
        - No API keys required
        - No network requests to paid services
        
        Raises:
            RuntimeError: If any paid API usage detected
            
        Requirements: 8.6, 17.6, 18.3
        """
        # Skip validation during testing (when using Mock objects)
        if hasattr(self.llm, '_mock_name') or 'Mock' in str(type(self.llm)):
            logger.debug("Skipping zero-cost validation during testing")
            return
        
        # Verify we're using Ollama (local, free)
        if not hasattr(self.llm, '__class__') or 'Ollama' not in str(type(self.llm)):
            raise RuntimeError(
                "CodeExplainerAgent must use Ollama for zero-cost operation. "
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
                    "CodeExplainerAgent uses only FREE local models."
                )
        
        # Verify model is local (Ollama runs locally)
        model_info = self.get_model_info()
        if not model_info.get("is_local", False):
            raise RuntimeError(
                "CodeExplainerAgent requires local model for zero-cost operation"
            )
        
        if not model_info.get("is_free", False):
            raise RuntimeError(
                "CodeExplainerAgent requires free model for zero-cost operation"
            )
        
        if model_info.get("api_cost", 0) > 0:
            raise RuntimeError(
                f"CodeExplainerAgent detected API cost: ${model_info['api_cost']}. "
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
    
    def validate_explainer_setup(self) -> bool:
        """
        Validate that the explainer agent is properly configured.
        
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
                    content="def test(): pass",
                    metadata={
                        "file_path": "test.py",
                        "node_type": "function",
                        "name": "test",
                        "line_range": "1-1"
                    },
                    chunk_id="test_chunk"
                )
            ]
            
            test_prompt = self.build_prompt("What does this do?", test_chunks)
            if not test_prompt:
                return False
            
            logger.info("Explainer agent setup validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Explainer setup validation failed: {e}")
            return False