"""
LLM Provider Module - Supports multiple LLM backends
"""
import os
from typing import Optional
from langchain.llms import Ollama
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI


class LLMProvider:
    """Factory for creating LLM instances from different providers."""
    
    @staticmethod
    def create_llm(
        provider: str = "ollama",
        model_name: str = "codellama",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        **kwargs
    ):
        """
        Create an LLM instance based on provider.
        
        Args:
            provider: One of "ollama", "groq", "gemini"
            model_name: Model name (provider-specific)
            api_key: API key for cloud providers
            temperature: Temperature for generation
            **kwargs: Additional provider-specific arguments
            
        Returns:
            LLM instance
            
        Examples:
            # Ollama (local, free, slow)
            llm = LLMProvider.create_llm("ollama", "codellama")
            
            # Groq (cloud, free tier, FAST)
            llm = LLMProvider.create_llm("groq", "llama-3.3-70b-versatile", api_key="gsk_...")
            
            # Gemini (cloud, free tier, fast)
            llm = LLMProvider.create_llm("gemini", "gemini-1.5-flash", api_key="AIza...")
        """
        provider = provider.lower()
        
        if provider == "ollama":
            return Ollama(
                model=model_name,
                temperature=temperature,
                top_p=kwargs.get("top_p", 0.9),
                num_predict=kwargs.get("num_predict", 2048)
            )
        
        elif provider == "groq":
            if not api_key:
                api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("Groq API key required. Set GROQ_API_KEY env var or pass api_key parameter")
            
            return ChatGroq(
                model=model_name,
                groq_api_key=api_key,
                temperature=temperature,
                max_tokens=kwargs.get("max_tokens", 2048)
            )
        
        elif provider == "gemini":
            if not api_key:
                api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Google API key required. Set GOOGLE_API_KEY env var or pass api_key parameter")
            
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=temperature,
                max_output_tokens=kwargs.get("max_tokens", 2048)
            )
        
        else:
            raise ValueError(f"Unknown provider: {provider}. Choose from: ollama, groq, gemini")
    
    @staticmethod
    def get_recommended_models(provider: str):
        """Get recommended models for each provider."""
        recommendations = {
            "ollama": [
                "codellama",
                "llama3.2:1b",  # Fastest
                "phi3:mini",
                "qwen2.5-coder:7b"
            ],
            "groq": [
                "llama-3.3-70b-versatile",  # Best quality
                "llama-3.1-70b-versatile",
                "mixtral-8x7b-32768",
                "gemma2-9b-it"  # Fastest
            ],
            "gemini": [
                "gemini-1.5-flash",  # Fast and free
                "gemini-1.5-pro",    # Best quality
                "gemini-2.0-flash-exp"
            ]
        }
        return recommendations.get(provider.lower(), [])
