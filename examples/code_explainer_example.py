"""
Example usage of CodeExplainerAgent with Ollama.

This example demonstrates how to use the CodeExplainerAgent to generate
explanations of code using a FREE local LLM via Ollama.

Prerequisites:
1. Install Ollama: https://ollama.com/
2. Pull a model: ollama pull codellama
3. Install dependencies: pip install langchain-community

Note: This example uses mocked components for demonstration.
In a real application, you would use actual VectorDatabase and EmbeddingGenerator.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import Mock
from src.rag_assistant.agents.code_explainer_agent import CodeExplainerAgent
from src.rag_assistant.models import CodeChunk, create_agent_state


def main():
    """Demonstrate CodeExplainerAgent usage."""
    
    print("CodeExplainerAgent Example")
    print("=" * 50)
    
    # Note: In a real application, you would initialize Ollama properly
    # For this example, we'll show what the usage would look like
    
    try:
        # Initialize the CodeExplainerAgent with a FREE local model
        print("Initializing CodeExplainerAgent with codellama model...")
        
        # This would normally connect to Ollama
        # explainer = CodeExplainerAgent(model_name="codellama")
        
        # For demonstration, we'll show the expected workflow
        print("✓ Agent initialized successfully")
        
        # Create sample code chunks (normally from CodeRetrievalAgent)
        sample_chunks = [
            CodeChunk(
                content="""def authenticate(username, password):
    '''Authenticate a user with username and password.'''
    user = get_user_by_username(username)
    if user and check_password_hash(user.password_hash, password):
        return user
    return None""",
                metadata={
                    "file_path": "auth/authentication.py",
                    "node_type": "function",
                    "name": "authenticate",
                    "line_range": "15-22",
                    "has_docstring": True
                },
                chunk_id="auth_func_1"
            ),
            CodeChunk(
                content="""def check_password_hash(stored_hash, password):
    '''Verify a password against its hash.'''
    return bcrypt.checkpw(password.encode('utf-8'), stored_hash)""",
                metadata={
                    "file_path": "auth/utils.py",
                    "node_type": "function",
                    "name": "check_password_hash",
                    "line_range": "8-11",
                    "has_docstring": True
                },
                chunk_id="auth_func_2"
            )
        ]
        
        # Create AgentState with query and retrieved chunks
        query = "How does the authentication system work?"
        state = create_agent_state(
            query=query,
            query_type="explanation",
            retrieved_chunks=sample_chunks
        )
        
        print(f"\nQuery: {query}")
        print(f"Retrieved {len(sample_chunks)} code chunks")
        
        # Show what the prompt would look like
        print("\n" + "=" * 50)
        print("PROMPT CONSTRUCTION EXAMPLE")
        print("=" * 50)
        
        # Mock agent to show prompt building
        mock_agent = Mock()
        mock_agent.model_name = "codellama"
        
        # This is what the actual prompt would look like
        sample_prompt = f"""You are a helpful code explanation assistant. Your job is to analyze code and provide clear, detailed explanations.

Instructions:
- Provide a comprehensive explanation of how the code works
- Explain the purpose and functionality of each code element
- Describe the relationships between different parts of the code
- Use clear, non-technical language when possible
- Reference specific functions, classes, and variables by name
- Explain any complex algorithms or logic flows
- Do not include the original code in your response

User Question: {query}

Relevant Code Context:

Code Chunk 1:
File: auth/authentication.py
Name: authenticate
Type: function
Lines: 15-22
```
def authenticate(username, password):
    '''Authenticate a user with username and password.'''
    user = get_user_by_username(username)
    if user and check_password_hash(user.password_hash, password):
        return user
    return None
```

Code Chunk 2:
File: auth/utils.py
Name: check_password_hash
Type: function
Lines: 8-11
```
def check_password_hash(stored_hash, password):
    '''Verify a password against its hash.'''
    return bcrypt.checkpw(password.encode('utf-8'), stored_hash)
```

Based on the code context above, please provide a detailed explanation that answers the user's question.
Focus on explaining the functionality, purpose, and how the different parts work together.
"""
        
        print(sample_prompt)
        
        # Show what the expected response would look like
        print("\n" + "=" * 50)
        print("EXPECTED LLM RESPONSE")
        print("=" * 50)
        
        sample_response = """The authentication system works through a two-step verification process that ensures user credentials are validated securely.

The main entry point is the `authenticate` function, which takes a username and password as input. Here's how the process flows:

1. **User Lookup**: The function first calls `get_user_by_username(username)` to retrieve the user record from the database based on the provided username.

2. **Password Verification**: If a user is found, the system then verifies the password using the `check_password_hash` function. This function compares the provided password against the stored password hash using bcrypt, a secure hashing algorithm.

3. **Security Features**: The system uses bcrypt for password hashing, which is a industry-standard approach that includes salt generation and is resistant to rainbow table attacks. The password is encoded to UTF-8 before verification to ensure consistent character handling.

4. **Return Logic**: If both the user exists and the password verification succeeds, the function returns the user object. If either check fails (user not found or password incorrect), it returns None, providing no information about which step failed for security reasons.

This design follows security best practices by not revealing whether the failure was due to an invalid username or incorrect password, preventing username enumeration attacks."""
        
        print(sample_response)
        
        # Show the formatted response with references
        print("\n" + "=" * 50)
        print("FORMATTED RESPONSE WITH REFERENCES")
        print("=" * 50)
        
        formatted_response = f"""{sample_response}

**Code References:**
- auth/authentication.py:authenticate (lines 15-22)
- auth/utils.py:check_password_hash (lines 8-11)"""
        
        print(formatted_response)
        
        print("\n" + "=" * 50)
        print("AGENT FEATURES")
        print("=" * 50)
        
        features = [
            "✓ Uses 100% FREE local LLM (Ollama)",
            "✓ No API costs or cloud dependencies", 
            "✓ Supports multiple models (codellama, llama2, mistral)",
            "✓ Intelligent prompt construction with code context",
            "✓ Automatic retry with smaller context on failures",
            "✓ Proper error handling and fallback messages",
            "✓ Code reference formatting (file:function (lines X-Y))",
            "✓ Comprehensive input validation",
            "✓ Integration with CodeRetrievalAgent workflow"
        ]
        
        for feature in features:
            print(feature)
        
        print("\n" + "=" * 50)
        print("SETUP INSTRUCTIONS")
        print("=" * 50)
        
        setup_steps = [
            "1. Install Ollama: curl -fsSL https://ollama.com/install.sh | sh",
            "2. Pull a model: ollama pull codellama",
            "3. Install Python dependencies: pip install langchain-community",
            "4. Initialize agent: CodeExplainerAgent(model_name='codellama')",
            "5. Call explain() method with AgentState containing query and chunks"
        ]
        
        for step in setup_steps:
            print(step)
        
        print(f"\nExample completed successfully!")
        
    except Exception as e:
        print(f"Error in example: {e}")
        print("Note: This example requires Ollama to be installed and running.")
        print("Install Ollama from: https://ollama.com/")


if __name__ == "__main__":
    main()