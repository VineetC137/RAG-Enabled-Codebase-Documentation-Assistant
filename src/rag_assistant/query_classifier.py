"""
Query classification module for the RAG-Enabled Codebase Documentation Assistant.

This module provides functionality to classify user queries into different types
based on keyword matching patterns.
"""

import re
from typing import Dict, List


def classify_query_type(query: str) -> str:
    """
    Classify user query into one of the supported query types.
    
    Uses keyword matching to determine the intent of the user's query:
    - "how does", "explain" → explanation
    - "generate docstring", "add documentation" → docstring  
    - "summarize", "overview" → summary
    - "create README", "generate README" → readme
    - "dependencies", "imports" → dependency
    
    Args:
        query: User's natural language question
        
    Returns:
        Query type: "explanation", "docstring", "summary", "readme", "dependency"
        
    Raises:
        ValueError: If query is empty or None
    """
    if not query or not isinstance(query, str):
        raise ValueError("Query must be a non-empty string")
    
    # Convert to lowercase for case-insensitive matching
    query_lower = query.lower().strip()
    
    if not query_lower:
        raise ValueError("Query must be a non-empty string")
    
    # Define keyword patterns for each query type
    patterns: Dict[str, List[str]] = {
        "explanation": [
            r"\bhow\s+does\b",
            r"\bexplain\b",
            r"\bwhat\s+is\b",
            r"\bwhat\s+does\b",
            r"\bhow\s+to\b",
            r"\bunderstand\b",
            r"\bdescribe\b",
            r"\bwalk\s+through\b",
            r"\bbreak\s+down\b"
        ],
        "docstring": [
            r"\bgenerate\s+docstring\b",
            r"\badd\s+documentation\b",
            r"\bcreate\s+docstring\b",
            r"\bwrite\s+docstring\b",
            r"\bdocument\s+function\b",
            r"\bdocument\s+class\b",
            r"\badd\s+docstring\b",
            r"\bmissing\s+docstring\b",
            r"\bdocumentation\s+for\b"
        ],
        "summary": [
            r"\bsummarize\b",
            r"\boverview\b",
            r"\bsummary\b",
            r"\bbrief\b",
            r"\bquick\s+overview\b",
            r"\bhigh\s+level\b",
            r"\bgeneral\s+idea\b",
            r"\bmain\s+purpose\b",
            r"\bwhat\s+this\s+does\b"
        ],
        "readme": [
            r"\bcreate\s+readme\b",
            r"\bgenerate\s+readme\b",
            r"\bwrite\s+readme\b",
            r"\breadme\s+file\b",
            r"\bproject\s+readme\b",
            r"\breadme\s+draft\b",
            r"\breadme\s+for\b"
        ],
        "dependency": [
            r"\bdependencies\b",
            r"\bimports\b",
            r"\bimport\s+statements\b",
            r"\bmodule\s+dependencies\b",
            r"\bwhat\s+imports\b",
            r"\bwhat\s+depends\b",
            r"\bdependency\s+graph\b",
            r"\bcircular\s+dependencies\b",
            r"\brelationships\b"
        ]
    }
    
    # Check each query type's patterns
    for query_type, pattern_list in patterns.items():
        for pattern in pattern_list:
            if re.search(pattern, query_lower):
                return query_type
    
    # Default to explanation if no specific pattern matches
    return "explanation"