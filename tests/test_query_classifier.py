"""
Unit tests for the query classifier module.
"""

import pytest
from src.rag_assistant.query_classifier import classify_query_type


class TestClassifyQueryType:
    """Test cases for the classify_query_type function."""
    
    def test_explanation_queries(self):
        """Test queries that should be classified as explanation."""
        explanation_queries = [
            "How does the authentication work?",
            "Explain the database connection",
            "What is this function doing?",
            "What does the parser module do?",
            "How to use this API?",
            "Understand the workflow",
            "Describe the algorithm",
            "Walk through the process",
            "Break down this code"
        ]
        
        for query in explanation_queries:
            result = classify_query_type(query)
            assert result == "explanation", f"Query '{query}' should be classified as explanation, got {result}"
    
    def test_docstring_queries(self):
        """Test queries that should be classified as docstring."""
        docstring_queries = [
            "Generate docstring for this function",
            "Add documentation to the class",
            "Create docstring for the method",
            "Write docstring for parse_file",
            "Document function get_user",
            "Document class UserManager",
            "Add docstring to this code",
            "Missing docstring for function",
            "Documentation for this module"
        ]
        
        for query in docstring_queries:
            result = classify_query_type(query)
            assert result == "docstring", f"Query '{query}' should be classified as docstring, got {result}"
    
    def test_summary_queries(self):
        """Test queries that should be classified as summary."""
        summary_queries = [
            "Summarize the auth module",
            "Overview of the project",
            "Summary of the codebase",
            "Brief description of the API",
            "Quick overview of the system",
            "High level architecture",
            "General idea of what this does",
            "Main purpose of this module",
            "What this does overall"
        ]
        
        for query in summary_queries:
            result = classify_query_type(query)
            assert result == "summary", f"Query '{query}' should be classified as summary, got {result}"
    
    def test_readme_queries(self):
        """Test queries that should be classified as readme."""
        readme_queries = [
            "Create README for this project",
            "Generate README file",
            "Write README documentation",
            "README file for the codebase",
            "Project README generation",
            "README draft for the repo",
            "README for this module"
        ]
        
        for query in readme_queries:
            result = classify_query_type(query)
            assert result == "readme", f"Query '{query}' should be classified as readme, got {result}"
    
    def test_dependency_queries(self):
        """Test queries that should be classified as dependency."""
        dependency_queries = [
            "Show me the dependencies",
            "What imports does this use?",
            "Import statements in the module",
            "Module dependencies for auth",
            "What imports the user class?",
            "What depends on this function?",
            "Dependency graph for the project",
            "Circular dependencies in the code",
            "Module relationships"
        ]
        
        for query in dependency_queries:
            result = classify_query_type(query)
            assert result == "dependency", f"Query '{query}' should be classified as dependency, got {result}"
    
    def test_case_insensitive_matching(self):
        """Test that classification is case-insensitive."""
        queries_and_expected = [
            ("HOW DOES THIS WORK?", "explanation"),
            ("GENERATE DOCSTRING", "docstring"),
            ("SUMMARIZE THE CODE", "summary"),
            ("CREATE README", "readme"),
            ("SHOW DEPENDENCIES", "dependency")
        ]
        
        for query, expected in queries_and_expected:
            result = classify_query_type(query)
            assert result == expected, f"Query '{query}' should be classified as {expected}, got {result}"
    
    def test_default_to_explanation(self):
        """Test that unrecognized queries default to explanation."""
        unrecognized_queries = [
            "Random question about code",
            "Something completely different",
            "This doesn't match any pattern",
            "Just some text here"
        ]
        
        for query in unrecognized_queries:
            result = classify_query_type(query)
            assert result == "explanation", f"Query '{query}' should default to explanation, got {result}"
    
    def test_empty_query_validation(self):
        """Test that empty queries raise ValueError."""
        with pytest.raises(ValueError, match="Query must be a non-empty string"):
            classify_query_type("")
        
        with pytest.raises(ValueError, match="Query must be a non-empty string"):
            classify_query_type("   ")
        
        with pytest.raises(ValueError, match="Query must be a non-empty string"):
            classify_query_type(None)
    
    def test_non_string_query_validation(self):
        """Test that non-string queries raise ValueError."""
        with pytest.raises(ValueError, match="Query must be a non-empty string"):
            classify_query_type(123)
        
        with pytest.raises(ValueError, match="Query must be a non-empty string"):
            classify_query_type(['list', 'of', 'words'])
    
    def test_whitespace_handling(self):
        """Test that queries with extra whitespace are handled correctly."""
        queries_with_whitespace = [
            "  How does this work?  ",
            "\tGenerate docstring\n",
            "   Summarize the code   ",
            "\n\nCreate README\n\n",
            "  Show dependencies  "
        ]
        
        expected_types = ["explanation", "docstring", "summary", "readme", "dependency"]
        
        for query, expected in zip(queries_with_whitespace, expected_types):
            result = classify_query_type(query)
            assert result == expected, f"Query '{query}' should be classified as {expected}, got {result}"
    
    def test_partial_matches(self):
        """Test that partial keyword matches work correctly."""
        partial_match_queries = [
            "Can you explain how this works?",  # contains "explain"
            "I need to generate docstring for this",  # contains "generate docstring"
            "Please summarize what this module does",  # contains "summarize"
            "Help me create README documentation",  # contains "create README"
            "Check the dependencies of this file"  # contains "dependencies"
        ]
        
        expected_types = ["explanation", "docstring", "summary", "readme", "dependency"]
        
        for query, expected in zip(partial_match_queries, expected_types):
            result = classify_query_type(query)
            assert result == expected, f"Query '{query}' should be classified as {expected}, got {result}"