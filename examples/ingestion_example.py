#!/usr/bin/env python3
"""
Example script demonstrating the IngestionPipeline functionality.

This script shows how to use the IngestionPipeline to ingest a codebase
into the RAG system for documentation and querying.
"""

import sys
import tempfile
from pathlib import Path

# Add the src directory to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_assistant.ingestion import IngestionPipeline


def create_sample_codebase(temp_dir: Path) -> None:
    """Create a sample Python codebase for demonstration."""
    
    # Create a simple Python module
    utils_file = temp_dir / "utils.py"
    utils_file.write_text('''
"""
Utility functions for the sample application.
"""

def calculate_fibonacci(n: int) -> int:
    """
    Calculate the nth Fibonacci number.
    
    Args:
        n: The position in the Fibonacci sequence
        
    Returns:
        The nth Fibonacci number
        
    Raises:
        ValueError: If n is negative
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    
    if n <= 1:
        return n
    
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    
    return b


def format_number(num: float, precision: int = 2) -> str:
    """
    Format a number with specified precision.
    
    Args:
        num: The number to format
        precision: Number of decimal places
        
    Returns:
        Formatted number as string
    """
    return f"{num:.{precision}f}"
''')
    
    # Create a class-based module
    calculator_file = temp_dir / "calculator.py"
    calculator_file.write_text('''
"""
Calculator class for mathematical operations.
"""

from typing import Union
from .utils import format_number


class Calculator:
    """
    A simple calculator for basic mathematical operations.
    
    Attributes:
        precision: Number of decimal places for results
    """
    
    def __init__(self, precision: int = 2):
        """
        Initialize the calculator.
        
        Args:
            precision: Number of decimal places for results
        """
        self.precision = precision
        self.history = []
    
    def add(self, a: float, b: float) -> float:
        """
        Add two numbers.
        
        Args:
            a: First number
            b: Second number
            
        Returns:
            Sum of a and b
        """
        result = a + b
        self.history.append(f"{a} + {b} = {result}")
        return result
    
    def subtract(self, a: float, b: float) -> float:
        """
        Subtract two numbers.
        
        Args:
            a: First number
            b: Second number
            
        Returns:
            Difference of a and b
        """
        result = a - b
        self.history.append(f"{a} - {b} = {result}")
        return result
    
    def multiply(self, a: float, b: float) -> float:
        """
        Multiply two numbers.
        
        Args:
            a: First number
            b: Second number
            
        Returns:
            Product of a and b
        """
        result = a * b
        self.history.append(f"{a} * {b} = {result}")
        return result
    
    def divide(self, a: float, b: float) -> float:
        """
        Divide two numbers.
        
        Args:
            a: Dividend
            b: Divisor
            
        Returns:
            Quotient of a and b
            
        Raises:
            ZeroDivisionError: If b is zero
        """
        if b == 0:
            raise ZeroDivisionError("Cannot divide by zero")
        
        result = a / b
        self.history.append(f"{a} / {b} = {result}")
        return result
    
    def get_formatted_result(self, result: float) -> str:
        """
        Get a formatted result string.
        
        Args:
            result: The calculation result
            
        Returns:
            Formatted result string
        """
        return format_number(result, self.precision)
    
    def clear_history(self) -> None:
        """Clear the calculation history."""
        self.history.clear()
    
    def get_history(self) -> list:
        """
        Get the calculation history.
        
        Returns:
            List of calculation strings
        """
        return self.history.copy()
''')
    
    # Create a main application file
    main_file = temp_dir / "main.py"
    main_file.write_text('''
"""
Main application entry point.
"""

from calculator import Calculator
from utils import calculate_fibonacci


def main():
    """Main application function."""
    print("Sample Calculator Application")
    print("=" * 30)
    
    # Create calculator instance
    calc = Calculator(precision=3)
    
    # Perform some calculations
    result1 = calc.add(10.5, 5.2)
    result2 = calc.multiply(result1, 2)
    result3 = calc.divide(result2, 3)
    
    print(f"Final result: {calc.get_formatted_result(result3)}")
    
    # Show calculation history
    print("\\nCalculation History:")
    for calculation in calc.get_history():
        print(f"  {calculation}")
    
    # Calculate some Fibonacci numbers
    print("\\nFibonacci Numbers:")
    for i in range(10):
        fib = calculate_fibonacci(i)
        print(f"  F({i}) = {fib}")


if __name__ == "__main__":
    main()
''')


def main():
    """Main function demonstrating IngestionPipeline usage."""
    print("IngestionPipeline Example")
    print("=" * 50)
    
    # Create a temporary directory with sample code
    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        print(f"Creating sample codebase in: {temp_dir}")
        
        # Create sample Python files
        create_sample_codebase(temp_dir)
        
        print("\\nSample codebase created with files:")
        for file_path in temp_dir.glob("**/*.py"):
            print(f"  - {file_path.name}")
        
        # Initialize the ingestion pipeline
        print("\\nInitializing IngestionPipeline...")
        
        # Note: In a real scenario, you would use actual components
        # For this example, we'll show the interface but won't run actual ingestion
        # since it requires the full embedding and vector database setup
        
        try:
            # This would normally work with proper setup:
            # pipeline = IngestionPipeline()
            # result = pipeline.ingest_codebase(temp_dir, ["**/*.py"])
            
            # For demonstration, we'll show what the result would look like
            print("\\nIngestion would process the following:")
            print(f"  Root directory: {temp_dir}")
            print(f"  File patterns: ['**/*.py']")
            
            # Show what files would be discovered
            python_files = list(temp_dir.glob("**/*.py"))
            print(f"  Files discovered: {len(python_files)}")
            for file_path in python_files:
                print(f"    - {file_path.name}")
            
            # Simulate result
            simulated_result = {
                "total_files": len(python_files),
                "processed_files": len(python_files),
                "total_chunks": 15,  # Estimated based on functions and classes
                "total_embeddings": 15,
                "failed_files": 0,
                "duration_seconds": 2.5,
                "status": "completed"
            }
            
            print("\\nSimulated ingestion results:")
            for key, value in simulated_result.items():
                print(f"  {key}: {value}")
            
            print("\\n✅ Ingestion pipeline example completed successfully!")
            print("\\nTo run actual ingestion, ensure you have:")
            print("  1. sentence-transformers installed")
            print("  2. chromadb installed") 
            print("  3. Proper model downloads completed")
            
        except Exception as e:
            print(f"\\n❌ Error during ingestion: {e}")
            print("\\nThis is expected in the example since we don't have")
            print("the full embedding and vector database setup.")
        
        # Show pipeline capabilities
        print("\\n" + "=" * 50)
        print("IngestionPipeline Capabilities:")
        print("=" * 50)
        print("✓ File discovery with glob patterns")
        print("✓ Python code parsing (AST-based)")
        print("✓ Semantic chunking (respects function/class boundaries)")
        print("✓ Local embedding generation (sentence-transformers)")
        print("✓ Vector storage (ChromaDB)")
        print("✓ Progress tracking and error handling")
        print("✓ Incremental updates")
        print("✓ Zero API costs (100% local)")


if __name__ == "__main__":
    main()