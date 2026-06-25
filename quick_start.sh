#!/bin/bash
# Quick Start Script for RAG Codebase Assistant (Mac/Linux)

echo "========================================"
echo "RAG Codebase Assistant - Quick Start"
echo "========================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Ollama is installed
echo "[1/4] Checking Ollama installation..."
if ! command -v ollama &> /dev/null; then
    echo -e "${RED}ERROR: Ollama is not installed!${NC}"
    echo "Install with: curl -fsSL https://ollama.com/install.sh | sh"
    exit 1
fi
echo -e "${GREEN}✓ Ollama is installed${NC}"
echo ""

# Check if codellama model is available
echo "[2/4] Checking AI model..."
if ! ollama list | grep -q "codellama"; then
    echo -e "${YELLOW}Downloading codellama model (this may take 5-10 minutes)...${NC}"
    ollama pull codellama
    if [ $? -ne 0 ]; then
        echo -e "${RED}ERROR: Failed to download model${NC}"
        exit 1
    fi
fi
echo -e "${GREEN}✓ AI model is ready${NC}"
echo ""

# Check Python dependencies
echo "[3/4] Checking Python dependencies..."
python3 -c "import langchain" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing Python dependencies..."
    pip3 install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo -e "${RED}ERROR: Failed to install dependencies${NC}"
        exit 1
    fi
fi
echo -e "${GREEN}✓ Dependencies are installed${NC}"
echo ""

# Show menu
echo "[4/4] Ready to use!"
echo ""
echo "========================================"
echo "What would you like to do?"
echo "========================================"
echo "1. Index a codebase (ingest)"
echo "2. Ask a question (query)"
echo "3. Check database status"
echo "4. Run example ingestion"
echo "5. Exit"
echo ""
read -p "Enter your choice (1-5): " choice

case $choice in
    1)
        echo ""
        read -p "Enter path to your project (e.g., ./my_project): " project_path
        echo ""
        echo "Indexing codebase..."
        python3 -m src.rag_assistant ingest --root-path "$project_path" --patterns "**/*.py"
        ;;
    2)
        echo ""
        read -p "Enter your question: " question
        echo ""
        echo "Processing query..."
        python3 -m src.rag_assistant query --query "$question"
        ;;
    3)
        echo ""
        echo "Checking database status..."
        python3 -m src.rag_assistant status
        ;;
    4)
        echo ""
        echo "Running example: Indexing the RAG Assistant itself..."
        python3 -m src.rag_assistant ingest --root-path ./src/rag_assistant --patterns "**/*.py"
        echo ""
        echo "Now you can ask questions like:"
        echo "  python3 -m src.rag_assistant query --query \"How does the parser work?\""
        ;;
    5)
        echo ""
        echo "Thank you for using RAG Codebase Assistant!"
        exit 0
        ;;
    *)
        echo -e "${RED}Invalid choice${NC}"
        exit 1
        ;;
esac

echo ""
echo "For more information, see QUICK_START.md"
