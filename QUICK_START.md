# 🚀 Quick Start Guide - RAG Codebase Assistant

Get up and running in 5 minutes!

## Step 1: Install Ollama (One-Time Setup)

### Windows
1. Download from: https://ollama.com/download
2. Run the installer
3. Open Command Prompt and verify: `ollama --version`

### Mac/Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

## Step 2: Download the AI Model (One-Time Setup)

Open your terminal and run:
```bash
ollama pull codellama
```

This downloads a FREE 4GB AI model. Takes 5-10 minutes depending on your internet speed.

## Step 3: Install Python Dependencies (One-Time Setup)

```bash
pip install -r requirements.txt
```

## Step 4: Run the Project!

### Option A: Use the Quick Start Script (Easiest!)

**Windows:**
```bash
quick_start.bat
```

**Mac/Linux:**
```bash
chmod +x quick_start.sh
./quick_start.sh
```

### Option B: Run Commands Manually

#### 1. Index Your Codebase
```bash
python -m src.rag_assistant ingest --root-path ./your_project --patterns "**/*.py"
```

#### 2. Ask Questions About Your Code
```bash
python -m src.rag_assistant query --query "How does authentication work?"
```

#### 3. Check Status
```bash
python -m src.rag_assistant status
```

## Common Commands

### Index a Python Project
```bash
python -m src.rag_assistant ingest --root-path ./my_project --patterns "**/*.py"
```

### Ask About Your Code
```bash
# Explain code
python -m src.rag_assistant query --query "Explain the database module"

# Generate documentation
python -m src.rag_assistant query --query "Generate docstrings for auth.py"

# Find dependencies
python -m src.rag_assistant query --query "Show dependencies for the API"
```

### Update After Code Changes
```bash
python -m src.rag_assistant update --file-path ./my_project/auth.py
```

### Check Database Status
```bash
python -m src.rag_assistant status
```

## Troubleshooting

### "Ollama not found" Error
**Solution:** Make sure Ollama is installed and running
```bash
ollama serve
```

### "Module not found" Error
**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### Slow Performance
**Solution:** Use a smaller model
```bash
ollama pull codellama:7b-code
```

## What's Next?

- See `README.md` for detailed documentation
- See `examples/` folder for code examples
- See `IMPLEMENTATION_GUIDE.md` for advanced usage

## Need Help?

- Check if Ollama is running: `ollama list`
- Verify Python version: `python --version` (need 3.10+)
- Run tests: `pytest tests/`

---

**Remember:** Everything runs locally on your machine. No API keys, no cloud, 100% FREE! 🎉
