# 🚀 Setup Guide for Collaborators

This guide helps you set up the RAG Codebase Documentation Assistant on your machine.

## Prerequisites

- Python 3.8 or higher
- Git installed
- Internet connection

## Quick Setup (5 minutes)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-codebase-assistant.git
cd rag-codebase-assistant
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Up API Key

Create a `.env` file in the project root:

```bash
# Copy the example file
copy .env.example .env
```

Edit `.env` and add your Groq API key:

```
GROQ_API_KEY=your_actual_groq_api_key_here
LLM_PROVIDER=groq
```

**Get a free Groq API key**: https://console.groq.com/keys

### 4. Run the Web UI

```bash
# Windows
$env:GROQ_API_KEY='your_key_here'; $env:LLM_PROVIDER='groq'; python -m src.rag_assistant.web_ui

# Linux/Mac
export GROQ_API_KEY='your_key_here'
export LLM_PROVIDER='groq'
python -m src.rag_assistant.web_ui
```

Or use the launcher script:

```bash
# Windows
launch_ui.bat

# Linux/Mac
./launch_ui.sh
```

### 5. Open in Browser

Go to: http://localhost:7860

## 🎯 Quick Test

1. Go to "Ask Questions" tab
2. Try: "What classes are available in the codebase?"
3. You should get a response in 1-2 seconds!

## 📁 Project Structure

```
rag-codebase-assistant/
├── src/rag_assistant/       # Main source code
│   ├── agents/              # Specialized agents
│   ├── web_ui.py           # Web interface
│   ├── multi_agent_system.py
│   └── ...
├── tests/                   # Test suite
├── examples/                # Usage examples
├── chroma_db/              # Vector database (gitignored)
├── requirements.txt        # Python dependencies
└── README.md              # Main documentation
```

## 🔧 Troubleshooting

### "Module not found" errors
```bash
pip install -r requirements.txt
```

### "Port already in use"
```bash
python -m src.rag_assistant.web_ui --port 7861
```

### Slow responses
Make sure you're using Groq (not Ollama):
```bash
echo $env:LLM_PROVIDER  # Should show "groq"
```

## 📚 Documentation

- **Quick Start**: See `QUICK_START.md`
- **Web UI Guide**: See `WEB_UI_GUIDE.md`
- **LLM Setup**: See `LLM_SETUP_GUIDE.md`

## 🤝 Contributing

1. Create a new branch: `git checkout -b feature-name`
2. Make your changes
3. Commit: `git commit -m "Description"`
4. Push: `git push origin feature-name`
5. Create a Pull Request

## 💡 Tips

- **First query is slower** - Models need to load
- **Use Groq for speed** - 1-2 second responses
- **Ingest your codebase** - Go to "Ingest Codebase" tab
- **Check database status** - See how many chunks are indexed

## 🆘 Need Help?

- Check the documentation in the repo
- Open an issue on GitHub
- Contact the project maintainer

---

Happy coding! 🎉
