# 🌐 RAG Assistant - Web UI Guide

## 🎉 Beautiful Web Interface Available!

Instead of using the command line, you can now use a modern web interface!

---

## 🚀 Quick Start

### Option 1: Double-Click (Easiest)
Just double-click:
```
launch_ui.bat
```

### Option 2: Command Line
```bash
python -m src.rag_assistant.web_ui
```

The UI will automatically open in your browser at: **http://localhost:7860**

---

## 🎨 Features

### 💬 Chat Interface
- Ask questions in a natural chat format
- See AI responses with source code references
- View conversation history
- Example questions provided

### 📊 Database Status
- Real-time database statistics
- Number of indexed chunks
- Current model information
- One-click refresh

### 📥 Ingest Codebase
- Easy form to add new code
- Progress tracking
- Detailed results with statistics
- Support for multiple file patterns

### ❓ Built-in Help
- Complete usage guide
- Example questions
- Troubleshooting tips
- Feature documentation

---

## 📸 What You'll See

### Chat Tab
```
┌─────────────────────────────────────────┐
│  💬 Ask Questions                       │
├─────────────────────────────────────────┤
│                                         │
│  You: How does the ingestion work?     │
│                                         │
│  🤖: The ingestion pipeline...          │
│      [Detailed explanation]             │
│                                         │
│      📚 Sources:                        │
│      1. main.py:cmd_ingest              │
│         Type: function                  │
│         Lines: 29-72                    │
│                                         │
├─────────────────────────────────────────┤
│  Your Question: [              ] [Ask]  │
└─────────────────────────────────────────┘
```

### Status Tab
```
┌─────────────────────────────────────────┐
│  📊 Database Status                     │
├─────────────────────────────────────────┤
│                                         │
│  Database Path: ./chroma_db             │
│  Collection: code_chunks                │
│  Total Chunks: 1,389                    │
│  Encryption: ❌ Disabled                │
│  Model: codellama                       │
│                                         │
│  ✅ System is ready!                    │
│                                         │
│  [🔄 Refresh Status]                    │
└─────────────────────────────────────────┘
```

### Ingest Tab
```
┌─────────────────────────────────────────┐
│  📥 Ingest Codebase                     │
├─────────────────────────────────────────┤
│                                         │
│  Root Path: [C:\path\to\project    ]   │
│  Patterns:  [*.py                  ]   │
│                                         │
│  [🚀 Start Ingestion]                   │
│                                         │
│  ✅ Ingestion Complete!                 │
│  Files Found: 12                        │
│  Chunks Created: 139                    │
│  Status: COMPLETED                      │
└─────────────────────────────────────────┘
```

---

## 💡 Usage Tips

### Asking Questions
1. Type your question in the text box
2. Click "Ask" or press Enter
3. Wait for the AI to process (first query is slower)
4. View the response with source references
5. Ask follow-up questions

### Best Questions
- "What classes are in this codebase?"
- "How does [feature] work?"
- "Explain the [component] implementation"
- "What methods does [class] have?"
- "Show me the [functionality] code"

### Ingesting Code
1. Go to "Ingest Codebase" tab
2. Enter the full path to your project
3. Specify file patterns (e.g., `*.py, *.js`)
4. Click "Start Ingestion"
5. Wait for completion (may take a few minutes)

---

## 🎯 Advantages Over CLI

| Feature | CLI | Web UI |
|---------|-----|--------|
| **Ease of Use** | Commands to remember | Point and click |
| **Visual Feedback** | Text only | Rich formatting |
| **Chat History** | None | Full conversation |
| **Source Display** | Plain text | Formatted with syntax |
| **Status Check** | Run command | One-click refresh |
| **Ingestion** | Complex command | Simple form |
| **Help** | Separate docs | Built-in help tab |

---

## ⚙️ Advanced Options

### Custom Port
```bash
python -m src.rag_assistant.web_ui --port 8080
```

### Different Model
```bash
python -m src.rag_assistant.web_ui --model llama2
```

### Share Publicly (Temporary Link)
```bash
python -m src.rag_assistant.web_ui --share
```

### Custom Database
```bash
python -m src.rag_assistant.web_ui --db-path /path/to/db
```

---

## 🔧 Troubleshooting

### UI Won't Start
```bash
# Install Gradio
pip install gradio>=4.0.0

# Try launching again
python -m src.rag_assistant.web_ui
```

### Port Already in Use
```bash
# Use a different port
python -m src.rag_assistant.web_ui --port 8080
```

### Slow Responses
- First query loads models (normal)
- Subsequent queries are faster
- Check Ollama is running: `ollama list`

### Browser Doesn't Open
Manually open: **http://localhost:7860**

---

## 🎊 Enjoy!

The web UI makes it super easy to:
- ✅ Ask questions about your code
- ✅ See beautiful formatted responses
- ✅ Track conversation history
- ✅ Manage your database
- ✅ Ingest new codebases

All with a modern, user-friendly interface! 🚀

---

## 📚 More Information

- **CLI Guide**: See `DEMO_GUIDE.md` for command-line usage
- **Quick Start**: See `QUICK_START.md` for setup
- **System Info**: See `SYSTEM_READY.md` for status

---

**Remember**: Everything runs locally - no internet, no API costs! 🎉
