# ⚡ Speed Up Your RAG Assistant (1-3 seconds instead of minutes!)

## 🎯 Quick Setup - Groq (Recommended)

### 1. Get Free API Key
Go to: **https://console.groq.com**
- Sign up (free)
- Create API key
- Copy the key (starts with `gsk_...`)

### 2. Run Setup Script
```bash
setup_groq.bat
```
Enter your API key when prompted.

That's it! Queries will now be 100x faster! ⚡

---

## 🔧 Manual Setup

### Option A: PowerShell
```powershell
$env:LLM_PROVIDER="groq"
$env:LLM_API_KEY="gsk_your_key_here"
python -m src.rag_assistant.web_ui
```

### Option B: CMD
```cmd
set LLM_PROVIDER=groq
set LLM_API_KEY=gsk_your_key_here
python -m src.rag_assistant.web_ui
```

---

## 📊 Speed Comparison

| Provider | First Query | Subsequent | Setup |
|----------|-------------|------------|-------|
| Ollama (current) | 2-3 min | 1-2 min | ✅ Done |
| **Groq** | 2-5 sec | 1-3 sec | 2 min |
| Gemini | 3-6 sec | 2-5 sec | 2 min |

---

## 🆓 Free Tier Limits

**Groq:**
- 30 requests/minute
- 14,400 requests/day
- Perfect for development!

**Gemini:**
- 15 requests/minute  
- 1,500 requests/day
- Good for moderate use

---

## 💡 Which Should I Use?

- **Development/Testing**: Groq (fastest)
- **Production**: Groq or Gemini
- **Private/Sensitive Code**: Ollama (local)
- **No Internet**: Ollama (local)

---

## 📖 Full Documentation

See `LLM_SETUP_GUIDE.md` for:
- Gemini setup
- Model recommendations
- Troubleshooting
- Advanced configuration

---

Enjoy blazing fast responses! 🚀
