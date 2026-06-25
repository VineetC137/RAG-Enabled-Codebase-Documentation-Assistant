# 🚀 LLM Provider Setup Guide

Switch from slow local Ollama to FAST free APIs like Groq or Gemini!

## ⚡ Speed Comparison

| Provider | Speed | Quality | Cost | Setup |
|----------|-------|---------|------|-------|
| **Ollama** | 🐌 1-3 min | Good | FREE | Easy |
| **Groq** | ⚡ 1-3 sec | Excellent | FREE* | Easy |
| **Gemini** | ⚡ 2-5 sec | Excellent | FREE* | Easy |

*Free tier with rate limits

---

## 🔥 Option 1: Groq (RECOMMENDED - Fastest)

### Step 1: Get API Key
1. Go to https://console.groq.com
2. Sign up (free)
3. Go to API Keys section
4. Create new API key
5. Copy the key (starts with `gsk_...`)

### Step 2: Install Package
```bash
pip install langchain-groq
```

### Step 3: Set Environment Variable
**Windows (PowerShell):**
```powershell
$env:LLM_PROVIDER="groq"
$env:LLM_API_KEY="gsk_your_key_here"
```

**Windows (CMD):**
```cmd
set LLM_PROVIDER=groq
set LLM_API_KEY=gsk_your_key_here
```

### Step 4: Run with Groq
```bash
python -m src.rag_assistant.web_ui
```

**Recommended Models:**
- `llama-3.3-70b-versatile` (best quality)
- `gemma2-9b-it` (fastest)

---

## 🌟 Option 2: Google Gemini

### Step 1: Get API Key
1. Go to https://makersuite.google.com/app/apikey
2. Sign in with Google
3. Click "Create API Key"
4. Copy the key (starts with `AIza...`)

### Step 2: Install Package
```bash
pip install langchain-google-genai
```

### Step 3: Set Environment Variable
**Windows (PowerShell):**
```powershell
$env:LLM_PROVIDER="gemini"
$env:LLM_API_KEY="AIza_your_key_here"
```

**Windows (CMD):**
```cmd
set LLM_PROVIDER=gemini
set LLM_API_KEY=AIza_your_key_here
```

### Step 4: Run with Gemini
```bash
python -m src.rag_assistant.web_ui
```

**Recommended Models:**
- `gemini-1.5-flash` (fast and free)
- `gemini-1.5-pro` (best quality)

---

## 🏠 Option 3: Keep Using Ollama (Local)

No changes needed! Just keep using it as is.

**Pros:** 100% private, no API keys, unlimited usage
**Cons:** Slow on CPU (1-3 minutes per query)

---

## 🎯 Quick Start (Groq - Fastest Setup)

1. **Get Groq API key**: https://console.groq.com
2. **Install package**:
   ```bash
   pip install langchain-groq
   ```
3. **Set environment variables** (PowerShell):
   ```powershell
   $env:LLM_PROVIDER="groq"
   $env:LLM_API_KEY="gsk_your_actual_key_here"
   ```
4. **Run**:
   ```bash
   python -m src.rag_assistant.web_ui
   ```

That's it! Queries will now be 100x faster! ⚡

---

## 📊 Rate Limits (Free Tiers)

| Provider | Requests/Min | Requests/Day |
|----------|--------------|--------------|
| Groq | 30 | 14,400 |
| Gemini | 15 | 1,500 |
| Ollama | Unlimited | Unlimited |

---

## 🔧 Changing Models

To use a different model, modify `web_ui.py` or `main.py`:

```python
# For Groq
system = MultiAgentSystem(vector_db, "llama-3.3-70b-versatile")

# For Gemini  
system = MultiAgentSystem(vector_db, "gemini-1.5-flash")

# For Ollama
system = MultiAgentSystem(vector_db, "codellama")
```

---

## ❓ Troubleshooting

**Error: "API key required"**
- Make sure you set the environment variable correctly
- Check the key starts with `gsk_` (Groq) or `AIza` (Gemini)

**Error: "Module not found"**
- Run `pip install langchain-groq` or `pip install langchain-google-genai`

**Still slow?**
- Check that `LLM_PROVIDER` is set correctly
- Restart the web UI after setting environment variables

---

## 💡 Pro Tips

1. **Groq is fastest** - Use for development and testing
2. **Gemini has higher quality** - Use for production
3. **Ollama is most private** - Use for sensitive code
4. **Mix and match** - Use Groq during day, Ollama at night

Enjoy blazing fast responses! 🚀
