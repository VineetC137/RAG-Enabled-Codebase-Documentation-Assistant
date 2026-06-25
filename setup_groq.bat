@echo off
echo ========================================
echo   Groq API Setup for Fast Responses
echo ========================================
echo.
echo Step 1: Get your Groq API key from https://console.groq.com
echo Step 2: Enter your API key below
echo.
set /p GROQ_KEY="Enter your Groq API key (starts with gsk_): "
echo.
echo Setting environment variables...
set LLM_PROVIDER=groq
set LLM_API_KEY=%GROQ_KEY%
echo.
echo ✅ Environment variables set!
echo.
echo Starting web UI with Groq (FAST mode)...
python -m src.rag_assistant.web_ui
