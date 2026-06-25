@echo off
REM Launch the RAG Assistant Web UI

echo.
echo ============================================================
echo RAG Assistant - Web UI Launcher
echo ============================================================
echo.

REM Check if gradio is installed
python -c "import gradio" 2>nul
if errorlevel 1 (
    echo Installing Gradio...
    pip install gradio>=4.0.0
    echo.
)

echo Starting Web UI...
echo.
echo The UI will open in your browser automatically.
echo If not, open: http://localhost:7860
echo.
echo Press Ctrl+C to stop the server.
echo.
echo ============================================================
echo.

python -m src.rag_assistant.web_ui

pause
