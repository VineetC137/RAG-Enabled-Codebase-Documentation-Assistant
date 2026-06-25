@echo off
REM Quick Start Script for RAG Codebase Assistant (Windows)
echo ========================================
echo RAG Codebase Assistant - Quick Start
echo ========================================
echo.

REM Check if Ollama is installed
echo [1/4] Checking Ollama installation...
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Ollama is not installed!
    echo Please install from: https://ollama.com/download
    pause
    exit /b 1
)
echo ✓ Ollama is installed
echo.

REM Check if codellama model is available
echo [2/4] Checking AI model...
ollama list | findstr "codellama" >nul 2>&1
if %errorlevel% neq 0 (
    echo Downloading codellama model (this may take 5-10 minutes)...
    ollama pull codellama
    if %errorlevel% neq 0 (
        echo ERROR: Failed to download model
        pause
        exit /b 1
    )
)
echo ✓ AI model is ready
echo.

REM Check Python dependencies
echo [3/4] Checking Python dependencies...
python -c "import langchain" >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing Python dependencies...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo ERROR: Failed to install dependencies
        pause
        exit /b 1
    )
)
echo ✓ Dependencies are installed
echo.

REM Show menu
echo [4/4] Ready to use!
echo.
echo ========================================
echo What would you like to do?
echo ========================================
echo 1. Index a codebase (ingest)
echo 2. Ask a question (query)
echo 3. Check database status
echo 4. Run example ingestion
echo 5. Exit
echo.
set /p choice="Enter your choice (1-5): "

if "%choice%"=="1" goto ingest
if "%choice%"=="2" goto query
if "%choice%"=="3" goto status
if "%choice%"=="4" goto example
if "%choice%"=="5" goto end
goto menu

:ingest
echo.
set /p project_path="Enter path to your project (e.g., ./my_project): "
echo.
echo Indexing codebase...
python -m src.rag_assistant ingest --root-path "%project_path%" --patterns "**/*.py"
echo.
pause
goto end

:query
echo.
set /p question="Enter your question: "
echo.
echo Processing query...
python -m src.rag_assistant query --query "%question%"
echo.
pause
goto end

:status
echo.
echo Checking database status...
python -m src.rag_assistant status
echo.
pause
goto end

:example
echo.
echo Running example: Indexing the RAG Assistant itself...
python -m src.rag_assistant ingest --root-path ./src/rag_assistant --patterns "**/*.py"
echo.
echo Now you can ask questions like:
echo   python -m src.rag_assistant query --query "How does the parser work?"
echo.
pause
goto end

:end
echo.
echo Thank you for using RAG Codebase Assistant!
echo For more information, see QUICK_START.md
pause
