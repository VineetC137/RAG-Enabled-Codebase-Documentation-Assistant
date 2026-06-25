@echo off
REM Demo script to test the RAG Assistant with various queries

echo ============================================================
echo RAG ASSISTANT - DEMO QUERIES
echo ============================================================
echo.

:menu
echo Choose a demo query:
echo.
echo 1. Check database status
echo 2. What classes are available?
echo 3. How does the vector database work?
echo 4. Explain the multi-agent system
echo 5. What are the main components?
echo 6. Custom query (enter your own)
echo 7. Exit
echo.
set /p choice="Enter your choice (1-7): "

if "%choice%"=="1" goto status
if "%choice%"=="2" goto query1
if "%choice%"=="3" goto query2
if "%choice%"=="4" goto query3
if "%choice%"=="5" goto query4
if "%choice%"=="6" goto custom
if "%choice%"=="7" goto end

echo Invalid choice. Please try again.
echo.
goto menu

:status
echo.
echo Running: Database Status Check
echo ============================================================
python -m src.rag_assistant status
echo.
pause
goto menu

:query1
echo.
echo Running: What classes are available?
echo ============================================================
python -m src.rag_assistant query --query "What classes are available in the codebase?"
echo.
pause
goto menu

:query2
echo.
echo Running: How does the vector database work?
echo ============================================================
python -m src.rag_assistant query --query "How does the vector database work?"
echo.
pause
goto menu

:query3
echo.
echo Running: Explain the multi-agent system
echo ============================================================
python -m src.rag_assistant query --query "Explain how the multi-agent system processes queries"
echo.
pause
goto menu

:query4
echo.
echo Running: What are the main components?
echo ============================================================
python -m src.rag_assistant query --query "What are the main components of this system?"
echo.
pause
goto menu

:custom
echo.
set /p custom_query="Enter your query: "
echo.
echo Running: %custom_query%
echo ============================================================
python -m src.rag_assistant query --query "%custom_query%"
echo.
pause
goto menu

:end
echo.
echo Thank you for using RAG Assistant Demo!
echo.
exit /b 0
