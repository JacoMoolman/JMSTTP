@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PARAKEET_VENV=J:\models\parakeet-tdt-1.1b-venv"
set "PARAKEET_MODEL_ROOT=J:\models"
set "PARAKEET_MODEL_NAME=nvidia/parakeet-tdt-1.1b"
set "HF_HOME=J:\models\huggingface"
set "HUGGINGFACE_HUB_CACHE=J:\models\huggingface\hub"
set "NEMO_CACHE_DIR=J:\models\nemo"
cd /d "%SCRIPT_DIR%"

if not exist "%PARAKEET_VENV%\Scripts\python.exe" (
    echo Parakeet virtual environment not found: %PARAKEET_VENV%
    echo Expected Python at: %PARAKEET_VENV%\Scripts\python.exe
    pause
    exit /b 1
)

"%PARAKEET_VENV%\Scripts\python.exe" -u "%SCRIPT_DIR%speech_to_text.py"
if errorlevel 1 pause
