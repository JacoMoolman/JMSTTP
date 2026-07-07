@echo off
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"
python -u "%SCRIPT_DIR%speech_to_text.py"
