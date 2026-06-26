@echo off
set "PARAKEET_CPP_DIR=G:\parakeecpp"

if not exist "%PARAKEET_CPP_DIR%\run_speech_to_text.bat" (
    echo Parakeet.cpp launcher not found: %PARAKEET_CPP_DIR%\run_speech_to_text.bat
    pause
    exit /b 1
)

cd /d "%PARAKEET_CPP_DIR%"
call "%PARAKEET_CPP_DIR%\run_speech_to_text.bat"
