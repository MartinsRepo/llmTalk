@echo off
setlocal
chcp 65001 >nul
title llmTalk Local Observatory

cd /d "%~dp0"

if not exist ".venv\Scripts\llmtalk.exe" (
    echo [ERROR] Virtuelle Umgebung oder llmtalk.exe nicht gefunden:
    echo         "%~dp0.venv\Scripts\llmtalk.exe"
    echo.
    echo Bitte zuerst .venv erstellen und das Paket installieren:
    echo   python -m venv .venv
    echo   .\.venv\Scripts\pip.exe install -e .
    echo.
    pause
    exit /b 1
)

echo Starte llmTalk Web Observatory (http://127.0.0.1:8765) ...
echo Zum Beenden Strg+C druecken.
echo.

".venv\Scripts\llmtalk.exe" web --open %*

if errorlevel 1 (
    echo.
    echo [ERROR] llmTalk wurde mit einem Fehler beendet. Exit-Code: %ERRORLEVEL%
    pause
)

endlocal
