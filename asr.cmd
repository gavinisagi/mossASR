@echo off
rem MOSS ASR one-click transcribe: auto-start server + transcribe to results\
rem Usage: asr.cmd <audio-or-video> [more files...]
setlocal
set ROOT=%~dp0

if "%~1"=="" (
    echo Usage: asr.cmd ^<audio/video file^> [more files...]
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\start_server.ps1"
if errorlevel 1 exit /b 1

"%ROOT%MOSS-Transcribe-Diarize\.venv\Scripts\python.exe" "%ROOT%scripts\asr_client.py" %*
endlocal
