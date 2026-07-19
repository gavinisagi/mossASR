@echo off
rem Stop the vLLM server and free GPU memory
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_server.ps1"
