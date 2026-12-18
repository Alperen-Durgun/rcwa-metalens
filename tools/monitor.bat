@echo off
title rcwa-metalens monitor
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m rcwa.cli monitor --watch 15
pause
