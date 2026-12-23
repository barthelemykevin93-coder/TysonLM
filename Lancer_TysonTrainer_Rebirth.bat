@echo off
cd /d "%~dp0"
"tysonlm_hybrid\.venv\Scripts\python.exe" -X utf8 -B -m tysontrainer.rebirth %*
pause
