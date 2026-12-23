@echo off
setlocal
cd /d "%~dp0"
if not exist "..\.venv\Scripts\pythonw.exe" goto missing
if not exist "serveur033.py" goto missing
start "" "..\.venv\Scripts\pythonw.exe" -B "%~dp0serveur033.py"
exit /b
:missing
echo TysonLM - Environnement Python ou fichier serveur manquant. Consultez le README.
pause
exit /b 1
