@echo off
cd /d "%~dp0backend"
echo Starting image colorization server at http://127.0.0.1:5000
echo (No Node.js required — uses colorizer-web\static)
echo.
python -m uvicorn app:app --host 0.0.0.0 --port 5000
pause
