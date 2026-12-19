@echo off
cd /d "%~dp0"
python --version
if errorlevel 1 (
  echo Python 3.12 is required. Install it and add it to PATH.
  pause
  exit /b 1
)
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Check Python and internet connection.
  pause
  exit /b 1
)
python -m streamlit run app.py
pause
