@echo off
rem Opens the F1 Strategy Lab dashboard in your web browser.
rem Double-click this file (or run it from a terminal). Close this window to stop the dashboard.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The project's Python environment was not found.
    echo Create it first:  python -m venv .venv   then   .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "results\summary.json" (
    echo The models have not been trained yet.
    echo Open lap_time_models.ipynb and run all cells first.
    pause
    exit /b 1
)

echo Starting F1 Strategy Lab... your browser will open in a few seconds.
".venv\Scripts\python.exe" -m streamlit run dashboard\app.py
pause
