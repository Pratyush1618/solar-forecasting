@echo off
echo ========================================
echo   Solar Forecasting Dashboard Launcher
echo ========================================
echo.

echo Checking dependencies...
pip install -q -r requirements.txt

echo.
echo Starting Streamlit Dashboard...
echo.
echo Dashboard will open in your browser at:
echo http://localhost:8501
echo.
echo Press Ctrl+C to stop the server
echo.

streamlit run app.py
