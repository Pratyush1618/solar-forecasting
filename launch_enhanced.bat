@echo off
echo ========================================
echo   ENHANCED Solar Forecasting Dashboard
echo   User-Friendly Edition with Satellite
echo ========================================
echo.

echo Installing dependencies...
pip install -q streamlit plotly pillow torch numpy pandas matplotlib scikit-learn pywavelets scipy

echo.
echo Starting User-Friendly Dashboard...
echo.
echo ========================================
echo   Dashboard URL: http://localhost:8501
echo ========================================
echo.
echo Features:
echo  - Multi-Site Forecasting
echo  - Satellite Image Analysis
echo  - Plain Language Interface
echo  - Visual Guides
echo.
echo Press Ctrl+C to stop
echo.

streamlit run app_enhanced.py
