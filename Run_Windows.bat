@echo off
cd /d "%~dp0"
python -c "import pandas, sklearn, xgboost, joblib" || python -m pip install -r requirements.txt
python server.py
pause
