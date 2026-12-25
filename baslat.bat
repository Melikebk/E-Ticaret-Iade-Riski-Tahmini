@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto hata
python -m streamlit run uygulama.py
:hata
pause
