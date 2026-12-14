@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if not errorlevel 1 py -3 -m venv .venv
    if not exist ".venv\Scripts\python.exe" python -m venv .venv
    if not exist ".venv\Scripts\python.exe" goto python_error
)
set "booking_python=.venv\Scripts\python.exe"
"%booking_python%" -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,14)))"
if errorlevel 1 goto python_error
"%booking_python%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto run_error
echo Buka http://localhost:8501 di browser. Tekan Ctrl+C untuk berhenti.
"%booking_python%" -m streamlit run app.py --server.address localhost --server.headless true
if errorlevel 1 goto run_error
exit /b 0

:python_error
echo Diperlukan Python 3.11 sampai 3.14. Jika .venv memakai versi lain, ganti nama folder .venv lalu ulangi.
pause
exit /b 1

:run_error
echo Periksa pesan di atas. Lihat README.md untuk instalasi manual dan pilihan port.
pause
exit /b 1
