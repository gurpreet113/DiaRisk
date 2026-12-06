@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (set PYTHON=python) else (set PYTHON=py)
if not exist .venv\Scripts\python.exe (
  echo [1/4] Creating Python virtual environment...
  %PYTHON% -m venv .venv
  if errorlevel 1 goto error
)
echo [2/4] Installing dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
if not exist model\diabetes_model.pkl (
  echo [3/4] Training model. First run downloads the public PIMA dataset...
  .venv\Scripts\python.exe train_model.py
  if errorlevel 1 goto error
) else (
  echo [3/4] Existing trained model found; skipping training.
)
echo [4/4] Starting DiaRisk at http://127.0.0.1:5000
.venv\Scripts\python.exe app.py
exit /b 0
:error
echo.
echo Setup failed. Check the error above and the README troubleshooting section.
pause
exit /b 1
