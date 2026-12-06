#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
  echo "[1/4] Creating Python virtual environment..."
  "$PYTHON_BIN" -m venv .venv
fi
echo "[2/4] Installing dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
if [ ! -f model/diabetes_model.pkl ]; then
  echo "[3/4] Training model. First run downloads the public PIMA dataset..."
  .venv/bin/python train_model.py
else
  echo "[3/4] Existing trained model found; skipping training."
fi
echo "[4/4] Starting DiaRisk at http://127.0.0.1:5000"
exec .venv/bin/python app.py
