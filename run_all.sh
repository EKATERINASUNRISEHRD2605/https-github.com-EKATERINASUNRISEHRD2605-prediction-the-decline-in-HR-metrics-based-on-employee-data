#!/usr/bin/env bash
# Полная пересборка проекта: обучение, графики, проверки по замечаниям и отчёт.
set -euo pipefail

python -m pip install -r requirements.txt
python train.py
python analysis_plots.py
python make_report.py

echo
echo "Готово. Приложение:"
echo "  python -m streamlit run app.py"
echo "  python -m streamlit run digital_twin.py"
