# Прогнозы по сотрудникам · ВКР

В `data/HR_synthetic.xlsx` находится синтетическая таблица. Готовая модель, метрики, графики и выгрузка коэффициентов находятся в `results/`. Постановка задачи и методика оценки описаны в `results/REPORT.md`.

## Запуск

Выполни команды из папки проекта:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Для запуска сценарного анализа выполни `python -m streamlit run digital_twin.py`. Цифровой двойник использует separated-датасет `data/HR_synthetic.xlsx` и переобученную модель `results/models.joblib` (AP 0,408 на тесте, порог 0,14). Ноутбук `HR_Satisfaction_VKR.ipynb` показывает результаты обучения. В последней ячейке есть кнопка запуска Streamlit из локального Jupyter. Для пакетных прогнозов доступен `python predict.py`.

## Пересчёт результатов

```bash
python train.py
python analysis_plots.py
python make_report.py
```

`results/models.joblib` используется приложениями. `results/test_metrics.csv` содержит метрики, `results/evaluation.png` — графики проверки на тесте, `results/attrition_weights.csv` — коэффициенты модели ухода.

В последней ячейке ноутбука есть отдельные кнопки для карточки сотрудника (8501) и цифрового двойника (8502). При изменении оклада цифровой двойник рассчитывает желаемую зарплату с исходным окладом сотрудника.
