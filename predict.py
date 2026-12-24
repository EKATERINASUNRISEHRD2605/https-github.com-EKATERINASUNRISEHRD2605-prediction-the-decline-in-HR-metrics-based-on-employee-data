"""Предсказания той же модели, которую использует приложение."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from hr_core import DATA, RESULTS, score_rows


def predict(frame):
    bundle = joblib.load(RESULTS / 'models.joblib')
    with threadpool_limits(limits=1):
        return score_rows(frame, bundle, bundle['snapshot'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('excel', nargs='?', default=DATA, type=Path)
    parser.add_argument('output', nargs='?', default='predictions.csv', type=Path)
    args = parser.parse_args()
    result = predict(pd.read_excel(args.excel))
    result.to_csv(args.output, index=False, encoding='utf-8-sig')
    print(f'Сохранено {len(result)} строк: {args.output}')
