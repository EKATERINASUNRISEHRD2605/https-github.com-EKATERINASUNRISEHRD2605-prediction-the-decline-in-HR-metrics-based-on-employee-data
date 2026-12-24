"""Разведочный анализ на train и графики итогового теста."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, mean_absolute_error
from threadpoolctl import threadpool_limits

from hr_core import (RAW_COLUMNS, RESULTS, SEED, TARGETS, attrition_input, engineer,
                     predict_upstream, read_data, salary_input, scores_1_to_5, targets)

TEAL = '#187f73'
BLUE = '#315486'
ORANGE = '#c76a3b'
PRIVATE = {'EmpID', 'FirstName', 'LastName', 'Supervisor', 'ADEmail', 'Rec_Phone Number', 'Rec_Email'}


def describe_fields(raw):
    rows = []
    for col in raw:
        s = raw[col]
        row = {'column': col, 'dtype': str(s.dtype), 'missing': int(s.isna().sum()),
               'unique': int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            q1, q3 = s.quantile([.25, .75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            row.update(mean=s.mean(), median=s.median(), min=s.min(), max=s.max(),
                       q1=q1, q3=q3, iqr_low=low, iqr_high=high,
                       outside_iqr=int((~s.between(low, high) & s.notna()).sum()))
        elif pd.api.types.is_datetime64_any_dtype(s):
            row.update(min=s.min(), median=s.median(), max=s.max())
        rows.append(row)
    return pd.DataFrame(rows)


def pages(columns, count):
    for start in range(0, len(columns), count):
        yield columns[start:start + count]


def distribution(ax, series, name):
    missing = series.isna().sum()
    if name in PRIVATE:
        counts = series.value_counts().to_numpy()
        ax.hist(counts, bins=min(12, max(1, len(np.unique(counts)))), color=BLUE)
        ax.set_xlabel('Строк на уникальное значение')
    elif pd.api.types.is_datetime64_any_dtype(series):
        series = series.dropna()
        ax.hist(series, bins=14, color=BLUE)
        ax.tick_params(axis='x', labelrotation=25)
        ax.tick_params(axis='x', labelsize=7)
    elif pd.api.types.is_numeric_dtype(series):
        if series.nunique() <= 10:
            counts = series.value_counts().sort_index()
            ax.bar(counts.index.astype(str), counts.values, color=TEAL)
        else:
            ax.hist(series.dropna(), bins=22, color=TEAL)
    else:
        counts = series.value_counts()
        most = counts.head(7)
        if len(counts) > 7:
            most = pd.concat([most, pd.Series({'Прочие': counts.iloc[7:].sum()})])
        ax.barh([str(c)[:32] for c in most.index[::-1]], most.values[::-1], color=BLUE)
        ax.tick_params(axis='y', labelsize=7)
    ax.set_title(f'{name} · пропуски {missing}', loc='left', fontsize=9)
    ax.grid(axis='y', alpha=.15)


def data_audit(raw, train, out=RESULTS):
    out.mkdir(parents=True, exist_ok=True)
    train_raw = raw.loc[train]
    describe_fields(raw).to_csv(out / 'data_dictionary_all.csv', index=False, encoding='utf-8-sig')
    describe_fields(train_raw).to_csv(out / 'train_summary_iqr.csv', index=False, encoding='utf-8-sig')
    checks = pd.Series({
        'Rows': len(raw), 'Columns': len(raw.columns), 'Full duplicates': raw.duplicated().sum(),
        'Duplicate EmpID': raw['EmpID'].duplicated().sum(),
        'Non-positive Salary': raw['Salary'].le(0).sum(), 'Non-positive MarketSalary': raw['MarketSalary'].le(0).sum(),
        'Negative MonthlyBonus': raw['MonthlyBonus'].lt(0).sum(),
        'Application after start': raw['Rec_Application Date'].gt(raw['StartDate']).sum(),
        'Training date before start': raw['LastTrainingDate'].lt(raw['StartDate']).sum(),
        'Survey after exit': raw['Survey Date'].gt(raw['ExitDate']).sum(),
        'Attrition / ExitDate mismatches': raw['Attrition'].eq('Left').ne(raw['ExitDate'].notna()).sum(),
    }, name='count').rename_axis('check').reset_index()
    checks.to_csv(out / 'data_checks.csv', index=False, encoding='utf-8-sig')

    with PdfPages(out / 'eda_distributions.pdf') as pdf:
        for cols in pages(list(train_raw.columns), 8):
            fig, axes = plt.subplots(4, 2, figsize=(12, 12), layout='constrained')
            fig.suptitle('Распределения исходных переменных · обучающая выборка', fontsize=16)
            for i, ax in enumerate(axes.flat):
                if i < len(cols):
                    distribution(ax, train_raw[cols[i]], cols[i])
                else:
                    ax.axis('off')
            pdf.savefig(fig)
            plt.close(fig)

    numeric = train_raw.select_dtypes(include='number').columns.tolist()
    with PdfPages(out / 'eda_boxplots.pdf') as pdf:
        for cols in pages(numeric, 12):
            fig, axes = plt.subplots(4, 3, figsize=(13, 9), layout='constrained')
            fig.suptitle('Диаграммы размаха · обучающая выборка', fontsize=16)
            for i, ax in enumerate(axes.flat):
                if i < len(cols):
                    ax.boxplot(train_raw[cols[i]].dropna(), orientation='horizontal', patch_artist=True,
                               boxprops={'facecolor': '#a5d8ce'}, flierprops={'markersize': 2, 'alpha': .45})
                    ax.set_title(cols[i], fontsize=9)
                    ax.set_yticks([])
                    ax.grid(axis='x', alpha=.2)
                else:
                    ax.axis('off')
            pdf.savefig(fig)
            plt.close(fig)

    pair_columns = [c for c in numeric if c in RAW_COLUMNS or c in TARGETS]
    pairs = [(x, y) for i, x in enumerate(pair_columns) for y in pair_columns[i + 1:]]
    sample = train_raw.sample(min(500, len(train_raw)), random_state=SEED)
    with PdfPages(out / 'eda_pairwise_scatter.pdf') as pdf:
        for page, plot_pairs in enumerate(pages(pairs, 12), 1):
            fig, axes = plt.subplots(4, 3, figsize=(13, 10), layout='constrained')
            fig.suptitle(f'Попарные графики · {len(sample)} строк train · страница {page}', fontsize=15)
            for i, ax in enumerate(axes.flat):
                if i < len(plot_pairs):
                    x, y = plot_pairs[i]
                    ax.scatter(sample[x], sample[y], s=6, alpha=.34, color=TEAL, linewidths=0, rasterized=True)
                    ax.set_xlabel(x, fontsize=8)
                    ax.set_ylabel(y, fontsize=8)
                    ax.tick_params(labelsize=7)
                else:
                    ax.axis('off')
            pdf.savefig(fig, dpi=110)
            plt.close(fig)
    train_raw[pair_columns].corr(method='spearman').to_csv(out / 'train_spearman.csv', encoding='utf-8-sig')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    fig.suptitle('Целевые переменные · обучающая выборка', fontsize=15, fontweight='bold')
    for ax, target in zip(axes, TARGETS):
        distribution(ax, train_raw[target], target)
        ax.set_ylabel('Сотрудники')
    fig.savefig(out / 'target_distributions.png', dpi=160, facecolor='white')
    plt.close(fig)
    return checks


def ordinal_scorer(model, x, y):
    return -mean_absolute_error(y, scores_1_to_5(model.predict(x)))


def feature_importance(raw, test, out=RESULTS):
    bundle = joblib.load(out / 'models.joblib')
    x, y = engineer(raw.loc[test]), targets(raw.loc[test])
    salary, grade = predict_upstream(bundle, x)
    variants = [
        (bundle['attrition'], attrition_input(x, salary, grade, bundle['attrition_uses_upstream']), 'average_precision'),
        (bundle['salary'], x, 'neg_mean_absolute_error'),
        (bundle['grade'], salary_input(x, salary, bundle['grade_uses_salary']), ordinal_scorer),
    ]
    rows = []
    with threadpool_limits(limits=1):
        for task, (model, x_model, scoring) in zip(TARGETS, variants):
            importance = permutation_importance(model, x_model, y[task], scoring=scoring,
                                                n_repeats=3, random_state=SEED, n_jobs=1)
            rows.extend({'task': task, 'feature': name, 'score_drop': mean, 'sd': sd}
                        for name, mean, sd in zip(x_model.columns, importance.importances_mean, importance.importances_std))
    pd.DataFrame(rows).to_csv(out / 'permutation_importance.csv', index=False, encoding='utf-8-sig')


def evaluation_plots(out=RESULTS):
    evidence = pd.read_csv(out / 'test_predictions.csv')
    metrics = pd.read_csv(out / 'test_metrics.csv')
    threshold = metrics.loc[metrics['selected_by_cv'] & metrics['task'].eq('Attrition'), 'threshold'].item()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout='constrained')
    fig.suptitle('Итоговая оценка · 900 отложенных строк', fontsize=17, fontweight='bold')
    p = evidence['Attrition_prediction']
    y = evidence['Attrition']
    PrecisionRecallDisplay.from_predictions(y, p, color=TEAL, ax=axes[0, 0])
    axes[0, 0].axhline(y.mean(), color=ORANGE, linestyle='--', label='Доля ушедших')
    axes[0, 0].set(xlabel='Полнота', ylabel='Точность положительных прогнозов', title='Уход · precision–recall')
    axes[0, 0].legend(loc='upper right', fontsize=8)
    ConfusionMatrixDisplay.from_predictions(y, p.ge(threshold), labels=[0, 1], display_labels=['Active', 'Left'],
                                            colorbar=False, cmap='Blues', ax=axes[0, 1])
    axes[0, 1].set(xlabel='Прогноз', ylabel='Факт', title=f'Уход · порог {threshold:.0%}')
    salary, salary_pred = evidence['DesiredSalary'] / 1000, evidence['DesiredSalary_prediction'] / 1000
    axes[1, 0].scatter(salary, salary_pred, color=TEAL, alpha=.42, s=12)
    lo, hi = min(salary.min(), salary_pred.min()), max(salary.max(), salary_pred.max())
    axes[1, 0].plot([lo, hi], [lo, hi], color=ORANGE, linestyle='--')
    axes[1, 0].set(xlabel='Фактическая сумма, тыс. ₽', ylabel='Прогноз, тыс. ₽', title='Желаемая зарплата')
    scores = evidence['Satisfaction Score_prediction'].round().clip(1, 5).astype(int)
    ConfusionMatrixDisplay.from_predictions(evidence['Satisfaction Score'], scores, labels=[1, 2, 3, 4, 5],
                                            colorbar=False, cmap='Greens', ax=axes[1, 1])
    axes[1, 1].set(xlabel='Прогноз', ylabel='Факт', title='Удовлетворённость · Satisfaction Score')
    fig.savefig(out / 'evaluation.png', dpi=160, facecolor='white')
    plt.close(fig)

    if not (out / 'permutation_importance.csv').exists():
        return
    imp = pd.read_csv(out / 'permutation_importance.csv')
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), layout='constrained')
    fig.suptitle('Влияние признаков при перемешивании · тест', fontsize=15, fontweight='bold')
    for ax, task, xlabel in zip(axes, TARGETS, ['Падение AP', 'Рост MAE, ₽', 'Рост MAE, баллы']):
        rows = imp[imp['task'].eq(task)].nlargest(8, 'score_drop').iloc[::-1]
        ax.barh(rows['feature'], rows['score_drop'], color=TEAL)
        ax.set(title=task, xlabel=xlabel)
        ax.axvline(0, color='#586579', linewidth=0.8)
    fig.savefig(out / 'feature_importance.png', dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    raw = read_data()
    split = pd.read_csv(RESULTS / 'split.csv')
    train_ids = split.loc[split['split'].eq('train'), 'EmpID']
    test_ids = split.loc[split['split'].eq('test'), 'EmpID']
    data_audit(raw, raw.index[raw['EmpID'].isin(train_ids)])
    feature_importance(raw, raw.index[raw['EmpID'].isin(test_ids)])
    evaluation_plots()
