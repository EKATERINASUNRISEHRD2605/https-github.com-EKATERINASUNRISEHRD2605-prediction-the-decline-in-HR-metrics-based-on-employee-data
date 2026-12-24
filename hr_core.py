"""Подготовка признаков и общий интерфейс трёх обученных моделей."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'HR_synthetic.xlsx'
RESULTS = ROOT / 'results'
SNAPSHOT = pd.Timestamp('2025-12-31')
SEED = 42
TARGETS = ['Attrition', 'DesiredSalary', 'Satisfaction Score']
REQUESTED_OHE = [
    'Rec_Education Level', 'Performance Score', 'Engagement Score',
    'Work-Life Balance Score',
]
CATEGORICAL = [
    'Title', 'DepartmentType', 'BusinessUnit', 'EmployeeType', 'HasOvertime',
    *REQUESTED_OHE,
]
NUMERIC = [
    'Salary', 'MarketSalary', 'MonthlyBonus', 'Current Employee Rating',
    'Rec_Years of Experience', 'TrainingCount', 'TrainingSuccessRate',
    'TotalTrainingDays', 'TotalTrainingCost', 'TenureAtSnapshot',
]
ADDED = [
    'SalaryToMarket', 'BonusToSalary', 'TotalMonthlyPay', 'OvertimeBelowMarket',
    'DaysSinceTraining', 'HasTraining', 'DaysFromApplicationToStart',
    'UniqueTrainingPrograms', 'HasInternalTraining', 'HasExternalTraining',
]
RAW_COLUMNS = [
    *CATEGORICAL, *[name for name in NUMERIC if name != 'TenureAtSnapshot'],
    'StartDate', 'LastTrainingDate', 'Rec_Application Date', 'TrainingPrograms', 'TrainingTypes',
]
LEAKAGE = ['ExitDate', 'EmployeeStatus', 'TerminationType', 'TerminationDescription']

# Включается в train_poly2.py: полиномиальные признаки второго порядка (квадраты и парные произведения).
USE_POLY2 = False


def require_columns(frame, cols):
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError('Не найдены столбцы ' + ', '.join(missing))


def read_data(path=DATA):
    frame = pd.read_excel(path)
    require_columns(frame, [*RAW_COLUMNS, *TARGETS, 'EmpID'])
    if frame['EmpID'].isna().any() or frame['EmpID'].duplicated().any():
        raise ValueError('В учебной таблице нужны уникальные EmpID.')
    if frame[TARGETS].isna().any().any():
        raise ValueError('В трёх целевых колонках нужны фактические ответы.')
    if not frame['Attrition'].isin(['Active', 'Left']).all():
        raise ValueError('Для Attrition ожидаются Active и Left.')
    if not frame['Satisfaction Score'].isin(range(1, 6)).all():
        raise ValueError('Оценки условий должны быть целыми числами от 1 до 5.')
    if not (pd.to_numeric(frame['DesiredSalary'], errors='coerce') > 0).all():
        raise ValueError('Для DesiredSalary ожидается положительная сумма.')
    return frame


def engineer(frame, snapshot=SNAPSHOT):
    require_columns(frame, RAW_COLUMNS)
    if frame.empty:
        raise ValueError('Добавьте в таблицу хотя бы одну строку.')
    snapshot = pd.Timestamp(snapshot)
    x = pd.DataFrame(index=frame.index)
    for col in CATEGORICAL:
        values = frame[col]
        if col in ['Engagement Score', 'Work-Life Balance Score']:
            values = pd.to_numeric(values, errors='coerce').where(lambda s: s.isin(range(1, 6))).astype('Int64')
        x[col] = values.astype('string').str.strip().replace('', pd.NA).fillna('Missing').astype(str)
    for col in NUMERIC[:-1]:
        x[col] = pd.to_numeric(frame[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    if not (x['Salary'] > 0).all():
        raise ValueError('Для прогноза желаемой зарплаты Salary должен быть положительным во всех строках.')
    x['MarketSalary'] = x['MarketSalary'].where(x['MarketSalary'] > 0)
    for col in ['MonthlyBonus', 'Rec_Years of Experience', 'TrainingCount', 'TotalTrainingDays', 'TotalTrainingCost']:
        x[col] = x[col].where(x[col] >= 0)
    x['TrainingSuccessRate'] = x['TrainingSuccessRate'].where(x['TrainingSuccessRate'].between(0, 1))
    x['Current Employee Rating'] = x['Current Employee Rating'].where(x['Current Employee Rating'].isin(range(1, 6)))

    start = pd.to_datetime(frame['StartDate'], errors='coerce')
    if (start > snapshot).any():
        raise ValueError('Дата среза должна быть не раньше даты найма каждой строки.')
    last_training = pd.to_datetime(frame['LastTrainingDate'], errors='coerce')
    application = pd.to_datetime(frame['Rec_Application Date'], errors='coerce')
    x['TenureAtSnapshot'] = (snapshot - start).dt.days / 365.25
    x['SalaryToMarket'] = x['Salary'] / x['MarketSalary']
    x['BonusToSalary'] = x['MonthlyBonus'] / x['Salary']
    x['TotalMonthlyPay'] = x['Salary'] + x['MonthlyBonus']
    x['OvertimeBelowMarket'] = (x['HasOvertime'].eq('Yes') & x['SalaryToMarket'].lt(1)).astype(float)
    x.loc[x['SalaryToMarket'].isna() | x['HasOvertime'].eq('Missing'), 'OvertimeBelowMarket'] = np.nan
    training_days = (snapshot - last_training).dt.days
    x['DaysSinceTraining'] = training_days.where(training_days.ge(0))
    x['HasTraining'] = x['TrainingCount'].gt(0).where(x['TrainingCount'].notna()).astype(float)
    hiring_days = (start - application).dt.days
    x['DaysFromApplicationToStart'] = hiring_days.where(hiring_days.ge(0))
    programs = frame['TrainingPrograms'].fillna('').astype(str).str.split(';')
    x['UniqueTrainingPrograms'] = programs.map(lambda items: len({s.strip() for s in items if s.strip()}))
    training_types = frame['TrainingTypes'].fillna('').astype(str)
    for training_type in ['Internal', 'External']:
        x[f'Has{training_type}Training'] = training_types.str.contains(
            rf'(?:^|;)\s*{training_type}\s*(?:;|$)', regex=True,
        ).astype(int)
    return x


def targets(frame):
    y = frame[TARGETS].copy()
    y['Attrition'] = y['Attrition'].eq('Left').astype(int)
    return y


def preprocessing(added=True, predicted=(), poly=None):
    if poly is None:
        poly = USE_POLY2
    numeric_cols = NUMERIC + (ADDED if added else []) + list(predicted)
    numeric_steps = [SimpleImputer(strategy='median'), StandardScaler()]
    if poly:
        # Квадраты и парные произведения только количественных признаков.
        # Целевые переменные сюда не входят: NUMERIC и ADDED содержат только входы.
        numeric_steps.append(PolynomialFeatures(degree=2, include_bias=False))
    return ColumnTransformer([
        ('num', make_pipeline(*numeric_steps), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL),
    ])


class SalaryRatioRegressor(RegressorMixin, BaseEstimator):
    """Обучается на логарифме отношения, возвращает сумму в рублях."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        ratio = np.asarray(y) / X['Salary'].to_numpy()
        self.estimator_ = clone(self.estimator).fit(X, np.log(ratio))
        return self

    def predict(self, X):
        return X['Salary'].to_numpy() * np.exp(self.estimator_.predict(X))


class OrdinalLogistic(RegressorMixin, BaseEstimator):
    """Четыре порога P(y > k). Медиана даёт целую оценку для MAE."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.models_ = []
        for level in range(1, 5):
            above = np.asarray(y) > level
            if np.unique(above).size == 1:
                self.models_.append(float(above.mean()))
            else:
                model = LogisticRegression(C=self.C, max_iter=500)
                self.models_.append(model.fit(X, above))
        return self

    def predict(self, X):
        probabilities = []
        for model in self.models_:
            if isinstance(model, float):
                probabilities.append(np.full(len(X), model))
            else:
                probabilities.append(model.predict_proba(X)[:, 1])
        survival = np.minimum.accumulate(np.column_stack(probabilities), axis=1)
        return 1 + (survival > 0.5).sum(axis=1)


def scores_1_to_5(prediction):
    return np.clip(np.rint(prediction), 1, 5).astype(int)


SALARY_PREDICTION = 'PredictedDesiredSalary'
SAT_PREDICTION = 'PredictedSatisfactionScore'


def salary_input(x, predicted_salary, enabled):
    return x.assign(**{SALARY_PREDICTION: predicted_salary}) if enabled else x


def attrition_input(x, predicted_salary, predicted_satisfaction, enabled):
    if not enabled:
        return x
    return x.assign(**{SALARY_PREDICTION: predicted_salary, SAT_PREDICTION: predicted_satisfaction})


def predict_upstream(bundle, x, *, salary_features=None):
    salary = np.maximum(0, bundle['salary'].predict(x if salary_features is None else salary_features))
    grade_x = salary_input(x, salary, bundle['grade_uses_salary'])
    satisfaction = scores_1_to_5(bundle['grade'].predict(grade_x))
    return salary, satisfaction


def prediction_inputs(frame, bundle, snapshot=SNAPSHOT, *, salary_basis=None):
    x = engineer(frame, snapshot)
    salary_features = None if salary_basis is None else engineer(frame.assign(Salary=salary_basis), snapshot)
    salary, satisfaction = predict_upstream(bundle, x, salary_features=salary_features)
    x_attr = attrition_input(x, salary, satisfaction, bundle['attrition_uses_upstream'])
    return x_attr, salary, satisfaction


def score_rows(frame, bundle, snapshot=SNAPSHOT, *, salary_basis=None):
    x_attr, salary, satisfaction = prediction_inputs(frame, bundle, snapshot, salary_basis=salary_basis)
    probability = bundle['attrition'].predict_proba(x_attr)[:, 1]
    result = pd.DataFrame(index=frame.index)
    for id_field in ['EmpID', 'FirstName', 'LastName', 'Title']:
        if id_field in frame:
            result[id_field] = frame[id_field]
    result['AttritionProbability'] = probability
    result['DesiredSalaryPrediction'] = np.rint(salary).astype(int)
    result['SatisfactionScorePrediction'] = satisfaction
    return result


def find_surnames(frame, query):
    """Ищет точные совпадения, а если их нет — начало фамилии."""
    query = query.strip().casefold()
    surnames = frame['LastName'].str.strip().str.casefold()
    if not query:
        return frame.iloc[:0]
    exact = surnames.eq(query)
    matches = exact if exact.any() else surnames.str.startswith(query, na=False)
    return frame.loc[matches].sort_values(['LastName', 'FirstName', 'EmpID'])
