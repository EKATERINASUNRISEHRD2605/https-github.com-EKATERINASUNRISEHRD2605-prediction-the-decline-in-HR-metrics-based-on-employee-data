"""Два способа ранжировать причины по логистической модели ухода."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from feature_translations import FEATURE_TRANSLATIONS, category_translation
from hr_core import prediction_inputs


@dataclass(frozen=True)
class Feature:
    name: str
    category: str | None = None
    mean: float = 0.0
    scale: float = 1.0

    @property
    def model_column(self):
        return f'num__{self.name}' if self.category is None else f'cat__{self.name}_{self.category}'

    @property
    def label(self):
        label = FEATURE_TRANSLATIONS.get(self.name, self.name)
        if self.category is not None:
            label += ' · ' + category_translation(self.name, self.category)
        return label


@dataclass(frozen=True)
class Reference:
    features: tuple[Feature, ...]
    medians: np.ndarray
    weights: np.ndarray
    employee_count: int


@dataclass(frozen=True)
class AdditiveReference:
    """Средний профиль в пространстве модели и коэффициенты логита."""
    features: tuple[Feature, ...]
    reference: np.ndarray
    weights: np.ndarray
    employee_count: int


@dataclass(frozen=True)
class Reason:
    feature: Feature
    employee_value: float
    reference_value: float
    deviation: float
    coefficient: float
    contribution: float


def model_features(preprocess):
    """Восстанавливает подписи по тому же порядку, что и у coef_."""
    numeric_cols = preprocess.transformers_[0][2]
    scaler = preprocess.named_transformers_['num'].named_steps['standardscaler']
    numeric = [Feature(name, mean=float(mean), scale=float(scale))
               for name, mean, scale in zip(numeric_cols, scaler.mean_, scaler.scale_)]
    category_cols = preprocess.transformers_[1][2]
    encoder = preprocess.named_transformers_['cat']
    category = [Feature(name, category=str(value))
                for name, values in zip(category_cols, encoder.categories_) for value in values]
    features = tuple(numeric + category)
    expected_names = [feature.model_column for feature in features]
    if list(preprocess.get_feature_names_out()) != expected_names:
        raise ValueError('Порядок признаков модели не совпадает с подписями факторов.')
    return features


def linear_components(bundle):
    attrition = bundle['attrition']
    estimator = attrition.named_steps['model']
    if not hasattr(estimator, 'coef_') or list(estimator.classes_) != [0, 1]:
        raise ValueError('Взвешенное объяснение доступно для бинарной логистической регрессии ухода.')
    return attrition.named_steps['preprocess'], estimator


def weights_table(bundle):
    """Итоговые веса всех столбцов, включая отдельные индикаторы One-Hot."""
    preprocess, estimator = linear_components(bundle)
    features = model_features(preprocess)
    weights = estimator.coef_[0]
    if len(features) != len(weights):
        raise ValueError('Число подписей и коэффициентов модели должно совпадать.')
    return pd.DataFrame([
        {'coef_index': i, 'model_column': feature.model_column, 'feature': feature.name,
         'category': feature.category, 'feature_ru': feature.label, 'weight': float(weight)}
        for i, (feature, weight) in enumerate(zip(features, weights))
    ]).sort_values('weight', ascending=False, kind='stable').reset_index(drop=True)


def build_reference(employees, bundle, snapshot=None):
    """Медиана каждого модельного столбца по всем сотрудникам Attrition == Left."""
    if 'Attrition' not in employees:
        raise ValueError('Для объяснения нужен столбец Attrition с отметками Left.')
    left = employees.loc[employees['Attrition'].eq('Left')]
    if left.empty:
        raise ValueError('Для объяснения нужны сотрудники с Attrition = Left.')
    preprocess, estimator = linear_components(bundle)
    if snapshot is None:
        snapshot = bundle['snapshot']
    x_left, _, _ = prediction_inputs(left, bundle, snapshot)
    features = model_features(preprocess)
    medians = np.median(preprocess.transform(x_left), axis=0)
    weights = np.asarray(estimator.coef_[0], dtype=float)
    if len(features) != len(weights) or medians.shape != weights.shape:
        raise ValueError('Число медиан, подписей и коэффициентов модели должно совпадать.')
    return Reference(features, medians, weights, len(left))


def build_additive_reference(employees, bundle, snapshot=None):
    """Средний профиль в пространстве модели для аддитивного разложения логита."""
    preprocess, estimator = linear_components(bundle)
    if snapshot is None:
        snapshot = bundle['snapshot']
    x, _, _ = prediction_inputs(employees, bundle, snapshot)
    features = model_features(preprocess)
    values = preprocess.transform(x)
    reference = values.mean(axis=0)
    weights = np.asarray(estimator.coef_[0], dtype=float)
    if len(features) != len(weights) or reference.shape != weights.shape:
        raise ValueError('Число подписей, средних и коэффициентов модели должно совпадать.')
    return AdditiveReference(features, reference, weights, len(employees))


def additive_contributions(x, bundle, reference, top_n=None):
    """Вклады beta_i * (x_i - reference_i); сумма равна разности логарифмов шансов."""
    if len(x) != 1:
        raise ValueError('Для объяснения выбери одного сотрудника.')
    preprocess, _ = linear_components(bundle)
    values = preprocess.transform(x)[0]
    contributions = reference.weights * (values - reference.reference)
    order = np.argsort(-np.abs(contributions))
    if top_n is not None:
        order = order[:top_n]
    reasons = []
    for i in order:
        feature = reference.features[i]
        reasons.append(Reason(
            feature,
            float(values[i] * feature.scale + feature.mean),
            float(reference.reference[i] * feature.scale + feature.mean),
            float(values[i] - reference.reference[i]),
            float(reference.weights[i]),
            float(contributions[i]),
        ))
    return tuple(reasons)


def rank_reasons(values, weights, medians):
    """Сравнивает направленное отклонение и вклад для признаков с совпадающими знаками."""
    delta = values - medians
    directed = delta * np.sign(weights)
    eligible = np.flatnonzero(directed > 0)
    if not len(eligible):
        return None, None
    by_delta = eligible[np.argmax(directed[eligible])]
    by_weight = eligible[np.argmax(weights[eligible] * delta[eligible])]
    return int(by_delta), int(by_weight)


def explain_input(x, bundle, reference):
    """Объясняет одну строку входа именно той модели, что рассчитывает прогноз."""
    if len(x) != 1:
        raise ValueError('Для объяснения выбери одного сотрудника.')
    values = bundle['attrition'].named_steps['preprocess'].transform(x)[0]
    indices = rank_reasons(values, reference.weights, reference.medians)
    reasons = []
    for i in indices:
        if i is None:
            reasons.append(None)
            continue
        feature = reference.features[i]
        baseline = reference.medians[i]
        delta = float(values[i] - baseline)
        coefficient = float(reference.weights[i])
        reasons.append(Reason(feature, float(values[i] * feature.scale + feature.mean),
                              float(baseline * feature.scale + feature.mean), delta, coefficient,
                              coefficient * delta))
    return tuple(reasons)


RUBLES = {'Salary', 'MarketSalary', 'MonthlyBonus', 'TotalTrainingCost', 'TotalMonthlyPay', 'PredictedDesiredSalary'}
PERCENT = {'SalaryToMarket', 'BonusToSalary', 'TrainingSuccessRate'}


def format_value(feature, value):
    if abs(value) < 1e-10:
        value = 0.0
    if feature.name in RUBLES:
        return f'{value:,.0f} ₽'.replace(',', ' ')
    if feature.name in PERCENT:
        return f'{value:.1%}'.replace('.', ',')
    return f'{value:.2f}'.rstrip('0').rstrip('.').replace('.', ',')


def reasons_table(reasons):
    """Таблица для отображения в ноутбуке и проверки расчётов."""
    rows = []
    names = ['По отклонению', 'С учётом веса']
    for name, reason in zip(names, reasons):
        if reason is None:
            rows.append({'Метод': name, 'Признак': 'Нет отклонения в сторону ухода'})
            continue
        rows.append({'Метод': name, 'Признак': reason.feature.label,
                     'У сотрудника': format_value(reason.feature, reason.employee_value),
                     'Медиана ушедших': format_value(reason.feature, reason.reference_value),
                     'Отклонение': reason.deviation, 'Вес': reason.coefficient,
                     'Отклонение × знак веса': reason.deviation * np.sign(reason.coefficient),
                     'Вклад': reason.contribution})
    return pd.DataFrame(rows)
