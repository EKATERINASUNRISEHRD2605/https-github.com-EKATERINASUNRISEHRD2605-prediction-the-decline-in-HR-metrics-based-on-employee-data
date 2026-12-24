"""Десять внешних блоков на train и каскад с вложенными OOF-прогнозами."""

from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix, fbeta_score,
                             mean_absolute_error, median_absolute_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from hr_core import (LEAKAGE, REQUESTED_OHE, RESULTS, SALARY_PREDICTION, SAT_PREDICTION, SEED, SNAPSHOT,
                     TARGETS, OrdinalLogistic, SalaryRatioRegressor, attrition_input, engineer,
                     predict_upstream, preprocessing, read_data, salary_input, score_rows, scores_1_to_5, targets)

ATTR, SAL, SAT = TARGETS
GRADE_GRID = list(ParameterGrid({'family': ['Ordinal Logistic', 'HistGradientBoosting'],
                                 'uses_salary': [False, True]}))
ATTR_GRID = ([{'family': 'Logistic L2', 'parameter': c, 'uses_predictions': cascade}
              for c, cascade in product([0.1, 1, 10], [False, True])] +
             [{'family': 'HistGradientBoosting', 'parameter': n, 'uses_predictions': cascade}
              for n, cascade in product([7, 15], [False, True])])


def pipe(estimator, predicted=()):
    return Pipeline([('preprocess', preprocessing(predicted=predicted)), ('model', estimator)])


def train_salary(x, y):
    # RidgeCV быстро подбирает alpha методом leave-one-out внутри доступного train.
    return pipe(RidgeCV(alphas=(0.1, 1, 10, 30))).fit(x, y[SAL])


def folds3(x):
    return KFold(3, shuffle=True, random_state=SEED).split(x)


def salary_oof(x, y):
    predictions = np.empty(len(x))
    for train, val in folds3(x):
        model = train_salary(x.iloc[train], y.iloc[train])
        predictions[val] = np.maximum(0, model.predict(x.iloc[val]))
    return predictions


def fit_grade(x, y, predicted_salary, config):
    if config['family'] == 'Ordinal Logistic':
        estimator = OrdinalLogistic(C=1.0)
    else:
        estimator = HistGradientBoostingRegressor(loss='absolute_error', max_iter=45,
                    max_leaf_nodes=7, min_samples_leaf=25, learning_rate=.09,
                    early_stopping=False, random_state=SEED)
    enabled = config['uses_salary']
    model = pipe(estimator, predicted=(SALARY_PREDICTION,) if enabled else ())
    return model.fit(salary_input(x, predicted_salary, enabled), y[SAT])


def grade_predictions(x_fit, y_fit, x_val, p_fit, p_val):
    predictions = []
    for config in GRADE_GRID:
        model = fit_grade(x_fit, y_fit, p_fit, config)
        predictions.append(scores_1_to_5(model.predict(salary_input(x_val, p_val, config['uses_salary']))))
    return predictions


def select_grade_local(x, y):
    errors = []
    for inner, val in folds3(x):
        x_fit, y_fit, x_val = x.iloc[inner], y.iloc[inner], x.iloc[val]
        salary = train_salary(x_fit, y_fit)
        p_val = np.maximum(0, salary.predict(x_val))
        ps = grade_predictions(x_fit, y_fit, x_val, salary_oof(x_fit, y_fit), p_val)
        errors.append([mean_absolute_error(y.iloc[val][SAT], p) for p in ps])
    return GRADE_GRID[int(np.argmin(np.mean(errors, axis=0)))]


def fit_chain(x, y, config=None, salary_model=None, p_fit=None):
    if config is None:
        config = select_grade_local(x, y)
    if salary_model is None:
        salary_model = train_salary(x, y)
    if p_fit is None:
        p_fit = salary_oof(x, y)
    return {'salary': salary_model, 'grade': fit_grade(x, y, p_fit, config),
            'grade_uses_salary': config['uses_salary'], 'grade_family': config['family']}


def upstream_oof(x, y):
    """Для каждой строки обе модели и выбор конфигурации видят только другие строки."""
    salary, satisfaction = np.empty(len(x)), np.empty(len(x), dtype=int)
    for train, val in folds3(x):
        chain = fit_chain(x.iloc[train], y.iloc[train])
        salary[val], satisfaction[val] = predict_upstream(chain, x.iloc[val])
    return salary, satisfaction


def fit_attrition(x, y, config):
    if config['family'] == 'Logistic L2':
        estimator = LogisticRegression(C=config['parameter'], max_iter=500)
    else:
        estimator = HistGradientBoostingClassifier(max_leaf_nodes=config['parameter'], max_iter=60,
                    learning_rate=.08, min_samples_leaf=25, early_stopping=False, random_state=SEED)
    extra = (SALARY_PREDICTION, SAT_PREDICTION) if config['uses_predictions'] else ()
    return pipe(estimator, predicted=extra).fit(x, y[ATTR])


def threshold_for(y, probability):
    grid = np.arange(1, 100) / 100
    scores = [fbeta_score(y, probability >= t, beta=2, zero_division=0) for t in grid]
    return float(grid[np.argmax(scores)]), pd.DataFrame({'threshold': grid, 'F2': scores})


def metric_row(task, y, prediction, threshold=None):
    if task == ATTR:
        pred = prediction >= threshold
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return dict(threshold=threshold, AP=average_precision_score(y, prediction),
                    F2=fbeta_score(y, pred, beta=2, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                    precision=precision_score(y, pred, zero_division=0), ROC_AUC=roc_auc_score(y, prediction),
                    TN=tn, FP=fp, FN=fn, TP=tp)
    if task == SAL:
        return dict(MAE_RUB=mean_absolute_error(y, prediction), MdAE_RUB=median_absolute_error(y, prediction),
                    R2=r2_score(y, prediction), bias_RUB=np.mean(prediction - y))
    return dict(MAE_points=mean_absolute_error(y, prediction),
                quadratic_kappa=cohen_kappa_score(y, prediction, labels=list(range(1, 6)), weights='quadratic'),
                recall_low_1_2=recall_score(y <= 2, prediction <= 2, zero_division=0))


def csv(table, name, out):
    pd.DataFrame(table).to_csv(out/name, index=False, encoding='utf-8-sig')


def evaluate_cv(x, y, cv):
    grade_errors = np.empty((len(cv), len(GRADE_GRID)))
    attr_scores = np.empty((len(cv), len(ATTR_GRID)))
    attr_oof = np.empty((len(x), len(ATTR_GRID)))
    salary_errors = []
    for i, (train, val) in enumerate(cv):
        print(f'Блок {i + 1}/{len(cv)}', flush=True)
        x_train, y_train, x_val, y_val = x.iloc[train], y.iloc[train], x.iloc[val], y.iloc[val]
        salary = train_salary(x_train, y_train)
        p_val = np.maximum(0, salary.predict(x_val))
        ratio = np.median(y_train[SAL] / x_train['Salary'])
        salary_errors.append([mean_absolute_error(y_val[SAL], p_val),
                              mean_absolute_error(y_val[SAL], x_val['Salary'] * ratio)])
        p_fit = salary_oof(x_train, y_train)
        grades = grade_predictions(x_train, y_train, x_val, p_fit, p_val)
        grade_errors[i] = [mean_absolute_error(y_val[SAT], p) for p in grades]
        outer_chain = fit_chain(x_train, y_train, salary_model=salary, p_fit=p_fit)
        outside_salary, outside_grade = predict_upstream(outer_chain, x_val)
        inside_salary, inside_grade = upstream_oof(x_train, y_train)
        for j, config in enumerate(ATTR_GRID):
            enabled = config['uses_predictions']
            fit_x = attrition_input(x_train, inside_salary, inside_grade, enabled)
            valid_x = attrition_input(x_val, outside_salary, outside_grade, enabled)
            p = fit_attrition(fit_x, y_train, config).predict_proba(valid_x)[:, 1]
            attr_oof[val, j] = p
            attr_scores[i, j] = average_precision_score(y_val[ATTR], p)
    return grade_errors, attr_scores, attr_oof, np.asarray(salary_errors)


def test_grade_models(x_train, y_train, x_test, y_test, salary_oof_train, salary_pred, grade_cv):
    metrics = []
    fitted = []
    winner = int(np.argmin(grade_cv.mean(axis=0)))
    prediction = None
    for i, config in enumerate(GRADE_GRID):
        model = fit_grade(x_train, y_train, salary_oof_train, config)
        p = scores_1_to_5(model.predict(salary_input(x_test, salary_pred, config['uses_salary'])))
        fitted.append(model)
        if i == winner:
            prediction = p
        name = config['family'] + (' + прогноз зарплаты' if config['uses_salary'] else ' · прямая')
        metrics.append(dict(task=SAT, model=name, selected_by_cv=i == winner, **metric_row(SAT, y_test[SAT], p)))
    baseline = np.full(len(x_test), np.median(y_train[SAT]))
    metrics.append(dict(task=SAT, model='Медиана train', selected_by_cv=False, **metric_row(SAT, y_test[SAT], baseline)))
    return fitted[winner], GRADE_GRID[winner], prediction, metrics


def test_attr_models(x_train, y_train, x_test, y_test, train_up, test_up, attr_cv, oof):
    metrics = []
    finalists = {}
    scores = attr_cv.mean(axis=0)
    winner = int(np.argmax(scores))
    for enabled in (False, True):
        best = max((i for i, c in enumerate(ATTR_GRID) if c['uses_predictions'] == enabled), key=lambda i: scores[i])
        config = ATTR_GRID[best]
        model = fit_attrition(attrition_input(x_train, *train_up, enabled), y_train, config)
        p = model.predict_proba(attrition_input(x_test, *test_up, enabled))[:, 1]
        threshold, table = threshold_for(y_train[ATTR], oof[:, best])
        label = 'каскад' if enabled else 'прямая'
        name = f'{config["family"]} · {label}'
        metrics.append(dict(task=ATTR, model=name, selected_by_cv=best == winner,
                            **metric_row(ATTR, y_test[ATTR], p, threshold)))
        finalists[enabled] = (model, p, threshold, table, name)
    mode = ATTR_GRID[winner]['uses_predictions']
    return mode, finalists, metrics


def ohe_audit(bundle, out):
    rows = []
    for task, model in zip(TARGETS, [bundle['attrition'], bundle['salary'], bundle['grade']]):
        encoder = model.named_steps['preprocess'].named_transformers_['cat']
        names = encoder.get_feature_names_out()
        for feature in REQUESTED_OHE:
            terms = [term for term in names if term.startswith(feature + '_')]
            assert terms, feature
            rows.append(dict(task=task, feature=feature, columns=' | '.join(terms)))
        assert not any(term.startswith('Satisfaction Score_') for term in names)
    csv(rows, 'one_hot_columns.csv', out)


def run_training(raw=None, out=RESULTS):
    started = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    raw = read_data() if raw is None else raw
    x, y = engineer(raw), targets(raw)
    assert not (set(TARGETS + LEAKAGE + ['State']) & set(x.columns))
    # Оценка 1 редкая, поэтому её стратифицируем отдельно от сочетаний других оценок с уходом.
    strata = (y[ATTR].astype(str) + '_' + y[SAT].astype(str)).mask(y[SAT].eq(1), 'score_1')
    train, test = train_test_split(x.index.to_numpy(), test_size=.30, random_state=SEED, stratify=strata)
    x_train, x_test, y_train, y_test = x.loc[train], x.loc[test], y.loc[train], y.loc[test]
    outer = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(x_train, y_train[ATTR]))
    with threadpool_limits(limits=1):
        grade_cv, attr_cv, attr_oof, salary_cv = evaluate_cv(x_train, y_train, outer)
        salary = train_salary(x_train, y_train)
        salary_pred = np.maximum(0, salary.predict(x_test))
        ratio = np.median(y_train[SAL] / x_train['Salary'])
        median_pred = x_test['Salary'] * ratio
        mlp = GridSearchCV(SalaryRatioRegressor(pipe(MLPRegressor(
            max_iter=350, early_stopping=True, n_iter_no_change=15, random_state=SEED))),
            {'estimator__model__hidden_layer_sizes': [(16,), (32, 16)]},
            cv=outer, scoring='neg_mean_absolute_error', n_jobs=1, error_score='raise')
        mlp.fit(x_train, y_train[SAL])
        salary_fit = salary_oof(x_train, y_train)
        grade, grade_config, grade_pred, grade_metrics = test_grade_models(
            x_train, y_train, x_test, y_test, salary_fit, salary_pred, grade_cv)
        attr_mode, attr_finalists, attr_metrics = test_attr_models(
            x_train, y_train, x_test, y_test, upstream_oof(x_train, y_train), (salary_pred, grade_pred), attr_cv, attr_oof)
        attrition, attr_pred, threshold, threshold_table, attr_label = attr_finalists[attr_mode]
        salary_metrics = [dict(task=SAL, model=n, selected_by_cv=is_primary, **metric_row(SAL, y_test[SAL], p))
                          for n, p, is_primary in [('RidgeCV', salary_pred, True), ('Медианное отношение', median_pred, False),
                                                 ('MLP · отношение зарплат', mlp.predict(x_test), False)]]
        bundle = {'salary': salary, 'grade': grade, 'grade_uses_salary': grade_config['uses_salary'],
                  'grade_family': grade_config['family'], 'attrition': attrition, 'attrition_uses_upstream': attr_mode,
                  'attrition_name': attr_label, 'threshold': threshold, 'snapshot': str(SNAPSHOT.date())}
        joblib.dump(bundle, out/'models.joblib', compress=3)
        joblib.dump({mode: choice[0] for mode, choice in attr_finalists.items()}, out/'attrition_variants.joblib', compress=3)
        ohe_audit(bundle, out)
        csv(score_rows(raw.loc[test], bundle), 'employee_predictions.csv', out)

    evidence = y_test.copy()
    for task, prediction in zip(TARGETS, [attr_pred, salary_pred, grade_pred]):
        evidence[task + '_prediction'] = prediction
    evidence['EmpID'] = raw.loc[test, 'EmpID']
    csv(evidence, 'test_predictions.csv', out)
    csv(pd.DataFrame({'EmpID': raw.loc[np.r_[train, test], 'EmpID'],
                      'split': ['train'] * len(train) + ['test'] * len(test)}), 'split.csv', out)
    csv(attr_metrics + salary_metrics + grade_metrics, 'test_metrics.csv', out)
    csv(threshold_table, 'attrition_threshold_grid.csv', out)
    rows = [dict(task=ATTR, model=c['family'], mode='каскад' if c['uses_predictions'] else 'прямая',
                 params=str(c['parameter']), metric='AP', cv_mean=attr_cv[:,i].mean(), cv_sd=attr_cv[:,i].std())
            for i,c in enumerate(ATTR_GRID)]
    rows += [dict(task=SAT, model=c['family'], mode='с прогнозом зарплаты' if c['uses_salary'] else 'прямая',
                  metric='MAE_points', cv_mean=grade_cv[:,i].mean(), cv_sd=grade_cv[:,i].std())
             for i,c in enumerate(GRADE_GRID)]
    rows += [dict(task=SAL, model=name, metric='MAE_RUB', cv_mean=salary_cv[:,i].mean(), cv_sd=salary_cv[:,i].std())
             for i,name in enumerate(['RidgeCV','Медианное отношение'])]
    rows.append(dict(task=SAL, model='MLP', mode='отношение зарплат', metric='MAE_RUB',
                     params=str(mlp.best_params_), cv_mean=-mlp.best_score_,
                     cv_sd=mlp.cv_results_['std_test_score'][mlp.best_index_]))
    csv(rows, 'cv_results.csv', out)
    print(f'Готово за {perf_counter() - started:.1f} с. Train = {len(train)}, test = {len(test)}.', flush=True)
    return bundle, train, test


if __name__ == '__main__':
    run_training()
