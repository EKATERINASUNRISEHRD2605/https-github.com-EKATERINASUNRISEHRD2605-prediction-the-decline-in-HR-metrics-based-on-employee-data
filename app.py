"""Локальный прогноз по фамилии. Запуск python -m streamlit run app.py."""

import joblib
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from attrition_reasons import additive_contributions, build_additive_reference, format_value
from hr_core import DATA, RESULTS, find_surnames, prediction_inputs, score_rows

st.set_page_config(page_title='Прогноз по сотруднику', layout='centered')
st.title('Прогноз по сотруднику')


@st.cache_data
def load_employees(file_mtime):
    return pd.read_excel(DATA)


@st.cache_resource
def load_models(file_mtime):
    return joblib.load(RESULTS / 'models.joblib')


@st.cache_resource
def load_reference(data_mtime, model_mtime):
    return build_additive_reference(load_employees(data_mtime), load_models(model_mtime))


model_path = RESULTS / 'models.joblib'
if not DATA.is_file() or not model_path.is_file():
    st.error('Для запуска нужен Excel из папки data и обученные модели. Модели создаёт python train.py.')
    st.stop()

data_mtime = DATA.stat().st_mtime_ns
employees = load_employees(data_mtime)
query = st.text_input('Фамилия сотрудника', placeholder='Например, Ivanov',
                      help='Введи фамилию или её начало латиницей, как в таблице.')
if not query.strip():
    st.stop()

matches = find_surnames(employees, query)
if matches.empty:
    st.info('Сотрудники с такой фамилией не найдены.')
    st.stop()

if len(matches) == 1:
    employee_id = matches['EmpID'].iloc[0]
else:
    labels = {
        row.EmpID: f'{row.LastName} {row.FirstName} · {row.Title} · ID {row.EmpID}'
        for row in matches.itertuples(index=False)
    }
    employee_id = st.selectbox('Выбери сотрудника', options=list(labels), format_func=labels.__getitem__,
                               index=None, placeholder=f'Найдено сотрудников: {len(labels)}',
                               key='employee_' + query.strip().casefold())
    if employee_id is None:
        st.stop()

row = matches.loc[matches['EmpID'].eq(employee_id)]
model_mtime = model_path.stat().st_mtime_ns
bundle = load_models(model_mtime)
with threadpool_limits(limits=1):
    result = score_rows(row, bundle, bundle['snapshot']).iloc[0]

st.subheader(f'{result.LastName} {result.FirstName}')
st.caption(f'{result.Title} · ID {result.EmpID}')
columns = st.columns(3)
columns[0].metric('Вероятность ухода', f'{result.AttritionProbability:.1%}')
columns[1].metric('Ожидаемая зарплата', f'{result.DesiredSalaryPrediction:,.0f} ₽'.replace(',', ' '))
columns[2].metric('Удовлетворённость условиями труда', f'{result.SatisfactionScorePrediction} из 5')

st.subheader('Вклад признаков в лог-шансы ухода')
try:
    with threadpool_limits(limits=1):
        reference = load_reference(data_mtime, model_mtime)
        x_attr, _, _ = prediction_inputs(row, bundle, bundle['snapshot'])
        reasons = additive_contributions(x_attr, bundle, reference, top_n=8)
except ValueError as exc:
    st.info(str(exc))
    st.stop()

st.caption(f'Аддитивное разложение относительно среднего профиля {reference.employee_count} сотрудников. '
           'Сумма вкладов равна разности логарифмов шансов ухода.')
rows = []
for reason in reasons:
    rows.append({
        'Признак': reason.feature.label,
        'У сотрудника': format_value(reason.feature, reason.employee_value),
        'Средний профиль': format_value(reason.feature, reason.reference_value),
        'Вес': round(reason.coefficient, 3),
        'Вклад': round(reason.contribution, 3),
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with st.expander('Как рассчитаны вклады'):
    st.write('Для логистической модели вклад признака — это β_i × (x_i − среднее_i) в пространстве после '
             'предобработки. Сумма вкладов равна разности логарифмов шансов относительно среднего сотрудника; '
             'свободный член при сравнении сокращается. Числа стандартизованы, категории представлены индикаторами. '
             'Это точное аддитивное разложение линейной модели, а не SHAP.')
