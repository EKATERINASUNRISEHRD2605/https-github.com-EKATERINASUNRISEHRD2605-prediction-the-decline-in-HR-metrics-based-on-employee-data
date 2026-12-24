"""Цифровой двойник сотрудника: сценарии «что если» по трём моделям."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from attrition_reasons import additive_contributions, build_additive_reference, format_value
from hr_core import DATA, RESULTS, find_surnames, prediction_inputs, score_rows

st.set_page_config(page_title="Цифровой двойник сотрудника", layout="wide")
st.title("Цифровой двойник сотрудника")
st.caption("Меняйте параметры сотрудника и смотрите, как меняются вероятность ухода, "
           "удовлетворённость и желаемая заработная плата.")


@st.cache_data
def load_employees(file_mtime):
    return pd.read_excel(DATA)


@st.cache_resource
def load_models(file_mtime):
    return joblib.load(RESULTS / "models.joblib")


@st.cache_resource
def load_reference(data_mtime, model_mtime):
    employees = load_employees(data_mtime)
    bundle = load_models(model_mtime)
    return build_additive_reference(employees, bundle)


@st.cache_data
def load_scores(data_mtime, model_mtime):
    employees = load_employees(data_mtime)
    bundle = load_models(model_mtime)
    with threadpool_limits(limits=1):
        return score_rows(employees, bundle, bundle["snapshot"])


@st.cache_data
def training_medians(data_mtime):
    employees = load_employees(data_mtime)
    return (float(employees["TotalTrainingDays"].median()),
            float(employees["TotalTrainingCost"].median()))


def make_scenario(row, employees, snapshot, salary_pct=0, bonus_pct=0,
                  to_market=False, overtime_off=False, engagement_plus=0,
                  wlb_plus=0, rating_plus=0, training_plus=0):
    """Собирает строку цифрового двойника из исходной строки и изменений."""
    scenario = row.copy()
    base = row.iloc[0]

    salary = float(base["Salary"]) * (1 + salary_pct / 100)
    if to_market and pd.notna(base["MarketSalary"]) and float(base["MarketSalary"]) > 0:
        salary = max(salary, float(base["MarketSalary"]))
    scenario["Salary"] = max(1, int(round(salary)))

    scenario["MonthlyBonus"] = max(0, int(round(float(base["MonthlyBonus"]) * (1 + bonus_pct / 100))))

    if overtime_off:
        scenario["HasOvertime"] = "No"

    for column, plus in (
        ("Engagement Score", engagement_plus),
        ("Work-Life Balance Score", wlb_plus),
        ("Current Employee Rating", rating_plus),
    ):
        if plus:
            current = int(base[column]) if pd.notna(base[column]) else 3
            scenario[column] = min(5, current + int(plus))

    if training_plus:
        count = int(base["TrainingCount"]) if pd.notna(base["TrainingCount"]) else 0
        days = float(base["TotalTrainingDays"]) if pd.notna(base["TotalTrainingDays"]) else 0.0
        cost = float(base["TotalTrainingCost"]) if pd.notna(base["TotalTrainingCost"]) else 0.0
        med_days, med_cost = training_medians(DATA.stat().st_mtime_ns)
        per_days = days / count if count > 0 else med_days
        per_cost = cost / count if count > 0 else med_cost
        scenario["TrainingCount"] = count + int(training_plus)
        scenario["TotalTrainingDays"] = days + per_days * int(training_plus)
        scenario["TotalTrainingCost"] = cost + per_cost * int(training_plus)
        scenario["LastTrainingDate"] = pd.Timestamp(snapshot)
        if pd.isna(base["TrainingSuccessRate"]):
            scenario["TrainingSuccessRate"] = float(load_employees(DATA.stat().st_mtime_ns)["TrainingSuccessRate"].median())

    return scenario


def predict(frame, bundle, *, salary_basis=None):
    with threadpool_limits(limits=1):
        return score_rows(frame, bundle, bundle["snapshot"], salary_basis=salary_basis).iloc[0]


def money(value):
    return f"{float(value):,.0f} ₽".replace(",", " ")


# --- files ---
model_path = RESULTS / "models.joblib"
if not DATA.is_file() or not model_path.is_file():
    st.error("Для запуска нужны data/HR_synthetic.xlsx и results/models.joblib. "
             "Модели создаёт команда python train.py.")
    st.stop()

data_mtime = DATA.stat().st_mtime_ns
model_mtime = model_path.stat().st_mtime_ns
employees = load_employees(data_mtime)
bundle = load_models(model_mtime)
st.sidebar.caption(f"Модель ухода: {bundle.get('attrition_name', '—')} · "
                   f"порог {bundle.get('threshold', 0.06):.2f}")
st.sidebar.caption(f"Данные: {DATA.name} · {len(employees)} строк")

# --- employee ---
query = st.sidebar.text_input("Фамилия сотрудника", placeholder="Например, Ershova",
                              help="Введите фамилию или её начало латиницей, как в таблице.")
if not query.strip():
    st.info("Введите фамилию в левой панели. Дальше можно менять параметры и смотреть сценарий.")
    st.stop()

matches = find_surnames(employees, query)
if matches.empty:
    st.info("Сотрудники с такой фамилией не найдены.")
    st.stop()

if len(matches) == 1:
    employee_id = matches["EmpID"].iloc[0]
else:
    labels = {
        row.EmpID: f"{row.LastName} {row.FirstName} · {row.Title} · ID {row.EmpID}"
        for row in matches.itertuples(index=False)
    }
    employee_id = st.sidebar.selectbox(
        "Выберите сотрудника", options=list(labels), format_func=labels.__getitem__,
        index=None, placeholder=f"Найдено: {len(labels)}", key="twin_employee_" + query.strip().casefold(),
    )
    if employee_id is None:
        st.stop()

row = matches.loc[matches["EmpID"].eq(employee_id)]
base = row.iloc[0]
base_pred = predict(row, bundle)
p0 = float(base_pred["AttritionProbability"])
salary0 = int(base_pred["DesiredSalaryPrediction"])
sat0 = int(base_pred["SatisfactionScorePrediction"])

# --- header and baseline ---
st.subheader(f"{base['LastName']} {base['FirstName']}")
st.caption(f"{base['Title']} · ID {base['EmpID']} · {base['BusinessUnit']}")
st.caption(f"Базовый прогноз по данным на {bundle['snapshot']}.")

c1, c2, c3 = st.columns(3)
c1.metric("Вероятность ухода", f"{p0:.1%}")
c2.metric("Ожидаемая зарплата", money(salary0))
c3.metric("Удовлетворённость", f"{sat0} из 5")

# --- controls and scenario ---
left, right = st.columns([1, 1.2], gap="large")

with left:
    st.markdown("### Сценарий «что если»")
    salary_pct = st.slider("Оклад, % к текущему", -20, 60, 0, 5,
                           help=f"Сейчас: {money(base['Salary'])}")
    to_market = st.checkbox("Довести оклад до рыночного",
                            help=f"Рыночный оклад: {money(base['MarketSalary'])}")
    bonus_pct = st.slider("Премия, % к текущей", -50, 100, 0, 10,
                          help=f"Сейчас: {money(base['MonthlyBonus'])}")
    overtime_off = st.checkbox("Убрать переработки",
                               help=f"Сейчас: {base['HasOvertime']}")
    engagement_plus = st.slider("Вовлечённость, + баллов", 0, 2, 0, 1,
                                help=f"Сейчас: {int(base['Engagement Score'])} из 5")
    wlb_plus = st.slider("Баланс работы и жизни, + баллов", 0, 2, 0, 1,
                         help=f"Сейчас: {int(base['Work-Life Balance Score'])} из 5")
    rating_plus = st.slider("Рейтинг сотрудника, + баллов", 0, 2, 0, 1,
                            help=f"Сейчас: {int(base['Current Employee Rating'])} из 5")
    training_plus = st.slider("Обучение, + курсов", 0, 2, 0, 1,
                              help=f"Сейчас: {int(base['TrainingCount'])} курсов")

scenario = make_scenario(
    row, employees, bundle["snapshot"], salary_pct=salary_pct, bonus_pct=bonus_pct,
    to_market=to_market, overtime_off=overtime_off, engagement_plus=engagement_plus,
    wlb_plus=wlb_plus, rating_plus=rating_plus, training_plus=training_plus,
)
scenario_pred = predict(scenario, bundle, salary_basis=base["Salary"])
p1 = float(scenario_pred["AttritionProbability"])
salary1 = int(scenario_pred["DesiredSalaryPrediction"])
sat1 = int(scenario_pred["SatisfactionScorePrediction"])

with right:
    st.markdown("### Прогноз для сценария")
    d1, d2, d3 = st.columns(3)
    d1.metric("Вероятность ухода", f"{p1:.1%}", delta=f"{(p1 - p0) * 100:+.1f} п.п.",
              delta_color="inverse")
    d2.metric("Ожидаемая зарплата", money(salary1), delta=money(salary1 - salary0).replace("₽", "₽"),
              delta_color="off")
    d3.metric("Удовлетворённость", f"{sat1} из 5", delta=f"{sat1 - sat0:+d}",
              delta_color="normal")
    st.caption("Изменения оклада в сценарии не меняют прогноз желаемой зарплаты.")
    st.caption(f"Базовый прогноз: вероятность {p0:.1%} · зарплата {money(salary0)} · "
               f"удовлетворённость {sat0} из 5.")

    all_scores = load_scores(data_mtime, model_mtime)
    percentile = float((all_scores["AttritionProbability"] <= p0).mean() * 100)
    st.caption(f"Базовый риск выше, чем у {percentile:.0f} % сотрудников.")

    with st.expander("Почему такой прогноз: аддитивные вклады"):
        try:
            reference = load_reference(data_mtime, model_mtime)
            x_attr, _, _ = prediction_inputs(scenario, bundle, bundle["snapshot"], salary_basis=base["Salary"])
            reasons = additive_contributions(x_attr, bundle, reference, top_n=8)
            rows = []
            for reason in reasons:
                rows.append({
                    "Признак": reason.feature.label,
                    "У сотрудника": format_value(reason.feature, reason.employee_value),
                    "Средний профиль": format_value(reason.feature, reason.reference_value),
                    "Вес": round(reason.coefficient, 3),
                    "Вклад": round(reason.contribution, 3),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        except ValueError as exc:
            st.info(str(exc))

# --- automatic scenarios ---
st.markdown("### Что даёт наибольший эффект")
scenario_defs = [("Оклад +10 %", {"salary_pct": 10}),
                 ("Премия +20 %", {"bonus_pct": 20})]
if pd.notna(base["MarketSalary"]) and float(base["Salary"]) < float(base["MarketSalary"]):
    scenario_defs.append(("Оклад до рынка", {"to_market": True}))
if str(base["HasOvertime"]) == "Yes":
    scenario_defs.append(("Убрать переработки", {"overtime_off": True}))
if int(base["Engagement Score"]) < 5:
    scenario_defs.append(("Вовлечённость +1", {"engagement_plus": 1}))
if int(base["Work-Life Balance Score"]) < 5:
    scenario_defs.append(("Баланс +1", {"wlb_plus": 1}))
if int(base["Current Employee Rating"]) < 5:
    scenario_defs.append(("Рейтинг +1", {"rating_plus": 1}))
if int(base["TrainingCount"]) < 4:
    scenario_defs.append(("Обучение +1 курс", {"training_plus": 1}))
scenario_defs.append(("Комплексный сценарий", {
    "salary_pct": 10, "to_market": True, "bonus_pct": 20, "overtime_off": True,
    "engagement_plus": 1, "wlb_plus": 1, "rating_plus": 1, "training_plus": 1,
}))

if scenario_defs:
    frames = [make_scenario(row, employees, bundle["snapshot"], **kwargs)
              for _, kwargs in scenario_defs]
    big = pd.concat(frames, ignore_index=True)
    with threadpool_limits(limits=1):
        probs = score_rows(big, bundle, bundle["snapshot"], salary_basis=base["Salary"])["AttritionProbability"].to_numpy()
    effects = pd.DataFrame({
        "Сценарий": [name for name, _ in scenario_defs],
        "Вероятность ухода": [f"{p:.1%}" for p in probs],
        "Изменение, п.п.": [round((p - p0) * 100, 1) for p in probs],
    }).sort_values("Изменение, п.п.")
    st.dataframe(effects, hide_index=True, use_container_width=True)
    best = effects.iloc[0]
    if best["Изменение, п.п."] < -0.5:
        st.success(f"Наибольший эффект даёт: {best['Сценарий']} "
                   f"({best['Изменение, п.п.']:+.1f} п.п.).")
    st.caption("Отрицательное изменение — снижение вероятности ухода.")

# --- risk distribution ---
with st.expander("Где сотрудник на шкале риска"):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.hist(all_scores["AttritionProbability"], bins=40, color="#7BC6DF", edgecolor="white")
    ax.axvline(p0, color="#0E5DAB", linewidth=2, label="сейчас")
    if abs(p1 - p0) > 1e-6:
        ax.axvline(p1, color="#F99D27", linewidth=2, label="сценарий")
    threshold = float(bundle.get("threshold", 0.06))
    ax.axvline(threshold, color="#6B7280", linestyle="--", linewidth=1, label=f"порог {threshold:.2f}")
    ax.set_xlabel("Вероятность ухода")
    ax.set_ylabel("Сотрудники")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
