import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb — анализ прогнозов", layout="wide")
st.title("Анализ прогнозов цены Airbnb")
st.write("Загрузите два CSV со столбцом prediction для сравнения выборок.")

baseline_file = st.file_uploader("Базовая выборка", type="csv", key="baseline")
new_file = st.file_uploader("Новая выборка", type="csv", key="new")


def read_predictions(file):
    frame = pd.read_csv(file)
    if "prediction" not in frame:
        raise ValueError("В CSV нужен столбец prediction")
    values = pd.to_numeric(frame["prediction"], errors="coerce")
    values = values[np.isfinite(values)]
    if values.empty:
        raise ValueError("В столбце prediction нет числовых значений")
    return values


if baseline_file is not None and new_file is not None:
    try:
        baseline = read_predictions(baseline_file)
        new = read_predictions(new_file)
    except (ValueError, pd.errors.ParserError) as error:
        st.error(str(error))
        st.stop()

    left, right = st.columns(2)
    left.metric("Объектов в базовой выборке", len(baseline))
    right.metric("Объектов в новой выборке", len(new))

    stats = pd.DataFrame({
        "Базовая": baseline.describe(),
        "Новая": new.describe(),
    })
    st.subheader("Статистики прогнозов")
    st.dataframe(stats.round(2))

    bins = np.histogram_bin_edges(pd.concat([baseline, new]), bins=20)
    distribution = pd.DataFrame({
        "Базовая": np.histogram(baseline, bins=bins)[0] / len(baseline),
        "Новая": np.histogram(new, bins=bins)[0] / len(new),
    }, index=[round(x, 2) for x in bins[:-1]])
    st.subheader("Распределение прогнозов")
    st.bar_chart(distribution, stack=False, x_label="Цена", y_label="Доля объектов")

    quantiles = np.linspace(0, 1, 21)
    comparison = pd.DataFrame({
        "Базовая": baseline.quantile(quantiles).to_numpy(),
        "Новая": new.quantile(quantiles).to_numpy(),
    }, index=quantiles)
    st.subheader("Сравнение квантилей")
    st.line_chart(comparison, x_label="Квантиль", y_label="Цена")
