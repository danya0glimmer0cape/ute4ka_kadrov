import streamlit as st
import pandas as pd
import joblib
import shap
from streamlit_shap import st_shap


# --- Словари для перевода ---
COLUMN_MAP_TO_RU = {
    "employee_id": "ID сотрудника",
    "department": "Отдел",
    "num_projects": "Кол-во проектов",
    "avg_project_duration": "Средняя длительность проекта",
    "sick_days_last_year": "Больничные дни за год",
    "num_events_participated": "Участие в мероприятиях",
    "tenure_years": "Стаж (лет)",
    "risk_prob": "Вероятность увольнения",
    "high_risk": "Высокий риск"
}

# обратный словарь для возврата к английским колонкам
COLUMN_MAP_TO_EN = {v: k for k, v in COLUMN_MAP_TO_RU.items()}


def load_model_and_explainer():
    model = joblib.load("rf_model.pkl")
    explainer = joblib.load("shap_explainer.pkl")
    return model, explainer


def preprocess(df, model):
    # переименовать русские колонки обратно
    df = df.rename(columns=COLUMN_MAP_TO_EN)

    df_proc = pd.get_dummies(df, columns=["department"], drop_first=True)
    feature_names = model.feature_names_in_

    for feat in feature_names:
        if feat not in df_proc.columns:
            df_proc[feat] = 0

    df_proc = df_proc[feature_names]
    return df_proc


def main():
    st.title("Система прогнозирования риска текучести кадров")

    # --- Генерация тестовых данных ---
    if st.button("Сгенерировать тестовые анонимные данные"):
        import generate_data
        df_gen = generate_data.generate_synthetic_data(n=200)

        # русские заголовки
        df_gen = df_gen.rename(columns=COLUMN_MAP_TO_RU)

        st.write("Сгенерированные анонимные данные:")
        st.dataframe(df_gen)

        csv = df_gen.to_csv(index=False).encode("utf-8")
        st.download_button("Скачать CSV-файл", data=csv,
                           file_name="synthetic_data.csv", mime="text/csv")

    # --- Загрузка файла ---
    uploaded_file = st.file_uploader(
        "Загрузите CSV-файл с данными сотрудников", type="csv"
    )

    if not uploaded_file:
        st.info("Загрузите CSV-файл либо сгенерируйте тестовые данные.")
        return

    df = pd.read_csv(uploaded_file)

    # привести к русским колонкам, если файл английский
    df = df.rename(columns=COLUMN_MAP_TO_RU)

    st.write("Пример загруженных данных:", df.head())

    # --- Модель ---
    model, explainer = load_model_and_explainer()
    df_proc = preprocess(df, model)

    # --- Предсказания ---
    proba = model.predict_proba(df_proc)[:, 1]

    df["Вероятность увольнения"] = proba

    threshold = st.slider(
        "Порог высокого риска",
        0.0, 1.0, 0.6, 0.05
    )
    df["Высокий риск"] = df["Вероятность увольнения"] >= threshold

    # --- Таблица рисков ---
    st.subheader("Риск увольнения по сотрудникам")
    st.dataframe(df[["ID сотрудника", "Отдел", "Вероятность увольнения", "Высокий риск"]])

    # --- Агрегация ---
    report = df.groupby("Отдел").agg(
        Количество_сотрудников=("ID сотрудника", "count"),
        Высокий_риск_шт=("Высокий риск", "sum"),
    ).reset_index()

    report["Процент высокого риска"] = \
        report["Высокий_риск_шт"] / report["Количество_сотрудников"] * 100

    # --- Карточки ---
    st.subheader("Сводные сигналы для руководителя")

    st.markdown("""
    <style>
    .risk-card {
        padding: 16px;
        border-radius: 10px;
        background-color: #1e1e1e;
        border: 1px solid #444;
        margin-bottom: 12px;
        width: 100%;
    }
    .risk-title {
        font-size: 20px;
        font-weight: 600;
        color: white;
    }
    .risk-value {
        font-size: 28px;
        font-weight: 700;
        margin-top: 6px;
        color: #dddddd;
    }
    </style>
    """, unsafe_allow_html=True)

    for _, row in report.iterrows():
        dept = row["Отдел"]
        high = int(row["Высокий_риск_шт"])
        if high > 0:
            st.markdown(
                f"""
                <div class="risk-card">
                    <div class="risk-title">Отдел {dept}</div>
                    <div class="risk-value">{high} с высоким риском</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # --- Таблица и график ---
    st.subheader("Уровень риска по отделам")
    st.dataframe(report)

    st.bar_chart(report.set_index("Отдел")["Процент высокого риска"])


if __name__ == "__main__":
    main()
