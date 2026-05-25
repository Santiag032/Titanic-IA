import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------
# CONFIGURACIÓN
# -----------------------------------

st.set_page_config(
    page_title="Titanic IA",
    layout="centered"
)

# -----------------------------------
# CARGAR MODELO
# -----------------------------------

modelo = joblib.load("modelo_titanic.pkl")

# -----------------------------------
# CARGAR DATASET
# -----------------------------------

df = pd.read_csv("Titanic-Dataset.csv")

# -----------------------------------
# TÍTULO
# -----------------------------------

st.title("Proyecto Titanic IA")
st.subheader("Predicción de Supervivencia")
st.write("Aplicación desarrollada con Streamlit y Machine Learning")

st.divider()

# -----------------------------------
# ENTRADAS DEL USUARIO
# -----------------------------------

edad = st.slider("Edad", 1, 80, 25)

sexo = st.selectbox(
    "Sexo",
    ["Masculino", "Femenino"]
)

pclass = st.selectbox(
    "Clase",
    [1, 2, 3]
)

sibsp = st.slider(
    "Familiares a bordo",
    0,
    8,
    0
)

fare = st.slider(
    "Tarifa del boleto",
    0,
    600,
    50
)

# -----------------------------------
# PROCESAMIENTO
# -----------------------------------

sex_male = 1 if sexo == "Masculino" else 0

input_data = np.array([[
    pclass,
    edad,
    sibsp,
    0,
    fare,
    sex_male,
    0,
    1
]])

# -----------------------------------
# BOTÓN PREDICCIÓN
# -----------------------------------

if st.button("Predecir"):

    prediccion = modelo.predict(input_data)[0]
    probabilidad = modelo.predict_proba(input_data)[0][1]

    st.success("Predicción realizada correctamente")

    st.write("Probabilidad de supervivencia")

    st.progress(float(probabilidad))

    st.write(f"{probabilidad*100:.2f}%")

    if prediccion == 1:
        st.success("Alta probabilidad de sobrevivir")
    else:
        st.error("Baja probabilidad de sobrevivir")

    # -----------------------------------
    # ANÁLISIS DE DATOS
    # -----------------------------------

    st.divider()

    st.header("Análisis de Datos")

    # -----------------------------------
    # GRÁFICA 1
    # -----------------------------------

    st.subheader("Supervivencia por Sexo")

    fig1, ax1 = plt.subplots(figsize=(5,4))

    sns.countplot(
        x="Sex",
        hue="Survived",
        data=df,
        ax=ax1
    )

    st.pyplot(fig1)

    # -----------------------------------
    # GRÁFICA 2
    # -----------------------------------

    st.subheader("Distribución de Edades")

    fig2, ax2 = plt.subplots(figsize=(5,4))

    sns.histplot(
        df["Age"].dropna(),
        bins=20,
        kde=True,
        ax=ax2
    )

    st.pyplot(fig2)

    # -----------------------------------
    # HEATMAP
    # -----------------------------------

    st.subheader("Mapa de Correlación")

    fig3, ax3 = plt.subplots(figsize=(7,5))

    corr = df.select_dtypes(include=np.number).corr()

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        ax=ax3
    )

    st.pyplot(fig3)

    # -----------------------------------
    # MÉTRICAS
    # -----------------------------------

    st.divider()

    st.header("Rendimiento del Modelo")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", "82.12%")
        st.metric("Precision", "79.17%")

    with col2:
        st.metric("Recall", "77.03%")
        st.metric("F1 Score", "78.09%")

    # -----------------------------------
    # MATRIZ DE CONFUSIÓN
    # -----------------------------------

    st.divider()

    st.header("Matriz de Confusión")

    fig4, ax4 = plt.subplots(figsize=(6,5))

    sns.heatmap(
        [[90,15],
         [17,57]],
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax4
    )

    ax4.set_xlabel("Predicción")
    ax4.set_ylabel("Valor Real")

    st.pyplot(fig4)

    # -----------------------------------
    # FOOTER
    # -----------------------------------

    st.divider()

    st.caption("Proyecto desarrollado con Python, Streamlit y Machine Learning")