import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Monitor de Saúde Digital", layout="wide")

st.title("🩺 Monitor de Saúde Digital")
st.write("Dashboard interativo para acompanhar sono, batimentos e calorias.")

# ----------------------------
# 1. Simulação de dados
# ----------------------------
dias = pd.date_range(start="2025-08-01", periods=7, freq="D")
np.random.seed(42)

dados = pd.DataFrame({
    "dia": dias,
    "horas_sono": np.random.normal(7, 1, size=7).round(1),
    "batimentos_medios": np.random.randint(60, 100, size=7),
    "calorias": np.random.randint(1800, 2800, size=7)
})

# ----------------------------
# 2. Gráficos
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    fig_sono = px.bar(dados, x="dia", y="horas_sono", title="Horas de Sono por Dia")
    st.plotly_chart(fig_sono, use_container_width=True)

with col2:
    fig_bpm = px.line(dados, x="dia", y="batimentos_medios", title="Batimentos Médios")
    st.plotly_chart(fig_bpm, use_container_width=True)

fig_cal = px.area(dados, x="dia", y="calorias", title="Calorias Gastas")
st.plotly_chart(fig_cal, use_container_width=True)

# ----------------------------
# 3. Machine Learning simples
# ----------------------------
st.subheader("🤖 Previsão de Calorias")
st.write("Estimativa baseada em tempo de treino (min) e batimentos médios.")

# Dados fictícios para treinar
train_data = pd.DataFrame({
    "tempo_min": [30, 45, 60, 20, 50],
    "batimentos_medios": [120, 135, 150, 110, 140],
    "calorias": [200, 320, 450, 150, 380]
})

X = train_data[["tempo_min", "batimentos_medios"]]
y = train_data["calorias"]

modelo = LinearRegression()
modelo.fit(X, y)

# Entrada do usuário
tempo = st.slider("Tempo de treino (min)", 10, 120, 40)
bpm = st.slider("Batimentos médios", 100, 180, 130)

pred = modelo.predict([[tempo, bpm]])[0]
st.success(f"🔥 Previsão de calorias gastas: **{pred:.0f} kcal**")

# ----------------------------
# 4. Exportação
# ----------------------------
st.download_button(
    label="📥 Baixar dados em CSV",
    data=dados.to_csv(index=False),
    file_name="monitor_saude.csv",
    mime="text/csv"
)
