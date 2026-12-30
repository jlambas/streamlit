"""App académica: calibración, sesgos y límites de un modelo de impago."""
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import riesgo as r

DIR = Path(os.environ.get("RESULTADOS", Path(__file__).parent / "resultados"))
COLORES = {r.LOGISTICA: "#257de0", r.ARBOLES: "#f47230"}
EJES = dict(gridColor="#e7e7e7", domainColor="#c2c2c2", labelColor="#666666", titleColor="#666666")

st.set_page_config(page_title="Probabilidad de impago", layout="centered")
st.title("¿Se puede confiar en una probabilidad de impago?")
st.warning("Ejercicio académico. No sirve para decidir créditos reales.")

if not (DIR / "resumen.json").exists():
    st.error("Faltan los resultados. Ejecuta primero `python entrenar.py`.")
    st.stop()

resumen = json.loads((DIR / "resumen.json").read_text())
pred = pd.read_csv(DIR / "predicciones.csv")
y = pred[r.OBJETIVO]

nombre = st.segmented_control("Modelo", list(COLORES), default=r.LOGISTICA, required=True)
p, color = pred[nombre], COLORES[nombre]
m = resumen["modelos"][nombre]


def pct(x, d=1):
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


cols = st.columns(3)
cols[0].metric("AUC", num(m["AUC"]["valor"]), help="Capacidad de ordenar: 0,5 es azar y 1 es perfecto.")
cols[1].metric("Brier", num(m["Brier"]["valor"]),
               help=f"Error de la probabilidad; menor es mejor. Usar la tasa media da {num(resumen['brier_referencia'])}.")
cols[2].metric("Error de calibración", pct(m["ECE"]["valor"]),
               help="Distancia media entre lo previsto y lo observado, en puntos porcentuales.")

calib, sesgos, limites = st.tabs(["Calibración", "Sesgos", "Limitaciones"])

with calib:
    st.markdown("Cada punto es un 10 % de los clientes de prueba. Sobre la diagonal, "
                "el impago observado coincide con el previsto; por encima, el modelo se queda corto.")
    t = r.tabla_calibracion(y, p)
    tope = min(1.0, float(t[["previsto", "observado"]].max().max()) + 0.05)
    escala = alt.Scale(domain=[0, tope])
    diagonal = alt.Chart(pd.DataFrame({"a": [0, tope]})).mark_line(
        color="#c2c2c2", strokeWidth=1).encode(x="a:Q", y="a:Q")
    base = alt.Chart(t).encode(
        x=alt.X("previsto:Q", title="Probabilidad prevista", scale=escala, axis=alt.Axis(format=".0%")),
        y=alt.Y("observado:Q", title="Impago observado", scale=escala, axis=alt.Axis(format=".0%")),
        tooltip=[alt.Tooltip("previsto:Q", title="Previsto", format=".1%"),
                 alt.Tooltip("observado:Q", title="Observado", format=".1%"),
                 alt.Tooltip("n:Q", title="Clientes")])
    st.altair_chart((diagonal + base.mark_line(color=color, strokeWidth=2)
                     + base.mark_circle(color=color, size=90, opacity=1, stroke="#ffffff", strokeWidth=2))
                    .properties(height=380).configure_axis(**EJES), theme=None)
    with st.expander("Ver los datos"):
        st.dataframe(t.assign(previsto=t.previsto.map(pct), observado=t.observado.map(pct)), hide_index=True)

with sesgos:
    st.markdown("El modelo no recibe el sexo ni la edad, pero sus errores pueden repartirse de forma desigual.")
    a, b = st.columns(2)
    variable = a.segmented_control("Comparar por", ["Sexo", "Edad"], default="Sexo", required=True)
    umbral = b.slider("Rechazar si la probabilidad llega a", 5, 60, 25, 5, format="%d %%") / 100
    g = r.tabla_grupos(y, p, pred[variable], umbral)
    medida = st.selectbox("Medida", ["Buenos pagadores rechazados", "Impagos no detectados", "Tasa de rechazo"])
    barras = alt.Chart(g).encode(
        y=alt.Y("Grupo:N", title=None),
        x=alt.X(f"{medida}:Q", title=medida, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        tooltip=["Grupo:N", alt.Tooltip(f"{medida}:Q", format=".1%"), "Clientes:Q"])
    st.altair_chart((barras.mark_bar(color=color, height=20, cornerRadiusEnd=4)
                     + barras.mark_text(align="left", dx=6, color="#191919").encode(
                         text=alt.Text(f"{medida}:Q", format=".1%")))
                    .properties(height=50 * len(g) + 40).configure_axis(**EJES), theme=None)
    ver = g.copy()
    for c in ver.columns.drop(["Grupo", "Clientes", "AUC"]):
        ver[c] = ver[c].map(pct)
    ver["AUC"] = ver["AUC"].map(num)
    st.dataframe(ver, hide_index=True)
    st.caption("Observado mín. y máx. forman un intervalo del 95 % para el impago real de cada grupo.")

with limites:
    st.markdown("""
- **Lugar y época:** son clientes de tarjeta de Taiwán en 2005. Nada garantiza que valga para otro país o año.
- **Selección:** solo aparecen personas que ya tenían tarjeta. No sabemos qué habría pasado con las rechazadas.
- **Plazo:** se predice el impago del mes siguiente, no durante la vida de un préstamo.
- **Validación:** la prueba es una parte al azar de los mismos datos, no un periodo posterior.
- **Equidad:** quitar el sexo y la edad no elimina los sesgos, porque otras variables pueden reflejarlos.
- **Causalidad:** el modelo encuentra asociaciones; no explica por qué alguien impaga.
""")
