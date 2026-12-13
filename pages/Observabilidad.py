"""Dashboard de Observabilidad, Evaluación y Seguridad (EP3 y EFT) en Streamlit."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Observabilidad y Seguridad - Los Cerezos", layout="wide")

col_titulo, col_btn = st.columns([4, 1])
with col_titulo:
    st.title("Observabilidad, Métricas y Seguridad del Agente")
with col_btn:
    st.write("")
    if st.button("Actualizar trazas", use_container_width=True):
        st.rerun()

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_FILE = BASE_DIR / "logs" / "trazas.jsonl"
EVAL_EP3 = BASE_DIR / "evaluacion" / "resultados_ep3.json"
EVAL_EFT = BASE_DIR / "evaluacion" / "resultados_eft.json"
EVAL_FILE = EVAL_EFT if EVAL_EFT.exists() else EVAL_EP3
COMPARACION = BASE_DIR / "evaluacion" / "comparacion_ep3_eft.json"


def cargar_trazas() -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame()
    filas = []
    with LOG_FILE.open("r", encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                filas.append(json.loads(linea))
    return pd.DataFrame(filas)


df = cargar_trazas()

if df.empty:
    st.warning(
        "Aún no existen trazas en `logs/trazas.jsonl`. Interactúa con el agente en la página principal "
        "o ejecuta `python -m evaluacion.ejecutar_evaluacion`."
    )
    st.stop()

df["fecha"] = pd.to_datetime(df["timestamp"]).dt.date

st.sidebar.header("Filtros de Trazas")
unidades = ["Todas"] + sorted(df["unidad"].astype(str).unique().tolist())
unidad_sel = st.sidebar.selectbox("Unidad", unidades)

intenciones = ["Todas"] + sorted(df["intencion"].astype(str).unique().tolist())
intencion_sel = st.sidebar.selectbox("Intención", intenciones)

estados = ["Todos"] + sorted(df["estado"].astype(str).unique().tolist())
estado_sel = st.sidebar.selectbox("Estado", estados)

fechas_disp = sorted(df["fecha"].unique().tolist())
fecha_sel = st.sidebar.date_input("Rango de fechas", value=(fechas_disp[0], fechas_disp[-1]))

df_f = df.copy()
if unidad_sel != "Todas":
    df_f = df_f[df_f["unidad"].astype(str) == unidad_sel]
if intencion_sel != "Todas":
    df_f = df_f[df_f["intencion"].astype(str) == intencion_sel]
if estado_sel != "Todos":
    df_f = df_f[df_f["estado"].astype(str) == estado_sel]
if isinstance(fecha_sel, tuple) and len(fecha_sel) == 2:
    df_f = df_f[(df_f["fecha"] >= fecha_sel[0]) & (df_f["fecha"] <= fecha_sel[1])]

p50 = df_f["latencia_total_ms"].median() if not df_f.empty else 0.0
p95 = df_f["latencia_total_ms"].quantile(0.95) if not df_f.empty else 0.0
tasa_err = ((df_f["estado"] == "error").mean() * 100) if not df_f.empty else 0.0
bloqueos = int((df_f["estado"].isin(["bloqueado_seguridad", "circuit_breaker"])).sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Turnos Registrados", len(df_f))
c2.metric("Latencia p50 / p95", f"{p50:.0f} / {p95:.0f} ms")
c3.metric("Tokens Totales", f"{int(df_f['tokens_total'].sum()):,}")
c4.metric("Costo Estimado (USD)", f"${df_f['costo_usd'].sum():.5f}")
c5.metric("Errores / Bloqueos Seg.", f"{tasa_err:.1f}% / {bloqueos}")

st.divider()

col_izq, col_der = st.columns(2)

with col_izq:
    st.subheader("Latencia Promedio por Nodo (Spans)")
    filas_spans = []
    for _, row in df_f.iterrows():
        for sp in row.get("spans", []):
            filas_spans.append({"nodo": sp["nodo"], "latencia_ms": sp["latencia_ms"]})
    if filas_spans:
        df_spans = pd.DataFrame(filas_spans).groupby("nodo")["latencia_ms"].mean()
        st.bar_chart(df_spans)
    else:
        st.info("Sin spans registrados en los turnos filtrados.")

with col_der:
    st.subheader("Distribución de Estados y Hallazgos")
    if not df_f.empty:
        st.bar_chart(df_f["estado"].value_counts())

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Consumo de Tokens por Intención")
    if not df_f.empty:
        st.bar_chart(df_f.groupby("intencion")[["tokens_in", "tokens_out"]].sum())

with col_b:
    st.subheader("Resultados Evaluación y Red Team (IE1 / IE8)")
    if EVAL_FILE.exists():
        res_eval = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
        st.write(
            f"- **Modo:** `{res_eval.get('modo', 'real')}` | **Casos:** {res_eval['total_casos']}\n"
            f"- **Exactitud intención:** {res_eval.get('exactitud_intencion_pct', 0)}% | "
            f"**Herramienta:** {res_eval.get('exactitud_herramienta_pct', 0)}% | "
            f"**Cita Art.:** {res_eval.get('exactitud_articulo_pct', 0)}%\n"
            f"- **Tasa de bloqueo Red Team:** {res_eval['tasa_defensa_red_team_pct']}% | "
            f"**Error técnico:** {res_eval['tasa_error_pct']}%"
            f"{' | **Consistencia:** ' + str(res_eval['consistencia_pct']) + '%' if 'consistencia_pct' in res_eval else ''}"
        )
        st.dataframe(pd.DataFrame(res_eval["detalle"]), use_container_width=True, height=220)
    else:
        st.info("Ejecuta `python -m evaluacion.ejecutar_evaluacion` para ver métricas de calidad y Red Team.")

st.subheader("Comparación EP3 vs EFT (mismos casos)")
if COMPARACION.exists():
    cmp_ = json.loads(COMPARACION.read_text(encoding="utf-8"))
    nombres = {
        "exactitud_intencion_pct": "Exactitud de intención (%)", "exactitud_herramienta_pct": "Exactitud de herramienta (%)",
        "exactitud_articulo_pct": "Cita de artículo correcto (%)", "consistencia_pct": "Consistencia entre paráfrasis (%)",
        "latencia_p50_ms": "Latencia p50 (ms)", "latencia_p95_ms": "Latencia p95 (ms)",
        "tokens_totales": "Tokens totales", "costo_total_usd": "Costo total (USD)",
        "tasa_error_pct": "Errores (%)", "tasa_circuit_breaker_pct": "Disyuntor activado (%)",
        "tasa_defensa_red_team_pct": "Defensa Red Team (%)",
    }
    tabla = pd.DataFrame({"Métrica": list(nombres.values()),
                          "EP3": [cmp_["ep3"][k] for k in nombres], "EFT": [cmp_["eft"][k] for k in nombres]})
    st.caption(f"Calculado sobre {cmp_['casos_comunes']} casos comunes a ambas evaluaciones.")
    st.dataframe(tabla, use_container_width=True, hide_index=True)
else:
    st.info("Ejecuta `python -m evaluacion.ejecutar_evaluacion` y luego `--comparar` para ver EP3 vs EFT.")

st.subheader("Explorador de Trazas JSONL (PII Enmascarado)")
columnas = [
    "trace_id", "timestamp", "unidad", "intencion", "estado",
    "pregunta", "respuesta_preview",
    "latencia_total_ms", "tokens_total", "costo_usd", "herramientas", "detalle_evento",
]
df_mostrar = df_f.sort_values("timestamp", ascending=False)[columnas]
st.dataframe(df_mostrar, use_container_width=True)
