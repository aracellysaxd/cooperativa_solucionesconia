"""Interfaz Streamlit del agente de la cooperativa Los Cerezos."""
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

from agente.fabrica import crear_agente
from agente.grafo import ejecutar_turno
from agente.servicios import _cargar_unidades

st.set_page_config(page_title="Asistente Los Cerezos", page_icon=None, layout="centered")
st.title("Comunidad Solidaria Los Cerezos")
st.caption("Agente virtual: consulta actas y reglamento, revisa su cuenta, calcula multas y registra solicitudes.")

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    st.error("Falta GOOGLE_API_KEY. Crea un archivo .env con: GOOGLE_API_KEY=tu_clave (ver README).")
    st.stop()


@st.cache_resource
def inicializar_agente():
    grafo, info = crear_agente()
    return grafo, info


grafo, info_agente = inicializar_agente()


with st.sidebar:
    st.header("Identificación")
    unidad = st.selectbox("Su unidad", sorted(_cargar_unidades().keys()))
    if "sesion" not in st.session_state:
        st.session_state.sesion = uuid.uuid4().hex[:8]
        st.session_state.mensajes = []
    if st.button("Nueva conversación"):
        st.session_state.sesion = uuid.uuid4().hex[:8]
        st.session_state.mensajes = []
        st.rerun()
    st.caption(f"Sesión: {st.session_state.sesion} (memoria de corto plazo). "
               "Sus solicitudes pasadas se recuerdan entre sesiones (largo plazo).")
    ver_traza = st.toggle("Mostrar razonamiento del agente", value=True)
    ind = info_agente["indice"]
    st.caption(f"Base de conocimiento: {ind['fragmentos_unicos']} fragmentos "
               f"({ind['por_origen'].get('interna', 0)} internos, {ind['por_origen'].get('externa', 0)} externos).")

for m in st.session_state.mensajes:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("traza") and ver_traza:
            with st.expander("Razonamiento del agente"):
                st.markdown("\n".join(f"- {t}" for t in m["traza"]))

if consulta := st.chat_input("¿Qué le gustaría consultar o solicitar?"):
    st.session_state.mensajes.append({"role": "user", "content": consulta})
    with st.chat_message("user"):
        st.markdown(consulta)
    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            res = ejecutar_turno(
                grafo,
                consulta=consulta,
                unidad=unidad,
                thread_id=f"{unidad}-{st.session_state.sesion}",
            )
            respuesta = res["respuesta"]
            traza = res["traza"]
        st.markdown(respuesta)
        if traza and ver_traza:
            with st.expander("Razonamiento del agente"):
                st.markdown("\n".join(f"- {t}" for t in traza))
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta, "traza": traza})
