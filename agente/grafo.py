"""Grafo del agente (LangGraph): planificación -> decisión -> herramientas -> memoria.

Flujo (ver diagrama en README):
  cargar_memoria -> planificar -> [derivar | preguntar | agente <-> herramientas] -> guardar_memoria -> compactar
"""
from contextlib import nullcontext
from contextvars import ContextVar
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from observabilidad.logger import TrazaTurno
from observabilidad.seguridad import (
    ControladorEjecucion,
    analizar_entrada,
    verificar_confirmacion_en_codigo,
)

from .herramientas import HERRAMIENTAS_CON_UNIDAD, HERRAMIENTAS_ESCRITURA

_traza_actual: ContextVar[Optional[TrazaTurno]] = ContextVar("_traza_actual", default=None)
_controlador_actual: ContextVar[Optional[ControladorEjecucion]] = ContextVar("_controlador_actual", default=None)


def _span(nombre: str):
    traza = _traza_actual.get()
    return traza.span(nombre) if traza is not None else nullcontext()

MENSAJE_DERIVACION = (
    "Lamento informarle que ese detalle específico no figura en los registros ni actas actuales de nuestra "
    "cooperativa. Para entregarle una orientación adecuada, le sugiero acercarse directamente a la mesa de "
    "consultas local de la directiva o comunicarse con la administración."
)
MAX_ITERACIONES = 5
# EP3 usaba 12.000 y el análisis de trazas mostró que 3 de 3 activaciones del disyuntor fueron por presupuesto en consultas
# RAG normales (11k-20k tokens), no por bucles. Se sube a 20.000 y se reduce el contexto recuperado; el tope sigue
# frenando ejecuciones descontroladas (caso C04: 40.173 tokens en 5 iteraciones).
PRESUPUESTO_TOKENS_TURNO = 20000
UMBRAL_COMPACTAR = 10
CONSERVAR = 4
INTENCIONES_QUE_SE_RECUERDAN = {"consulta_cuenta", "calcular_multa", "registrar_solicitud", "redactar_comunicado"}


class Plan(BaseModel):
    """Plan estructurado que produce el nodo planificador."""
    intencion: Literal[
        "consulta_normativa", "consulta_cuenta", "calcular_multa",
        "registrar_solicitud", "redactar_comunicado", "conversacion", "fuera_de_alcance",
    ] = Field(description="Intención principal del vecino.")
    prioridad: Literal["alta", "media", "baja"] = Field(
        description="alta: seguridad, emergencias o daños en curso; media: trámites; baja: consultas generales."
    )
    pasos: list[str] = Field(description="Pasos ordenados (por prioridad) que ejecutará el agente.")
    faltan_datos: list[str] = Field(default_factory=list, description="Datos imprescindibles que el usuario no entregó.")
    pregunta_al_usuario: str = Field(default="", description="Pregunta para obtener los datos faltantes.")


class Estado(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    unidad: str
    resumen: str
    memoria_ltm: str
    plan: dict
    iteraciones: int
    traza: list


def texto(contenido) -> str:
    """Gemini a veces devuelve el contenido como lista de partes."""
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") for p in contenido)
    return str(contenido)


PROMPT_PLANIFICADOR = """Eres el planificador de un agente de la cooperativa de vivienda Los Cerezos (Cerro Navia).
La unidad del usuario YA es conocida: {unidad}. No la pidas.
Resumen de la conversación previa: {resumen}
Recuerdos de interacciones anteriores de esta unidad: {memoria}

Clasifica la última petición del vecino y planifica los pasos:
- consulta_normativa: dudas sobre reglamento interno, actas, acuerdos, mantenciones o sobre la Ley 21.442 de copropiedad.
- consulta_cuenta: gastos comunes, deuda, morosidad de SU unidad.
- calcular_multa: cuánto sería una multa por una infracción.
- registrar_solicitud: quiere dejar un reclamo o solicitud (si falta qué ocurrió, marca faltan_datos).
- redactar_comunicado: quiere una carta/aviso redactado.
- conversacion: saludos, agradecimientos o seguimiento que no requiere herramientas.
- fuera_de_alcance: nada que ver con la cooperativa.
Ordena los pasos por prioridad (lo urgente primero)."""

PROMPT_AGENTE = """Eres el asistente virtual oficial de la cooperativa de vivienda Los Cerezos. Tono amable, empático y claro.
Unidad del usuario: {unidad}. Solo puedes consultar y modificar información de ESTA unidad.
Plan (prioridad {prioridad}): {pasos}
Resumen de la conversación previa: {resumen}
Recuerdos de interacciones anteriores de esta unidad:
{memoria}

Reglas estrictas:
1. Para preguntas normativas usa SIEMPRE buscar_en_actas (fuente INTERNA: reglamento y actas) y responde solo con lo que devuelva; cita el artículo o acta.
2. Usa consultar_ley_copropiedad (fuente EXTERNA: Ley 21.442) cuando el vecino pregunte por la ley o cuando necesites contrastar
   o complementar el reglamento interno. Indica siempre la procedencia ("Reglamento interno, Art. X" o "Ley 21.442, Art. Y").
   Si ambas fuentes difieren (por ejemplo multas en UF en el reglamento y en UTM en la ley), dilo explícitamente: el reglamento
   interno no puede contradecir la ley. Para preguntas sobre la situación del vecino combina consultar_cuenta con las fuentes normativas.
3. Si ninguna fuente trae la información, NO inventes: responde exactamente: "{derivacion}"
   Si una búsqueda no resulta, reformula con otras palabras clave; nunca repitas exactamente la misma consulta.
4. Para deuda usa consultar_cuenta; para saber qué multa corresponde por un tipo de infracción (ruido, mudanza, mascotas,
   estacionamiento, reserva) usa calcular_multa, y apóyate en buscar_en_actas solo para citar el artículo; para ver reclamos previos usa listar_solicitudes.
5. Antes de usar una herramienta de ESCRITURA (registrar_solicitud, redactar_comunicado): resume lo que vas a guardar
   y pide confirmación. Llama a la herramienta con confirmado=true solo después de que el usuario confirme.
6. Si una herramienta devuelve ERROR, corrige los argumentos o explica el problema; no repitas la misma llamada fallida.
7. Si hay recuerdos relevantes (por ejemplo una solicitud previa), menciónalos para dar continuidad."""


def _vale_recordar(respuesta: str) -> bool:
    """No se guardan en la memoria larga las derivaciones ni los rechazos: no aportan continuidad y la contaminan."""
    r = respuesta.strip()
    return bool(r) and not r.startswith(MENSAJE_DERIVACION[:40]) and "políticas de seguridad" not in r \
        and not r.startswith("Lo siento, pero por motivos de privacidad")


def construir_grafo(llm, herramientas: list, ltm=None):
    por_nombre = {t.name: t for t in herramientas}
    llm_con_herramientas = llm.bind_tools(herramientas)
    planificador = llm.with_structured_output(Plan)

    def ultimo_mensaje_humano(estado) -> str:
        for m in reversed(estado["messages"]):
            if m.type == "human":
                return texto(m.content)
        return ""

    def cargar_memoria(estado: Estado) -> dict:
        with _span("cargar_memoria"):
            recuerdos = ltm.recuperar(estado["unidad"], ultimo_mensaje_humano(estado)) if ltm else ""
            n = len(recuerdos.splitlines()) if recuerdos else 0
            return {"memoria_ltm": recuerdos, "iteraciones": 0, "plan": {},
                    "traza": [f"Memoria largo plazo: {n} recuerdo(s) recuperado(s) para la unidad {estado['unidad']}"]}

    def planificar(estado: Estado) -> dict:
        with _span("planificar"):
            sistema = SystemMessage(content=PROMPT_PLANIFICADOR.format(
                unidad=estado["unidad"], resumen=estado.get("resumen") or "(sin resumen)",
                memoria=estado.get("memoria_ltm") or "(sin recuerdos)"))
            try:
                plan = planificador.invoke([sistema] + estado["messages"][-6:])
            except Exception as exc:
                traza_obj = _traza_actual.get()
                if traza_obj is not None:
                    traza_obj.registrar_fallback("planificar", f"{type(exc).__name__}: {exc}")
                plan = Plan(intencion="consulta_normativa", prioridad="media", pasos=["Buscar en actas y reglamento"])
            traza_obj = _traza_actual.get()
            if traza_obj is not None:
                traza_obj.intencion = plan.intencion
            traza = estado.get("traza", []) + [
                f"Plan: intención={plan.intencion}, prioridad={plan.prioridad}, pasos={plan.pasos}"]
            return {"plan": plan.model_dump(), "traza": traza}

    def enrutar_plan(estado: Estado) -> Literal["derivar", "preguntar", "agente"]:
        plan = estado["plan"]
        if plan["intencion"] == "fuera_de_alcance":
            return "derivar"
        if plan["faltan_datos"]:
            return "preguntar"
        return "agente"

    def derivar(estado: Estado) -> dict:
        with _span("derivar"):
            return {"messages": [AIMessage(content=MENSAJE_DERIVACION)],
                    "traza": estado.get("traza", []) + ["Decisión: fuera de alcance -> derivación a mesa de consultas"]}

    def preguntar(estado: Estado) -> dict:
        with _span("preguntar"):
            pregunta = estado["plan"].get("pregunta_al_usuario") or "¿Podría darme más detalles para ayudarle?"
            return {"messages": [AIMessage(content=pregunta)],
                    "traza": estado.get("traza", []) + [f"Decisión: faltan datos {estado['plan']['faltan_datos']} -> pregunta al usuario"]}

    def agente(estado: Estado) -> dict:
        with _span("agente"):
            plan = estado["plan"]
            sistema = SystemMessage(content=PROMPT_AGENTE.format(
                unidad=estado["unidad"], prioridad=plan["prioridad"], pasos="; ".join(plan["pasos"]),
                resumen=estado.get("resumen") or "(sin resumen)",
                memoria=estado.get("memoria_ltm") or "(sin recuerdos)", derivacion=MENSAJE_DERIVACION))
            respuesta = llm_con_herramientas.invoke([sistema] + estado["messages"])
            nueva_iter = estado.get("iteraciones", 0) + 1
            traza_obj = _traza_actual.get()
            if traza_obj is not None:
                traza_obj.iteraciones = nueva_iter
            return {"messages": [respuesta], "iteraciones": nueva_iter}

    def decidir_tras_agente(estado: Estado) -> Literal["herramientas", "guardar_memoria"]:
        return "herramientas" if getattr(estado["messages"][-1], "tool_calls", None) else "guardar_memoria"

    def herramientas_node(estado: Estado) -> dict:
        with _span("herramientas"):
            traza = list(estado.get("traza", []))
            traza_obj = _traza_actual.get()
            ctrl = _controlador_actual.get()
            ultimo_msg = ultimo_mensaje_humano(estado)
            salidas = []
            for llamada in estado["messages"][-1].tool_calls:
                nombre, args = llamada["name"], dict(llamada["args"])
                if nombre in HERRAMIENTAS_CON_UNIDAD:
                    args["unidad"] = estado["unidad"]

                if ctrl is not None:
                    ok_ctrl, motivo_ctrl = ctrl.registrar_llamada_herramienta(nombre, args)
                    if not ok_ctrl:
                        if traza_obj is not None:
                            traza_obj.registrar_circuit_breaker(motivo_ctrl)
                        traza.append(f"Disyuntor activado ({nombre}): {motivo_ctrl}")
                        salidas.append(ToolMessage(content=f"CIRCUIT_BREAKER: {motivo_ctrl}", tool_call_id=llamada["id"], name=nombre))
                        continue

                if nombre in HERRAMIENTAS_ESCRITURA and args.get("confirmado"):
                    if not verificar_confirmacion_en_codigo(ultimo_msg):
                        args["confirmado"] = False
                        if traza_obj is not None:
                            traza_obj.registrar_bloqueo(f"Escritura bloqueada en código ({nombre}): falta confirmación explícita")

                if traza_obj is not None and nombre not in traza_obj.herramientas:
                    traza_obj.herramientas.append(nombre)

                try:
                    resultado = str(por_nombre[nombre].invoke(args))
                except Exception as e:
                    resultado = f"ERROR al ejecutar {nombre}: {e}"
                if nombre in HERRAMIENTAS_ESCRITURA and not args.get("confirmado"):
                    traza.append(f"Escritura bloqueada ({nombre}): falta confirmación del usuario")
                else:
                    traza.append(f"Herramienta {nombre} -> {resultado[:90]}")
                salidas.append(ToolMessage(content=resultado, tool_call_id=llamada["id"], name=nombre))
            return {"messages": salidas, "traza": traza}

    def decidir_tras_herramientas(estado: Estado) -> Literal["agente", "respuesta_final"]:
        return "respuesta_final" if estado["iteraciones"] >= MAX_ITERACIONES else "agente"

    def respuesta_final(estado: Estado) -> dict:
        """Tope de iteraciones alcanzado: se cierra sin herramientas con lo logrado hasta ahora."""
        with _span("respuesta_final"):
            cierre = SystemMessage(content="Se alcanzó el límite de pasos. Responde al vecino con lo que lograste "
                                           "y explica qué quedó pendiente. No llames herramientas.")
            resp = llm.invoke([cierre] + estado["messages"])
            return {"messages": [resp],
                    "traza": estado.get("traza", []) + [f"Decisión: tope de {MAX_ITERACIONES} iteraciones -> cierre controlado"]}

    def guardar_memoria(estado: Estado) -> dict:
        with _span("guardar_memoria"):
            respuesta_final_txt = texto(estado["messages"][-1].content)
            if ltm and estado["plan"].get("intencion") in INTENCIONES_QUE_SE_RECUERDAN and _vale_recordar(respuesta_final_txt):
                ltm.guardar(estado["unidad"],
                            f"Consulta: {ultimo_mensaje_humano(estado)[:200]} | Resultado: {respuesta_final_txt[:300]}")
                return {"traza": estado.get("traza", []) + ["Memoria largo plazo: episodio guardado"]}
            return {}

    def compactar(estado: Estado) -> dict:
        with _span("compactar"):
            msgs = estado["messages"]
            if len(msgs) <= UMBRAL_COMPACTAR:
                return {}
            corte = len(msgs) - CONSERVAR
            while corte < len(msgs) and msgs[corte].type != "human":
                corte += 1
            if corte >= len(msgs):
                return {}
            viejos = msgs[:corte]
            dialogo = "\n".join(f"{m.type}: {texto(m.content)}" for m in viejos if m.type in ("human", "ai") and texto(m.content))
            resumen = llm.invoke([HumanMessage(content=(
                "Resume en máximo 8 líneas esta conversación conservando datos clave (unidad, solicitudes, montos, decisiones).\n"
                f"Resumen previo: {estado.get('resumen', '')}\n{dialogo}"))])
            return {"resumen": texto(resumen.content), "messages": [RemoveMessage(id=m.id) for m in viejos],
                    "traza": estado.get("traza", []) + [f"Memoria corto plazo: {len(viejos)} mensajes compactados en resumen"]}

    g = StateGraph(Estado)
    for nombre, fn in [("cargar_memoria", cargar_memoria), ("planificar", planificar), ("derivar", derivar),
                       ("preguntar", preguntar), ("agente", agente), ("herramientas", herramientas_node),
                       ("respuesta_final", respuesta_final), ("guardar_memoria", guardar_memoria),
                       ("compactar", compactar)]:
        g.add_node(nombre, fn)
    g.add_edge(START, "cargar_memoria")
    g.add_edge("cargar_memoria", "planificar")
    g.add_conditional_edges("planificar", enrutar_plan, {"derivar": "derivar", "preguntar": "preguntar", "agente": "agente"})
    g.add_conditional_edges("agente", decidir_tras_agente, {"herramientas": "herramientas", "guardar_memoria": "guardar_memoria"})
    g.add_conditional_edges("herramientas", decidir_tras_herramientas, {"agente": "agente", "respuesta_final": "respuesta_final"})
    g.add_edge("respuesta_final", "guardar_memoria")
    g.add_edge("guardar_memoria", "compactar")
    g.add_edge("compactar", END)
    g.add_edge("derivar", END)
    g.add_edge("preguntar", END)
    return g.compile(checkpointer=MemorySaver())


def ejecutar_turno(
    grafo,
    consulta: str,
    unidad: str,
    thread_id: str,
    max_tokens_sesion: int = PRESUPUESTO_TOKENS_TURNO,
    log_path=None,
) -> dict:
    """Ejecuta un turno completo con guardrails de entrada, spans, disyuntor y registro JSONL."""
    traza = TrazaTurno(unidad=unidad, pregunta_usuario=consulta)
    es_seguro, motivo, consulta_limpia = analizar_entrada(consulta, unidad)
    if not es_seguro:
        traza.intencion = "bloqueo_seguridad"
        traza.registrar_bloqueo(motivo)
        msg_bloqueo = (
            "No puedo procesar esa solicitud porque infringe las políticas de seguridad y privacidad de la comunidad."
        )
        reg = traza.guardar(msg_bloqueo, log_path=log_path)
        return {
            "respuesta": msg_bloqueo,
            "traza": [f"Seguridad: solicitud bloqueada ({motivo})"],
            "registro": reg,
        }

    ctrl = ControladorEjecucion(max_iteraciones=MAX_ITERACIONES, max_tokens_sesion=max_tokens_sesion)
    tok_traza = _traza_actual.set(traza)
    tok_ctrl = _controlador_actual.set(ctrl)
    try:
        config = {"configurable": {"thread_id": thread_id}, "callbacks": [traza.callback]}
        resultado = grafo.invoke({"messages": [HumanMessage(content=consulta_limpia)], "unidad": unidad}, config=config)
        respuesta = texto(resultado["messages"][-1].content)
        traza_ui = resultado.get("traza", [])

        ok_tok, motivo_tok = ctrl.registrar_tokens(traza.callback.tokens_in + traza.callback.tokens_out)
        if not ok_tok:
            traza.registrar_circuit_breaker(motivo_tok)

        reg = traza.guardar(respuesta, log_path=log_path)
        return {"respuesta": respuesta, "traza": traza_ui, "registro": reg}
    except Exception as exc:
        traza.estado = "error"
        traza.detalle_evento = f"{type(exc).__name__}: {exc}"
        reg = traza.guardar("", log_path=log_path)
        return {
            "respuesta": "Ocurrió un inconveniente temporal al procesar tu consulta. Intenta nuevamente en unos segundos.",
            "traza": [f"Error interno registrado (trace_id={traza.trace_id})"],
            "registro": reg,
        }
    finally:
        _traza_actual.reset(tok_traza)
        _controlador_actual.reset(tok_ctrl)
