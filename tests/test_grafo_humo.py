"""Prueba de humo del grafo completo con un LLM guionizado (sin API): valida orquestación, herramienta externa,
trazas JSONL, disyuntor y memoria. NO mide calidad de lenguaje; eso lo hace evaluacion/ejecutar_evaluacion.py."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agente.fabrica import crear_agente
from agente.grafo import Plan, ejecutar_turno
from tests.test_indexacion_memoria import EmbeddingFalso

BASE = Path(__file__).resolve().parent.parent


class LLMGuionizado:
    def __init__(self, guion):
        self.guion = list(guion)

    def bind_tools(self, _):
        return RunnableLambda(lambda _msgs: self.guion.pop(0))

    def with_structured_output(self, _):
        return RunnableLambda(lambda _msgs: Plan(intencion="consulta_normativa", prioridad="baja", pasos=["consultar ley"]))

    def invoke(self, _msgs):
        return AIMessage(content="cierre")


def _agente(guion):
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(BASE / "data", tmp / "data")
    grafo, info = crear_agente(tmp, llm=LLMGuionizado(guion), embeddings=EmbeddingFalso())
    return grafo, tmp


def test_flujo_con_fuente_externa():
    llamada = AIMessage(content="", tool_calls=[{"name": "consultar_ley_copropiedad", "args": {"consulta": "plazo de pago"}, "id": "t1"}])
    final = AIMessage(content="Según la Ley 21.442, Art. 7, el plazo es de 10 días.")
    grafo, tmp = _agente([llamada, final])
    try:
        log = tmp / "trazas.jsonl"
        res = ejecutar_turno(grafo, "¿Plazo legal para pagar gastos comunes?", "A-101", "t-1", log_path=log)
        reg = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        assert "consultar_ley_copropiedad" in reg["herramientas"] and reg["estado"] == "ok"
        assert [s["nodo"] for s in reg["spans"]][:4] == ["cargar_memoria", "planificar", "agente", "herramientas"]
        assert "Ley 21.442" in res["respuesta"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_disyuntor_corta_llamada_identica_repetida():
    mismo = lambda i: AIMessage(content="", tool_calls=[{"name": "buscar_en_actas", "args": {"consulta": "multa"}, "id": f"t{i}"}])
    grafo, tmp = _agente([mismo(1), mismo(2), AIMessage(content="fin")])
    try:
        log = tmp / "trazas.jsonl"
        ejecutar_turno(grafo, "¿multa por mudanza?", "A-101", "t-2", log_path=log)
        reg = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        assert reg["estado"] == "circuit_breaker" and "Bucle detectado" in reg["detalle_evento"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_derivacion_no_se_guarda_en_memoria():
    from agente.grafo import _vale_recordar, MENSAJE_DERIVACION
    assert not _vale_recordar(MENSAJE_DERIVACION) and _vale_recordar("Solicitud #3 registrada")


if __name__ == "__main__":
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            fn()
            print("OK", nombre)
