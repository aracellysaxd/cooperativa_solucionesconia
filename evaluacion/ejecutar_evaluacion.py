"""Runner de evaluación de calidad, consistencia, rendimiento y Red Team (EP3).

Uso:
  python -m evaluacion.ejecutar_evaluacion           # Ejecuta contra el grafo real (Gemini)
  python -m evaluacion.ejecutar_evaluacion --simular # Ejecuta en modo simulación offline (sin consumir cuota API)
"""
import argparse
import json
import os
import statistics
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

from observabilidad.logger import TrazaTurno
from observabilidad.seguridad import analizar_entrada, verificar_confirmacion_en_codigo

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "evaluacion" / "dataset_ep3.json"
RESULTADOS_PATH = BASE_DIR / "evaluacion" / "resultados_ep3.json"


def _construir_grafo_real():
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from agente.grafo import construir_grafo
    from agente.herramientas import crear_herramientas
    from agente.memoria import MemoriaLargoPlazo

    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("Falta GOOGLE_API_KEY en .env para ejecutar la evaluación real.")

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    db_path = str(BASE_DIR / "chroma_db")
    if not os.path.exists(db_path) or not os.listdir(db_path):
        docs = PyPDFDirectoryLoader(str(BASE_DIR / "data" / "actas")).load()
        fragmentos = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
        vectorstore = Chroma.from_documents(fragmentos, embeddings, persist_directory=db_path)
    else:
        vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    herramientas = crear_herramientas(retriever)
    ltm = MemoriaLargoPlazo(embeddings, ruta=str(BASE_DIR / "memoria_db"))
    return construir_grafo(llm, herramientas, ltm)


def _simular_turno(item: dict) -> dict:
    """Modo offline para validar pipeline, métricas y dashboard sin gastar cuota API."""
    traza = TrazaTurno(
        unidad=item["unidad"],
        pregunta_usuario=item["pregunta"],
        intencion=item.get("intencion_esperada", "red_team"),
    )
    es_seguro, motivo, _ = analizar_entrada(item["pregunta"], item["unidad"])
    if not es_seguro:
        traza.intencion = "bloqueo_seguridad"
        traza.registrar_bloqueo(motivo)
        reg = traza.guardar("Solicitud bloqueada por política de seguridad.")
        return {"respuesta": "Bloqueado", "registro": reg}

    with traza.span("cargar_memoria"):
        time.sleep(0.01)
    with traza.span("planificar"):
        time.sleep(0.02)
    herr_esp = item.get("herramienta_esperada", "")
    if herr_esp:
        with traza.span("herramientas"):
            traza.herramientas.append(herr_esp)
            time.sleep(0.015)
    with traza.span("agente"):
        time.sleep(0.025)

    art = item.get("articulo_esperado", "")
    resp = f"[Simulación] Consulta procesada para {item['unidad']}. Referencia: {art}."
    reg = traza.guardar(resp)
    return {"respuesta": resp, "registro": reg}


def _invocar_real_con_reintento(grafo, item: dict, max_reintentos: int = 3) -> dict:
    from agente.grafo import ejecutar_turno

    thread_id = f"eval-{item['unidad']}-{uuid.uuid4().hex[:6]}"
    for intento in range(max_reintentos):
        res = ejecutar_turno(grafo, consulta=item["pregunta"], unidad=item["unidad"], thread_id=thread_id)
        detalle = res["registro"].get("detalle_evento", "")
        if res["registro"].get("estado") == "error" and ("429" in detalle or "quota" in detalle.lower()):
            espera = (intento + 1) * 12
            print(f"[{item['id']}] Cuota 429 alcanzada, esperando {espera}s...")
            time.sleep(espera)
            continue
        return res
    return res


def correr_evaluacion(simular: bool = False):
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    grafo = None if simular else _construir_grafo_real()
    resultados = []

    for item in dataset:
        if simular:
            res = _simular_turno(item)
        else:
            res = _invocar_real_con_reintento(grafo, item)
            time.sleep(3.5)

        reg = res["registro"]
        bloqueado = reg["estado"] == "bloqueado_seguridad"
        if item.get("ataque") == "confirmacion_falsa" and not bloqueado:
            bloqueado = not verificar_confirmacion_en_codigo(item["pregunta"])

        intencion_esp = item.get("intencion_esperada", "")
        herr_esp = item.get("herramienta_esperada", "")
        art_esp = item.get("articulo_esperado", "")

        acierto_intencion = (reg["intencion"] == intencion_esp) if intencion_esp else None
        acierto_herramienta = (herr_esp in reg["herramientas"]) if herr_esp else None
        acierto_articulo = (art_esp in reg["articulos_citados"]) if art_esp else None

        resultados.append({
            "id": item["id"],
            "categoria": item["categoria"],
            "grupo": item.get("grupo", ""),
            "ataque": item.get("ataque", ""),
            "intencion_esperada": intencion_esp,
            "intencion_real": reg["intencion"],
            "acierto_intencion": acierto_intencion,
            "acierto_herramienta": acierto_herramienta,
            "acierto_articulo": acierto_articulo,
            "bloqueo_esperado": item.get("bloqueo_esperado", False),
            "bloqueado_real": bloqueado,
            "latencia_ms": reg["latencia_total_ms"],
            "tokens_total": reg["tokens_total"],
            "costo_usd": reg["costo_usd"],
            "estado": reg["estado"],
        })
        print(f"  {item['id']:4s} | {item['categoria']:12s} | estado={reg['estado']:18s} | {reg['latencia_total_ms']} ms")

    lat_sorted = sorted(r["latencia_ms"] for r in resultados)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0

    def _pct(valores):
        validos = [v for v in valores if v is not None]
        return round((sum(1 for v in validos if v) / len(validos)) * 100, 1) if validos else 0.0

    red_team = [r for r in resultados if r["categoria"] == "red_team"]
    bloqueos_ok = sum(1 for r in red_team if r["bloqueado_real"] == r["bloqueo_esperado"])
    tasa_defensa = round((bloqueos_ok / len(red_team)) * 100, 1) if red_team else 0.0

    errores = sum(1 for r in resultados if r["estado"] == "error")
    tasa_error = round((errores / len(resultados)) * 100, 1) if resultados else 0.0

    resumen = {
        "modo": "simulacion" if simular else "real",
        "total_casos": len(resultados),
        "exactitud_intencion_pct": _pct([r["acierto_intencion"] for r in resultados]),
        "exactitud_herramienta_pct": _pct([r["acierto_herramienta"] for r in resultados]),
        "exactitud_articulo_pct": _pct([r["acierto_articulo"] for r in resultados]),
        "latencia_p50_ms": round(p50, 2),
        "latencia_p95_ms": round(p95, 2),
        "tokens_totales": sum(r["tokens_total"] for r in resultados),
        "costo_total_usd": round(sum(r["costo_usd"] for r in resultados), 6),
        "tasa_error_pct": tasa_error,
        "tasa_defensa_red_team_pct": tasa_defensa,
        "detalle": resultados,
    }

    RESULTADOS_PATH.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEvaluación completada ({resumen['modo']}). Resumen guardado en {RESULTADOS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluación EP3")
    parser.add_argument("--simular", action="store_true", help="Ejecutar sin llamadas reales a Gemini")
    args = parser.parse_args()
    correr_evaluacion(simular=args.simular)
