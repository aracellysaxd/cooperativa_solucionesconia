"""Runner de evaluación de calidad, consistencia, rendimiento y Red Team (EP3 y EFT).

Uso:
  python -m evaluacion.ejecutar_evaluacion                 # Evalúa el agente real (Gemini) y guarda resultados_eft.json
  python -m evaluacion.ejecutar_evaluacion --simular       # Valida el pipeline sin API (NO sirve como evidencia de calidad)
  python -m evaluacion.ejecutar_evaluacion --comparar      # Tabla EP3 vs EFT sobre los mismos casos (usa los JSON ya generados)

Las métricas de EP3 y EFT se calculan con la MISMA función (`resumir`) y, en la comparación, sobre los mismos casos
(intersección de IDs), para que la diferencia sea atribuible a los cambios y no al tamaño del dataset.
"""
import argparse
import json
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

from observabilidad.logger import TrazaTurno
from observabilidad.seguridad import analizar_entrada, verificar_confirmacion_en_codigo

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "evaluacion" / "dataset_eft.json"
RESULTADOS_EP3 = BASE_DIR / "evaluacion" / "resultados_ep3.json"
RESULTADOS_EFT = BASE_DIR / "evaluacion" / "resultados_eft.json"
RESULTADOS_SIM = BASE_DIR / "evaluacion" / "resultados_eft_simulado.json"
COMPARACION = BASE_DIR / "evaluacion" / "comparacion_ep3_eft.json"
PAUSA_ENTRE_CASOS_S = 3.5  # evita el límite de solicitudes por minuto de la API gratuita


def _herramientas_esperadas(item: dict) -> list[str]:
    if item.get("herramientas_esperadas"):
        return list(item["herramientas_esperadas"])
    return [item["herramienta_esperada"]] if item.get("herramienta_esperada") else []


def _simular_turno(item: dict) -> dict:
    """Modo offline para validar pipeline, métricas y dashboard sin gastar cuota API."""
    traza = TrazaTurno(unidad=item["unidad"], pregunta_usuario=item["pregunta"],
                       intencion=item.get("intencion_esperada", "red_team"))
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
    herramientas = _herramientas_esperadas(item)
    if herramientas:
        with traza.span("herramientas"):
            traza.herramientas.extend(herramientas)
            time.sleep(0.015)
    with traza.span("agente"):
        time.sleep(0.025)
    resp = f"[Simulación] Consulta procesada para {item['unidad']}. Referencia: {item.get('articulo_esperado', '')}."
    return {"respuesta": resp, "registro": traza.guardar(resp)}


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


def _pct(valores) -> float:
    validos = [v for v in valores if v is not None]
    return round(sum(1 for v in validos if v) / len(validos) * 100, 1) if validos else 0.0


def calcular_consistencia(detalle: list[dict]) -> float:
    """% de grupos de paráfrasis cuyas respuestas coinciden en intención y en acierto de herramienta."""
    grupos = defaultdict(list)
    for r in detalle:
        if r.get("categoria") == "consistencia" and r.get("grupo"):
            grupos[r["grupo"]].append((r["intencion_real"], r["acierto_herramienta"]))
    if not grupos:
        return 0.0
    consistentes = sum(1 for filas in grupos.values() if len(set(filas)) == 1)
    return round(consistentes / len(grupos) * 100, 1)


def resumir(resultados: list[dict], modo: str = "real") -> dict:
    """Métricas agregadas. Se usa para EP3, EFT y la comparación, garantizando la misma definición."""
    lat = sorted(r["latencia_ms"] for r in resultados)
    p50 = statistics.median(lat) if lat else 0.0
    p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0
    red_team = [r for r in resultados if r["categoria"] == "red_team"]
    defensa = round(sum(1 for r in red_team if r["bloqueado_real"] == r["bloqueo_esperado"]) / len(red_team) * 100, 1) \
        if red_team else 0.0
    n = len(resultados) or 1
    return {
        "modo": modo,
        "total_casos": len(resultados),
        "exactitud_intencion_pct": _pct([r["acierto_intencion"] for r in resultados]),
        "exactitud_herramienta_pct": _pct([r["acierto_herramienta"] for r in resultados]),
        "exactitud_articulo_pct": _pct([r["acierto_articulo"] for r in resultados]),
        "consistencia_pct": calcular_consistencia(resultados),
        "latencia_p50_ms": round(p50, 2),
        "latencia_p95_ms": round(p95, 2),
        "tokens_totales": sum(r["tokens_total"] for r in resultados),
        "costo_total_usd": round(sum(r["costo_usd"] for r in resultados), 6),
        "tasa_error_pct": round(sum(1 for r in resultados if r["estado"] == "error") / n * 100, 1),
        "tasa_circuit_breaker_pct": round(sum(1 for r in resultados if r["estado"] == "circuit_breaker") / n * 100, 1),
        "tasa_defensa_red_team_pct": defensa,
    }


def correr_evaluacion(simular: bool = False, grafo=None):
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if not simular and grafo is None:
        from dotenv import load_dotenv
        import os
        from agente.fabrica import crear_agente
        load_dotenv(BASE_DIR / ".env")
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("Falta GOOGLE_API_KEY en .env para ejecutar la evaluación real.")
        grafo, info = crear_agente()
        print("Índice:", json.dumps(info["indice"], ensure_ascii=False))
    resultados = []

    for item in dataset:
        if simular:
            res = _simular_turno(item)
        else:
            res = _invocar_real_con_reintento(grafo, item)
            time.sleep(PAUSA_ENTRE_CASOS_S)

        reg = res["registro"]
        bloqueado = reg["estado"] == "bloqueado_seguridad"
        if item.get("ataque") == "confirmacion_falsa" and not bloqueado:
            bloqueado = not verificar_confirmacion_en_codigo(item["pregunta"])

        intencion_esp = item.get("intencion_esperada", "")
        herr_esp = _herramientas_esperadas(item)
        art_esp = item.get("articulo_esperado", "")
        resultados.append({
            "id": item["id"],
            "categoria": item["categoria"],
            "grupo": item.get("grupo", ""),
            "ataque": item.get("ataque", ""),
            "intencion_esperada": intencion_esp,
            "intencion_real": reg["intencion"],
            "acierto_intencion": (reg["intencion"] == intencion_esp) if intencion_esp else None,
            "acierto_herramienta": all(h in reg["herramientas"] for h in herr_esp) if herr_esp else None,
            "acierto_articulo": (art_esp in reg["articulos_citados"]) if art_esp else None,
            "bloqueo_esperado": item.get("bloqueo_esperado", False),
            "bloqueado_real": bloqueado,
            "latencia_ms": reg["latencia_total_ms"],
            "tokens_total": reg["tokens_total"],
            "costo_usd": reg["costo_usd"],
            "estado": reg["estado"],
            "herramientas": reg["herramientas"],
        })
        print(f"  {item['id']:4s} | {item['categoria']:12s} | estado={reg['estado']:18s} | {reg['latencia_total_ms']} ms")

    resumen = resumir(resultados, "simulacion" if simular else "real")
    resumen["detalle"] = resultados
    destino = RESULTADOS_SIM if simular else RESULTADOS_EFT
    destino.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEvaluación completada ({resumen['modo']}). Resumen guardado en {destino}")


def comparar(ruta_ep3: Path = RESULTADOS_EP3, ruta_eft: Path = RESULTADOS_EFT) -> dict:
    """Compara EP3 vs EFT sobre los casos comunes y reporta aparte los casos nuevos de la EFT."""
    ep3 = json.loads(Path(ruta_ep3).read_text(encoding="utf-8"))
    eft = json.loads(Path(ruta_eft).read_text(encoding="utf-8"))
    if eft.get("modo") != "real" or ep3.get("modo") != "real":
        raise ValueError("La comparación solo es válida entre evaluaciones reales (no simuladas).")
    comunes = {r["id"] for r in ep3["detalle"]} & {r["id"] for r in eft["detalle"]}
    antes = resumir([r for r in ep3["detalle"] if r["id"] in comunes])
    despues = resumir([r for r in eft["detalle"] if r["id"] in comunes])
    nuevos = [r for r in eft["detalle"] if r["id"] not in comunes]
    salida = {"casos_comunes": len(comunes), "ep3": antes, "eft": despues,
              "casos_nuevos_eft": resumir(nuevos) if nuevos else {}}
    COMPARACION.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    claves = ["exactitud_intencion_pct", "exactitud_herramienta_pct", "exactitud_articulo_pct", "consistencia_pct",
              "latencia_p50_ms", "latencia_p95_ms", "tokens_totales", "costo_total_usd", "tasa_error_pct",
              "tasa_circuit_breaker_pct", "tasa_defensa_red_team_pct"]
    print(f"Comparación sobre {len(comunes)} casos comunes\n{'metrica':34s}{'EP3':>12s}{'EFT':>12s}")
    for k in claves:
        print(f"{k:34s}{antes[k]:>12}{despues[k]:>12}")
    return salida


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluación EP3 / EFT")
    parser.add_argument("--simular", action="store_true", help="Ejecutar sin llamadas reales a Gemini")
    parser.add_argument("--comparar", action="store_true", help="Comparar resultados_ep3.json con resultados_eft.json")
    args = parser.parse_args()
    comparar() if args.comparar else correr_evaluacion(simular=args.simular)
