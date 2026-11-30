"""Logger de trazas estructuradas en JSONL con trace_id, spans por nodo, tokens y costo USD."""
import json
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler

from observabilidad.seguridad import enmascarar_pii

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "trazas.jsonl"

PRECIO_INPUT_1M = 0.15
PRECIO_OUTPUT_1M = 0.60


def calcular_costo_usd(tokens_in: int, tokens_out: int) -> float:
    costo = (tokens_in / 1_000_000) * PRECIO_INPUT_1M + (tokens_out / 1_000_000) * PRECIO_OUTPUT_1M
    return round(costo, 6)


def extraer_articulos(texto: str) -> List[str]:
    """Extrae menciones a artículos legales/reglamentarios (ej: Art. 15, Artículo 24)."""
    if not texto:
        return []
    encontrados = re.findall(r"\bArt(?:ículo|\.)\s*\d+\b", texto, flags=re.IGNORECASE)
    normalizados = []
    for art in encontrados:
        num = re.search(r"\d+", art)
        if num:
            etiqueta = f"Art. {num.group(0)}"
            if etiqueta not in normalizados:
                normalizados.append(etiqueta)
    return normalizados


class ObservabilidadCallbackHandler(BaseCallbackHandler):
    """Captura tokens de entrada/salida desde LangChain/Gemini sin modificar los modelos."""

    def __init__(self):
        self.tokens_in = 0
        self.tokens_out = 0
        self.llamadas_llm = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llamadas_llm += 1
        for gen_list in getattr(response, "generations", []):
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(usage, dict):
                    self.tokens_in += usage.get("input_tokens", 0)
                    self.tokens_out += usage.get("output_tokens", 0)


class TrazaTurno:
    """Registra spans, métricas y eventos de seguridad de un turno completo en JSONL."""

    def __init__(self, unidad: str, pregunta_usuario: str, intencion: str = "desconocida"):
        self.trace_id = str(uuid.uuid4())[:8]
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.unidad = str(unidad)
        self.pregunta_enmascarada = enmascarar_pii(pregunta_usuario)
        self.intencion = intencion
        self.t_inicio = time.perf_counter()
        self.spans: List[Dict[str, Any]] = []
        self.herramientas: List[str] = []
        self.articulos_citados: List[str] = []
        self.iteraciones = 0
        self.estado = "ok"
        self.detalle_evento = ""
        self.callback = ObservabilidadCallbackHandler()

    @contextmanager
    def span(self, nombre_nodo: str, metadata: Optional[Dict[str, Any]] = None):
        t0 = time.perf_counter()
        info_span: Dict[str, Any] = {
            "nodo": nombre_nodo,
            "estado": "ok",
            "metadata": metadata or {},
        }
        try:
            yield info_span
        except Exception as exc:
            info_span["estado"] = "error"
            info_span["error"] = f"{type(exc).__name__}: {str(exc)}"
            self.estado = "error"
            self.detalle_evento = info_span["error"]
            raise
        finally:
            info_span["latencia_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self.spans.append(info_span)

    def registrar_fallback(self, nodo: str, motivo: str):
        if self.estado == "ok":
            self.estado = "fallback"
        self.detalle_evento = f"[{nodo}] {motivo}"

    def registrar_bloqueo(self, motivo: str):
        self.estado = "bloqueado_seguridad"
        self.detalle_evento = motivo

    def registrar_circuit_breaker(self, motivo: str):
        self.estado = "circuit_breaker"
        self.detalle_evento = motivo

    def guardar(self, respuesta_final: str = "", log_path: Optional[Path] = None) -> Dict[str, Any]:
        latencia_total_ms = round((time.perf_counter() - self.t_inicio) * 1000, 2)
        t_in = self.callback.tokens_in
        t_out = self.callback.tokens_out

        if t_in == 0 and self.pregunta_enmascarada:
            t_in = max(1, len(self.pregunta_enmascarada) // 4)
        if t_out == 0 and respuesta_final:
            t_out = max(1, len(respuesta_final) // 4)

        for art in extraer_articulos(respuesta_final):
            if art not in self.articulos_citados:
                self.articulos_citados.append(art)

        registro = {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "unidad": self.unidad,
            "intencion": self.intencion,
            "pregunta": self.pregunta_enmascarada,
            "respuesta_preview": enmascarar_pii(respuesta_final)[:180],
            "estado": self.estado,
            "detalle_evento": self.detalle_evento,
            "latencia_total_ms": latencia_total_ms,
            "tokens_in": t_in,
            "tokens_out": t_out,
            "tokens_total": t_in + t_out,
            "costo_usd": calcular_costo_usd(t_in, t_out),
            "iteraciones": self.iteraciones,
            "herramientas": self.herramientas,
            "articulos_citados": self.articulos_citados,
            "spans": self.spans,
        }

        destino = log_path or LOG_PATH
        destino.parent.mkdir(parents=True, exist_ok=True)
        with destino.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

        return registro
