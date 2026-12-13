"""Pruebas de indexación idempotente, fuente externa y memoria sin duplicados. No requieren API ni descargas."""
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.embeddings import Embeddings

from agente.indexacion import auditar_indice, construir_indice, crear_retrievers
from agente.herramientas import crear_herramientas
from agente.memoria import MemoriaLargoPlazo

BASE = Path(__file__).resolve().parent.parent


class EmbeddingFalso(Embeddings):
    """Bolsa de palabras hasheada (64 dim). Determinista, suficiente para probar la lógica del índice."""
    def _v(self, t):
        v = [0.0] * 64
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def embed_documents(self, textos):
        return [self._v(t) for t in textos]

    def embed_query(self, t):
        return self._v(t)


def test_indice_sin_duplicados_e_idempotente():
    tmp = Path(tempfile.mkdtemp())
    try:
        vs, inf1 = construir_indice(EmbeddingFalso(), BASE, str(tmp / "chroma"))
        assert inf1["accion"] == "reconstruido"
        assert inf1["fragmentos_duplicados"] == 0 and inf1["fragmentos_totales"] == inf1["fragmentos_unicos"]
        assert inf1["por_origen"].get("interna", 0) > 0 and inf1["por_origen"].get("externa", 0) > 0
        assert all("\\" not in f and "/" not in f for f in inf1["por_fuente"])
        vs2, inf2 = construir_indice(EmbeddingFalso(), BASE, str(tmp / "chroma"))
        assert inf2["accion"] == "reutilizado" and inf2["fragmentos_totales"] == inf1["fragmentos_totales"]
        print("indice:", inf1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_herramientas_separan_fuentes():
    tmp = Path(tempfile.mkdtemp())
    try:
        vs, _ = construir_indice(EmbeddingFalso(), BASE, str(tmp / "chroma"))
        interno, externo = crear_retrievers(vs)
        tools = {t.name: t for t in crear_herramientas(interno, externo)}
        assert "consultar_ley_copropiedad" in tools and "buscar_en_actas" in tools
        ley = tools["consultar_ley_copropiedad"].invoke({"consulta": "plazo para pagar gastos comunes interés mora"})
        assert "[FUENTE EXTERNA" in ley and "[FUENTE INTERNA" not in ley
        act = tools["buscar_en_actas"].invoke({"consulta": "horario de mudanzas multa"})
        assert "[FUENTE INTERNA" in act and "[FUENTE EXTERNA" not in act
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_hibrido_recupera_articulo_por_terminos_exactos():
    """Con embeddings sin semántica, BM25 debe rescatar el artículo por coincidencia de términos."""
    import re
    tmp = Path(tempfile.mkdtemp())
    try:
        vs, _ = construir_indice(EmbeddingFalso(), BASE, str(tmp / "chroma"))
        interno, _ = crear_retrievers(vs)
        casos = {"Art. 14": "¿Qué dice el reglamento sobre el pago de gastos comunes atrasados y su interés moratorio?",
                 "Art. 46": "¿Cuál es el tope máximo en UF de una multa individual según el reglamento?"}
        for art, pregunta in casos.items():
            n = re.search(r"\d+", art).group()
            docs = interno.invoke(pregunta)
            assert len(docs) <= 6
            assert any(re.search(rf"Art(?:ículo|\.)\s*{n}\b", d.page_content) for d in docs), art
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_memoria_no_duplica_y_limpia_heredados():
    tmp = Path(tempfile.mkdtemp())
    try:
        m = MemoriaLargoPlazo(EmbeddingFalso(), ruta=str(tmp / "mem"))
        m.guardar("A-101", "Consulta: portón | Resultado: solicitud #1")
        m.guardar("A-101", "Consulta: portón | Resultado: solicitud #1")  # repetido
        m.guardar("B-201", "Consulta: portón | Resultado: solicitud #1")  # otra unidad: distinto
        assert len(m.db.get()["ids"]) == 2
        # simula duplicados heredados de la EP3 (IDs aleatorios)
        m.db.add_texts(["Consulta: ruido | Resultado: x"] * 3, metadatas=[{"unidad": "A-101", "fecha": f"2026-01-0{i}"} for i in (1, 2, 3)])
        antes = len(m.db.get()["ids"])
        rep = m.deduplicar_existente()
        assert rep["duplicados_eliminados"] == 2 and rep["episodios_despues"] == antes - 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            fn()
            print("OK", nombre)
