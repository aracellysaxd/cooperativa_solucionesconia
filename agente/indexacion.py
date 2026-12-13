"""Indexación idempotente de la base de conocimiento (fuentes internas y externas).

Cambios de la EFT respecto a la EP3:
  - Cada fragmento recibe un ID determinista (hash de fuente + página + texto). Reindexar nunca duplica.
  - Se deduplican fragmentos con texto idéntico antes de insertar.
  - Cada fragmento lleva metadatos `origen` ("interna" | "externa") y `fuente` (nombre de archivo normalizado,
    sin rutas de Windows), lo que permite filtrar y citar la procedencia.
  - `auditar_indice` entrega un informe (total, únicos, duplicados, por fuente) para la evidencia del informe.
"""
import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
NOMBRE_COLECCION = "langchain"  # nombre por defecto de LangChain; se conserva por compatibilidad con la EP3


def _normalizar_fuente(ruta: str) -> str:
    """'data\\actas\\Reglamento.pdf' o 'data/actas/Reglamento.pdf' -> 'Reglamento.pdf'."""
    return re.split(r"[\\/]", str(ruta))[-1]


def _id_fragmento(doc: Document) -> str:
    base = f"{doc.metadata.get('fuente')}|{doc.metadata.get('page', '')}|{' '.join(doc.page_content.split())}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()


def cargar_documentos(base_dir) -> list[Document]:
    """Carga PDFs internos (data/actas) y apuntes externos en Markdown (data/externas)."""
    from langchain_community.document_loaders import PyPDFLoader

    base = Path(base_dir)
    documentos: list[Document] = []

    for pdf in sorted((base / "data" / "actas").glob("*.pdf")):
        for d in PyPDFLoader(str(pdf)).load():
            d.metadata = {"origen": "interna", "fuente": pdf.name, "page": d.metadata.get("page", 0)}
            documentos.append(d)

    for md in sorted((base / "data" / "externas").glob("*.md")):
        texto = md.read_text(encoding="utf-8")
        # una sección por artículo ("## Art. N ...") para que cada fragmento conserve su encabezado
        for i, seccion in enumerate(re.split(r"\n(?=## )", texto)):
            if seccion.strip():
                documentos.append(Document(page_content=seccion.strip(),
                                           metadata={"origen": "externa", "fuente": md.name, "page": i}))
    return documentos


def fragmentar(documentos: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(documentos)


def deduplicar(fragmentos: list[Document]) -> tuple[list[Document], int]:
    """Elimina fragmentos con ID idéntico. Devuelve (únicos, cantidad_eliminada)."""
    vistos: dict[str, Document] = {}
    for f in fragmentos:
        vistos.setdefault(_id_fragmento(f), f)
    return list(vistos.values()), len(fragmentos) - len(vistos)


def construir_indice(embeddings, base_dir, persist_dir: str | None = None, reconstruir: bool = False):
    """Crea o sincroniza el índice vectorial. Devuelve (vectorstore, informe).

    Si el índice existente no coincide exactamente con los fragmentos esperados (IDs distintos, duplicados o
    fuentes nuevas), se reconstruye. Si coincide, se reutiliza sin recalcular embeddings.
    """
    from langchain_community.vectorstores import Chroma

    base = Path(base_dir)
    persist_dir = persist_dir or str(base / "chroma_db")
    fragmentos, eliminados = deduplicar(fragmentar(cargar_documentos(base)))
    esperados = {_id_fragmento(f): f for f in fragmentos}

    vs = Chroma(collection_name=NOMBRE_COLECCION, persist_directory=persist_dir, embedding_function=embeddings)
    actuales = vs.get()["ids"]
    coincide = (not reconstruir) and len(actuales) == len(set(actuales)) and set(actuales) == set(esperados)

    accion = "reutilizado"
    if not coincide:
        if actuales:
            vs.delete(ids=actuales)
        ids = list(esperados)
        vs.add_documents([esperados[i] for i in ids], ids=ids)
        accion = "reconstruido"

    informe = auditar_indice(vs)
    informe.update({"accion": accion, "duplicados_eliminados_al_indexar": eliminados})
    return vs, informe


def auditar_indice(vs) -> dict:
    """Informe de calidad del índice: totales, duplicados exactos y distribución por fuente/origen."""
    datos = vs.get()
    textos = datos["documents"]
    metas = datos["metadatas"]
    return {
        "fragmentos_totales": len(textos),
        "fragmentos_unicos": len(set(textos)),
        "fragmentos_duplicados": len(textos) - len(set(textos)),
        "por_origen": dict(Counter(m.get("origen", "sin_origen") for m in metas)),
        "por_fuente": dict(Counter(m.get("fuente", "sin_fuente") for m in metas)),
    }


_STOPWORDS = set("de la el en los las del y a que se por un una con para al lo su sus es o como mas pero si me mi mis "
                 "hay son segun cual cuanto cuando".split())


def _tokenizar(texto: str) -> list[str]:
    """Minúsculas, sin tildes, sin signos ni palabras vacías: tokenización léxica simple para español."""
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2 and w not in _STOPWORDS]


class RetrieverHibrido:
    """Recuperación híbrida: búsqueda vectorial + BM25 (léxica), fusionadas con Reciprocal Rank Fusion.

    Motivo (EFT): el modelo de embeddings all-MiniLM-L6-v2 es principalmente inglés y en la EP3 dos consultas normativas
    (Q01 interés moratorio, Q05 tope de multa) terminaron en derivación aunque el artículo estaba indexado. BM25 aporta
    coincidencia exacta de términos ("interés", "moratorio", "tope", "UF") y no necesita modelo ni red.
    Expone `invoke(consulta)` para ser intercambiable con un retriever de LangChain.
    """

    def __init__(self, retriever_vectorial, documentos: list[Document], k: int = 6, k_candidatos: int = 8, c: int = 60):
        from rank_bm25 import BM25Okapi

        self.vectorial = retriever_vectorial
        self.documentos = documentos
        self.k, self.k_candidatos, self.c = k, k_candidatos, c
        self.bm25 = BM25Okapi([_tokenizar(d.page_content) or ["_"] for d in documentos])

    def _ranking_lexico(self, consulta: str) -> list[Document]:
        puntajes = self.bm25.get_scores(_tokenizar(consulta))
        orden = sorted(range(len(self.documentos)), key=lambda i: -puntajes[i])[: self.k_candidatos]
        return [self.documentos[i] for i in orden if puntajes[i] > 0]

    def invoke(self, consulta: str) -> list[Document]:
        rankings = [self.vectorial.invoke(consulta)[: self.k_candidatos], self._ranking_lexico(consulta)]
        puntaje: dict[str, float] = {}
        docs: dict[str, Document] = {}
        for ranking in rankings:
            for pos, d in enumerate(ranking):
                clave = _id_fragmento(d)
                docs[clave] = d
                puntaje[clave] = puntaje.get(clave, 0.0) + 1.0 / (self.c + pos + 1)
        return [docs[c] for c in sorted(puntaje, key=puntaje.get, reverse=True)[: self.k]]


def _documentos_de(vs, origen: str) -> list[Document]:
    datos = vs.get()
    return [Document(page_content=t, metadata=m) for t, m in zip(datos["documents"], datos["metadatas"])
            if m.get("origen") == origen]


def crear_retrievers(vs, k: int = 6, k_externo: int = 3, hibrido: bool = True):
    """Retriever de fuentes internas y retriever de fuentes externas (filtro por metadato `origen`).

    Con `hibrido=True` combina vectores + BM25; con False reproduce la recuperación vectorial pura de la EP3.
    """
    interno = vs.as_retriever(search_kwargs={"k": 8, "filter": {"origen": "interna"}})
    externo = vs.as_retriever(search_kwargs={"k": 4, "filter": {"origen": "externa"}})
    if not hibrido:
        return interno, externo
    return (RetrieverHibrido(interno, _documentos_de(vs, "interna"), k=k),
            RetrieverHibrido(externo, _documentos_de(vs, "externa"), k=k_externo, k_candidatos=4))
