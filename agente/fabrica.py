"""Fábrica única del agente: la usan la app Streamlit, el evaluador y el notebook, para que los tres ejecuten
exactamente la misma configuración."""
import os
from pathlib import Path

from .grafo import construir_grafo
from .herramientas import crear_herramientas
from .indexacion import construir_indice, crear_retrievers
from .memoria import MemoriaLargoPlazo

BASE_DIR = Path(__file__).resolve().parent.parent
MODELO_LLM = os.getenv("MODELO_LLM", "gemini-3.5-flash-lite")
MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "all-MiniLM-L6-v2")


def crear_agente(base_dir=BASE_DIR, llm=None, embeddings=None, reconstruir_indice: bool = False):
    """Devuelve (grafo, info). `llm` y `embeddings` pueden inyectarse (pruebas sin API)."""
    base_dir = Path(base_dir)
    if embeddings is None:
        from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings
        embeddings = SentenceTransformerEmbeddings(model_name=MODELO_EMBEDDINGS)
    if llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model=MODELO_LLM, temperature=0)

    vs, informe_indice = construir_indice(embeddings, base_dir, str(base_dir / "chroma_db"), reconstruir_indice)
    retriever_interno, retriever_externo = crear_retrievers(vs)
    herramientas = crear_herramientas(retriever_interno, retriever_externo)
    ltm = MemoriaLargoPlazo(embeddings, ruta=str(base_dir / "memoria_db"))
    grafo = construir_grafo(llm, herramientas, ltm)
    return grafo, {"indice": informe_indice, "ltm": ltm, "vectorstore": vs, "modelo_llm": MODELO_LLM,
                   "modelo_embeddings": MODELO_EMBEDDINGS}
