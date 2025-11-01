# src/retriever.py
# -*- coding: utf-8 -*-
"""
Поиск релевантных чанков в FAISS для подготовки контекста в LLM.

Функциональность:
- Загрузка локального FAISS-индекса (LangChain) и эмбеддера из окружения.
- Поиск top-N чанков по строковому запросу (MMR или обычная similarity).
- Поиск по предрасчитанному вектору (если уже есть эмбеддинг вопроса).
- Удобная сборка контекста для промпта (ограничение по длине).
- Опциональный узел для LangGraph-пайплайна.

Зависимости:
- langchain-community==0.4.1
- langchain-core==1.0.1
- langchain-openai==1.0.1
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Импорты с запасом (возможен запуск как пакета "src", так и из корня)
try:
    from src.embeddings import (
        create_embedder_from_env,
        load_faiss_local,
        DEFAULT_INDEX_DIR,
        DEFAULT_INDEX_NAME,
    )
    from src.text_preprocess import clean_for_embedding
except Exception:  # pragma: no cover
    from embeddings import (
        create_embedder_from_env,
        load_faiss_local,
        DEFAULT_INDEX_DIR,
        DEFAULT_INDEX_NAME,
    )
    from text_preprocess import clean_for_embedding


__all__ = [
    "Retriever",
    "load_retriever",
    "build_retriever_node",
]


class Retriever:
    """
    Обёртка над LangChain FAISS для поиска релевантных чанков.
    """

    def __init__(
        self,
        vectordb: Optional[FAISS] = None,
        embedder=None,
        index_dir: str = DEFAULT_INDEX_DIR,
        index_name: str = DEFAULT_INDEX_NAME,
        auto_load: bool = True,
    ) -> None:
        self.embedder = embedder or create_embedder_from_env()
        if vectordb is None and auto_load:
            vectordb = load_faiss_local(index_dir=index_dir, index_name=index_name, embedder=self.embedder)
        if vectordb is None:
            raise ValueError("Не удалось инициализировать FAISS: передайте vectordb или включите auto_load.")
        self.vectordb: FAISS = vectordb

    # ------------------------- Низкоуровневые утилиты ------------------------- #

    def embed_query(self, query: str) -> List[float]:
        """Эмбеддинг для запроса (одна строка)."""
        q = clean_for_embedding(query)
        return self.embedder.embed_query(q)

    @staticmethod
    def _doc_to_row(doc: Document, score: Optional[float] = None) -> Dict:
        """Преобразовать LangChain Document в словарь для последующей сериализации/промпта."""
        m = doc.metadata or {}
        return {
            "doc_id": m.get("doc_id"),
            "chunk_id": m.get("chunk_id"),
            "chunk_index": m.get("chunk_index"),
            "chunk_title": m.get("chunk_title") or "",
            "text": doc.page_content,
            "tags": m.get("tags") or "",
            "annotation": m.get("annotation") or "",
            "score": score,
        }

    # ------------------------- Основные методы поиска ------------------------- #

    def search(
        self,
        query: str,
        top_k: int = 6,
        use_mmr: bool = True,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        return_scores: bool = True,
    ) -> List[Dict]:
        """
        Поиск релевантных чанков по строковому запросу.

        use_mmr=True — диверсифицированная выдача (рекомендуется).
        use_mmr=False — обычная similarity (возвращаются дистанции; переводим в псевдо‑релевантность).
        """
        qtext = clean_for_embedding(query).strip()
        if not qtext:
            return []

        if use_mmr:
            docs = self.vectordb.max_marginal_relevance_search(
                qtext, k=top_k, fetch_k=max(fetch_k, top_k), lambda_mult=lambda_mult
            )
            # MMR в LangChain не возвращает скор — оставляем None.
            return [self._doc_to_row(d, None) for d in docs]

        # Обычный similarity (возвращает (doc, distance)).
        docs_scores = self.vectordb.similarity_search_with_score(qtext, k=top_k)
        rows: List[Dict] = []
        for d, dist in docs_scores:
            if return_scores and dist is not None:
                # Нормализуем "дистанцию" в псевдо‑релевантность [0..1]
                score = 1.0 / (1.0 + float(dist))
            else:
                score = None
            rows.append(self._doc_to_row(d, score))
        return rows

    def search_by_vector(
        self,
        query_vec: List[float],
        top_k: int = 6,
    ) -> List[Dict]:
        """
        Поиск релевантных чанков по готовому вектору (эмбеддингу вопроса).
        """
        # Используем API с релевантностью, если доступен в текущей версии LangChain.
        if hasattr(self.vectordb, "similarity_search_by_vector_with_relevance_scores"):
            pairs = self.vectordb.similarity_search_by_vector_with_relevance_scores(query_vec, k=top_k)
            return [self._doc_to_row(d, float(score)) for d, score in pairs]
        docs = self.vectordb.similarity_search_by_vector(query_vec, k=top_k)
        return [self._doc_to_row(d, None) for d in docs]

    # ------------------------- Сборка контекста ------------------------- #

    @staticmethod
    def build_context(chunks: List[Dict], max_chars: int = 4000) -> str:
        """
        Формирует компактный контекст для промпта из списка чанков.
        Используем формат нумерованного списка «Заголовок + текст».
        """
        parts: List[str] = []
        for i, ch in enumerate(chunks, 1):
            title = (ch.get("chunk_title") or "").strip()
            head = f"{i}) {title}\n" if title else f"{i}) "
            body = (ch.get("text") or "").strip()
            if body:
                parts.append(head + body)

        ctx = "\n\n".join(parts).strip()
        if max_chars and len(ctx) > max_chars:
            # Аккуратно обрежем по границе слова
            ctx = ctx[:max_chars]
            last_space = ctx.rfind(" ")
            if last_space > 0:
                ctx = ctx[:last_space]
        return ctx

    # ------------------------- Удобные хелперы ------------------------- #

    def retrieve_for_question(
        self,
        question: str,
        top_k: int = 6,
        mmr: bool = True,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        context_max_chars: int = 4000,
    ) -> Tuple[List[Dict], str]:
        """
        Единая точка: поиск по строке + сборка контекста.
        Возвращает (список чанков, текст контекста).
        """
        chunks = self.search(
            question, top_k=top_k, use_mmr=mmr, fetch_k=fetch_k, lambda_mult=lambda_mult
        )
        context = self.build_context(chunks, max_chars=context_max_chars)
        return chunks, context

    def retrieve_for_question_embedding(
        self,
        question_embedding: List[float],
        top_k: int = 6,
        context_max_chars: int = 4000,
    ) -> Tuple[List[Dict], str]:
        """
        Поиск и сборка контекста по предрасчитанному эмбеддингу вопроса.
        """
        chunks = self.search_by_vector(question_embedding, top_k=top_k)
        context = self.build_context(chunks, max_chars=context_max_chars)
        return chunks, context


# ------------------------- Упрощённый загрузчик ------------------------- #

def load_retriever(
    index_dir: str = DEFAULT_INDEX_DIR,
    index_name: str = DEFAULT_INDEX_NAME,
) -> Retriever:
    """
    Быстрый способ получить готовый Retriever из локального индекса.
    """
    embedder = create_embedder_from_env()
    vectordb = load_faiss_local(index_dir=index_dir, index_name=index_name, embedder=embedder)
    return Retriever(vectordb=vectordb, embedder=embedder, auto_load=False)


# ------------------------- Узел для LangGraph (опционально) ------------------------- #

def build_retriever_node(
    retriever: Retriever,
    top_k: int = 6,
    mmr: bool = True,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
    context_max_chars: int = 4000,
) -> Callable[[Dict], Dict]:
    """
    Возвращает функцию-узел для использования в langgraph:
    Ожидает в состоянии:
      - state["question"] (str)  ИЛИ  state["query_embedding"] (list[float])
    Отдаёт:
      - state["retrieved_chunks"]: List[Dict]
      - state["context"]: str
    """
    def node(state: Dict) -> Dict:
        if "query_embedding" in state and state["query_embedding"] is not None:
            chunks, context = retriever.retrieve_for_question_embedding(
                state["query_embedding"], top_k=top_k, context_max_chars=context_max_chars
            )
        else:
            question = state.get("question") or state.get("query") or ""
            chunks, context = retriever.retrieve_for_question(
                question,
                top_k=top_k,
                mmr=mmr,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult,
                context_max_chars=context_max_chars,
            )
        out = dict(state)
        out["retrieved_chunks"] = chunks
        out["context"] = context
        return out

    return node


# ------------------------- Локальный тест ------------------------- #

if __name__ == "__main__":
    # Мини-демо: ожидается, что индекс уже собран и сохранён в data/index/faiss
    try:
        r = load_retriever()
        chunks, ctx = r.retrieve_for_question("Как действовать при оспаривании незаконной продажи долга с учетом установленных сроков ответа на претензии?", top_k=5)
        print(f"Найдено чанков: {len(chunks)}")
        print("--- Контекст ---")
        print(ctx)
    except Exception as e:
        print(f"[retriever demo] Ошибка: {e}")
