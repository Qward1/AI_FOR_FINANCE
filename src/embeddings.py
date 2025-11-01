# src/embeddings.py
# -*- coding: utf-8 -*-
"""
Эмбеддинги и FAISS-индекс на базе LangChain.

Что умеет:
- create_embedder_from_env(): инициализация OpenAIEmbeddings по .env/окружению
- build_faiss_from_chunks(): сборка FAISS из подготовленных чанков (использует text_for_embedding)
- save_faiss_local() / load_faiss_local(): сохранение/загрузка индекса
- build_or_load_faiss(): удобный хелпер — строит или читает готовый индекс
- embed_questions_df(): создание эмбеддингов для вопросов (колонка question_for_embedding)
- save_questions_embeddings_jsonl(): сохранение эмбеддингов вопросов в JSONL

Зависимости:
- langchain-openai==1.0.1
- langchain-community==0.4.1
- langchain-core==1.0.1
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import time
from tqdm.auto import tqdm

# ---------- Константы путей (по умолчанию) ---------- #

DEFAULT_INDEX_DIR = "data/index/faiss"
DEFAULT_INDEX_NAME = "knowledge"
DEFAULT_META_PATH = "data/index/faiss/metadata.json"
DEFAULT_Q_EMB_PATH = "data/index/questions_embeddings.jsonl"


# ---------- Утилиты ---------- #

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.abspath(path), exist_ok=True)


def _read_env(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Чтение переменных окружения/ .env (предполагается, что .env уже загружен в окружение в main.py).
    """
    val = os.getenv(name)
    return val if (val is not None and str(val).strip() != "") else default


# ---------- Инициализация эмбеддера ---------- #

def create_embedder_from_env() -> OpenAIEmbeddings:
    """
    Создаёт LangChain OpenAIEmbeddings из переменных окружения:
      - EMBEDDER_API_KEY (обяз.)
      - EMBEDDING_MODEL (обяз., напр. text-embedding-3-small)
      - EMBEDDER_BASE_URL (необяз.) или BASE_URL (fallback)
    """
    api_key = _read_env("EMBEDDER_API_KEY")
    model = _read_env("EMBEDDING_MODEL")
    if not api_key or not model:
        raise RuntimeError(
            "Не заданы EMBEDDER_API_KEY / EMBEDDING_MODEL в окружении (.env)."
        )
    base_url = _read_env("EMBEDDER_BASE_URL", _read_env("BASE_URL"))

    # В langchain-openai 1.0.* параметры называются api_key/base_url
    if base_url:
        embedder = OpenAIEmbeddings(model=model, api_key=api_key, base_url=base_url)
    else:
        embedder = OpenAIEmbeddings(model=model, api_key=api_key)

    return embedder


# ---------- Документы для индекса ---------- #

def _docs_from_chunks_df(chunks_df: pd.DataFrame) -> List[Document]:
    """
    Преобразует DataFrame чанков в список LangChain Document.
    Ожидает колонку 'text_for_embedding'. Если её нет — берём 'text_clean' или 'text'.
    Метаданные: doc_id, chunk_id, chunk_index, chunk_title, tags, annotation
    """
    text_col = (
        "text_for_embedding"
        if "text_for_embedding" in chunks_df.columns
        else ("text_clean" if "text_clean" in chunks_df.columns else "text")
    )

    docs: List[Document] = []
    for _, r in chunks_df.iterrows():
        meta = {
            "doc_id": r.get("doc_id"),
            "chunk_id": r.get("chunk_id"),
            "chunk_index": int(r.get("chunk_index", 0)),
            "chunk_title": r.get("chunk_title") or "",
            "tags": r.get("tags") or "",
            "annotation": r.get("annotation") or "",
        }
        content = str(r.get(text_col, "")).strip()
        if content:
            docs.append(Document(page_content=content, metadata=meta))
    return docs


# ---------- FAISS: построение/сохранение/загрузка ---------- #

def build_faiss_from_chunks(
    chunks_df: pd.DataFrame,
    embedder: Optional[OpenAIEmbeddings] = None,
    batch_size: int = 32,
    max_chunk_chars: int = 3000,
    sleep: float = 0.5,
) -> FAISS:
    """
    Строит FAISS-индекс по чанкам, отправляя тексты батчами (без превышения лимита токенов).
    """

    if chunks_df.empty:
        raise ValueError("Пустой DataFrame чанков — нечего индексировать.")

    embedder = embedder or create_embedder_from_env()
    docs = _docs_from_chunks_df(chunks_df)

    # Обеспечиваем, что каждый чанк не длиннее max_chunk_chars
    final_docs = []
    for doc in docs:
        text = doc.page_content
        if len(text) > max_chunk_chars:
            parts = [text[i:i+max_chunk_chars] for i in range(0, len(text), max_chunk_chars)]
            for j, part in enumerate(parts):
                meta = dict(doc.metadata)
                meta["subchunk"] = j
                final_docs.append(Document(page_content=part, metadata=meta))
        else:
            final_docs.append(doc)

    texts = [d.page_content for d in final_docs]
    metas = [d.metadata for d in final_docs]

    # Эмбеддим по батчам
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding chunks"):
        batch = texts[i:i + batch_size]
        try:
            batch_embs = embedder.embed_documents(batch)
            all_embeddings.extend(batch_embs)
        except Exception as e:
            print(f"[WARN] Ошибка при эмбеддинге батча {i}: {e}")
            time.sleep(sleep)
            continue
        time.sleep(sleep / 2)

    if len(all_embeddings) != len(metas):
        raise RuntimeError(f"Количество эмбеддингов ({len(all_embeddings)}) не совпадает с количеством документов ({len(metas)})")

    # Собираем индекс
    vectordb = FAISS.from_embeddings(zip(texts, all_embeddings), embedder, metadatas=metas)
    return vectordb


def save_faiss_local(
    vectordb: FAISS,
    index_dir: str = DEFAULT_INDEX_DIR,
    index_name: str = DEFAULT_INDEX_NAME,
    meta: Optional[Dict] = None,
) -> Tuple[str, str]:
    """
    Сохраняет FAISS локально + метаинформацию (модель, время сборки).
    Возвращает (index_dir, index_name).
    """
    _ensure_dir(index_dir)
    vectordb.save_local(index_dir, index_name=index_name)

    meta_path = os.path.join(index_dir, "metadata.json")
    info = {
        "index_name": index_name,
        "saved_at": datetime.utcnow().isoformat() + "Z",
        "model": _read_env("EMBEDDING_MODEL"),
        "base_url": _read_env("EMBEDDER_BASE_URL", _read_env("BASE_URL")),
    }
    if meta:
        info.update(meta)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    return index_dir, index_name


def load_faiss_local(
    index_dir: str = DEFAULT_INDEX_DIR,
    index_name: str = DEFAULT_INDEX_NAME,
    embedder: Optional[OpenAIEmbeddings] = None,
) -> FAISS:
    """
    Загружает FAISS из локальной папки.
    allow_dangerous_deserialization=True нужен из-за pickle-докхранилища LangChain.
    """
    embedder = embedder or create_embedder_from_env()
    if not os.path.exists(index_dir):
        raise FileNotFoundError(f"Индекс не найден: {index_dir}")
    vectordb = FAISS.load_local(
        index_dir,
        embeddings=embedder,
        index_name=index_name,
        allow_dangerous_deserialization=True,
    )
    return vectordb


def build_or_load_faiss(
    chunks_df: Optional[pd.DataFrame] = None,
    index_dir: str = DEFAULT_INDEX_DIR,
    index_name: str = DEFAULT_INDEX_NAME,
    force_rebuild: bool = False,
    embedder: Optional[OpenAIEmbeddings] = None,
) -> FAISS:
    """
    Если индекс существует и не требуется пересборка — грузим.
    Иначе — строим из переданных чанков и сохраняем.
    """
    has_index = os.path.exists(index_dir) and any(
        fn.startswith(index_name) for fn in os.listdir(index_dir)
    )

    if has_index and not force_rebuild:
        return load_faiss_local(index_dir=index_dir, index_name=index_name, embedder=embedder)

    if chunks_df is None or chunks_df.empty:
        raise ValueError(
            "Для пересборки индекса нужно передать непустой chunks_df."
        )
    vectordb = build_faiss_from_chunks(chunks_df, embedder=embedder)
    save_faiss_local(vectordb, index_dir=index_dir, index_name=index_name)
    return vectordb


# ---------- Эмбеддинги для вопросов ---------- #

def embed_texts_batch(
    texts: List[str],
    embedder: OpenAIEmbeddings,
    batch_size: int = 32,
    max_chunk_chars: int = 3000,
    sleep: float = 0.5,
) -> List[List[float]]:
    all_embeddings: List[List[float]] = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding texts"):
        batch = texts[i:i + batch_size]
        batch_embeddings: List[List[float]] = []

        for text in batch:
            if len(text) > max_chunk_chars:
                subchunks = [text[j:j + max_chunk_chars] for j in range(0, len(text), max_chunk_chars)]
                sub_embs = embedder.embed_documents(subchunks)
                avg_emb = [sum(v) / len(v) for v in zip(*sub_embs)]
                batch_embeddings.append(avg_emb)
            else:
                emb = embedder.embed_documents([text])[0]
                batch_embeddings.append(emb)

            time.sleep(sleep / batch_size)

        all_embeddings.extend(batch_embeddings)

    return all_embeddings

def embed_questions_df(
    questions_df: pd.DataFrame,
    embedder: Optional[OpenAIEmbeddings] = None,
    text_col: str = "question_for_embedding",
    out_col: str = "embedding",
    batch_size: int = 32,
    max_chunk_chars: int = 3000,
    sleep: float = 0.5,
) -> pd.DataFrame:
    """
    Оборачивает embed_texts_batch для DataFrame.
    Возвращает ТОЛЬКО DataFrame (а не список!), добавляя колонку с эмбеддингами.
    """
    if questions_df.empty:
        return questions_df.assign(**{out_col: []})

    if text_col not in questions_df.columns:
        raise ValueError(
            f"В DataFrame вопросов нет колонки '{text_col}'. "
            f"Сначала вызовите preprocess_questions_df()."
        )

    embedder = embedder or create_embedder_from_env()
    texts = [str(t) for t in questions_df[text_col].tolist()]

    embeddings = embed_texts_batch(
        texts=texts,
        embedder=embedder,
        batch_size=batch_size,
        max_chunk_chars=max_chunk_chars,
        sleep=sleep,
    )

    out = questions_df.copy()
    out[out_col] = embeddings
    return out



def save_questions_embeddings_jsonl(
    questions_with_emb_df: pd.DataFrame,
    path: str = DEFAULT_Q_EMB_PATH,
    id_col: str = "question_id",
    emb_col: str = "embedding",
) -> str:
    """
    Сохраняет эмбеддинги вопросов в JSONL:
      {"question_id": "...", "embedding": [..], "text": "..."}
    """
    _ensure_dir(os.path.dirname(path) or ".")
    records = []
    for _, r in questions_with_emb_df.iterrows():
        records.append(
            {
                "question_id": r.get(id_col),
                "text": r.get("question_for_embedding") or r.get("question"),
                "embedding": r.get(emb_col),
            }
        )
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


# ---------- Локальный прогон ---------- #

if __name__ == "__main__":
    # Мини-демо: без чтения CSV, только каркас вызовов.
    # Предполагается, что .env уже экспортирован в окружение и доступны:
    # EMBEDDER_API_KEY, EMBEDDING_MODEL, (опц.) EMBEDDER_BASE_URL/BASE_URL

    # Синтетические данные
    chunks_demo = pd.DataFrame(
        {
            "doc_id": ["1", "1"],
            "chunk_index": [0, 1],
            "chunk_id": ["1#0", "1#1"],
            "chunk_title": ["Купон по облигации", "Влияние ключевой ставки"],
            "text_for_embedding": [
                "Купон по облигации выплачивается один или несколько раз в год.",
                "Если ключевая ставка растёт — цена облигации с фиксированным купоном падает.",
            ],
            "annotation": ["облигации", "облигации"],
            "tags": ["купон", "ключевая ставка"],
        }
    )
    q_demo = pd.DataFrame(
        {
            "question_id": ["q1", "q2"],
            "question_for_embedding": [
                "Как часто выплачивается купон по облигации?",
                "Как изменение ключевой ставки влияет на цену облигации?",
            ],
        }
    )

    emb = create_embedder_from_env()
    vectordb = build_faiss_from_chunks(chunks_demo, emb)
    save_faiss_local(vectordb, DEFAULT_INDEX_DIR, DEFAULT_INDEX_NAME)

    q_emb_df = embed_questions_df(q_demo, emb)
    save_questions_embeddings_jsonl(q_emb_df, DEFAULT_Q_EMB_PATH)
    print("OK: индекс и эмбеддинги вопросов сохранены.")
