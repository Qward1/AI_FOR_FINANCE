# main.py
# -*- coding: utf-8 -*-
"""
Главный исполняемый файл проекта AI FOR FINANCE.
Объединённая версия всех модулей в одном файле.

Запуск:
    python main.py

Назначение:
- Загрузить переменные окружения (.env)
- Запустить пайплайн RAG (все модули встроены)
- Считать статьи и вопросы, выполнить обработку и сохранить CSV с ответами.

Результат:
  Файл data/knowledge/answers.csv
"""

from __future__ import annotations

import os
import re
import json
import asyncio
import textwrap
import unicodedata
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple, Sequence, Union, Callable

import pandas as pd
from tqdm import tqdm
from tqdm.auto import tqdm as tqdm_auto
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END

from openai import OpenAI, AsyncOpenAI


# ================================================================================================
# КОНСТАНТЫ И ПУТИ ПО УМОЛЧАНИЮ
# ================================================================================================

DEFAULT_TRAIN_PATH = "data/knowledge/train_data.csv"
DEFAULT_CHUNKS_PATH = "data/knowledge/train_chunks.csv"
DEFAULT_QUESTIONS_PATH = "data/knowledge/questions.csv"
DEFAULT_ANSWERS_PATH = "data/knowledge/answers.csv"
DEFAULT_INDEX_DIR = "data/index/faiss"
DEFAULT_INDEX_NAME = "knowledge"
DEFAULT_META_PATH = "data/index/faiss/metadata.json"
DEFAULT_Q_EMB_PATH = "data/index/questions_embeddings.jsonl"


# ================================================================================================
# МОДУЛЬ: DATASET (загрузка датасетов и подготовка чанков)
# ================================================================================================

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _read_csv_robust(path: str) -> pd.DataFrame:
    """Читает CSV в UTF-8 с поддержкой BOM. Бросает FileNotFoundError, если файла нет."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _normalize_str(x: Optional[str]) -> str:
    if x is None:
        return ""
    s = str(x).replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00A0", " ")
    return s.strip()


def _guess_col(df: pd.DataFrame, *candidates: str) -> Optional[str]:
    """
    Возвращает имя первой подходящей колонки из candidates (сравнение без регистра и пробелов).
    """
    norm = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().strip()
        if key in norm:
            return norm[key]
    for c in df.columns:
        low = c.lower().strip()
        for cand in candidates:
            if low.startswith(cand.lower().strip()):
                return c
    return None


def load_knowledge_csv(path: str = DEFAULT_TRAIN_PATH) -> pd.DataFrame:
    """
    Загружает train_data.csv и нормализует колонки:
      - id -> doc_id (str)
      - annotation -> annotation (str)
      - tags -> tags (str)
      - text -> text (str)

    Пустые тексты отбрасываются.
    """
    df = _read_csv_robust(path)

    id_col = _guess_col(df, "id")
    ann_col = _guess_col(df, "annotation")
    tags_col = _guess_col(df, "tags")
    text_col = _guess_col(df, "text")

    required = {"id": id_col, "text": text_col}
    if not all(required.values()):
        raise ValueError(
            f"Ожидались колонки 'id' и 'text' в {path}. Найдено: {list(df.columns)}"
        )

    out = pd.DataFrame(
        {
            "doc_id": df[id_col].astype(str),
            "annotation": df[ann_col] if ann_col else "",
            "tags": df[tags_col] if tags_col else "",
            "text": df[text_col],
        }
    )

    out["annotation"] = out["annotation"].map(_normalize_str)
    out["tags"] = out["tags"].map(_normalize_str)
    out["text"] = out["text"].map(_normalize_str)

    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    return out


_HEADING_RE = re.compile(r"(?m)^##\s*(.+?)\s*$")


def _split_article_by_headings(text: str) -> List[Tuple[str, str]]:
    """
    Делит статью на чанки по заголовкам вида:
      ## Тема чанка (примерный вопрос)
      <текст чанка>

    Возвращает список (title, body).
    Если заголовков нет, весь текст идёт одним чанком с title="Без заголовка".
    """
    if not text or not text.strip():
        return []

    text = _normalize_str(text)
    matches = list(_HEADING_RE.finditer(text))

    chunks: List[Tuple[str, str]] = []

    if not matches:
        body = text.strip()
        if body:
            chunks.append(("Без заголовка", body))
        return chunks

    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            chunks.append((title, body))

    if not chunks:
        chunks.append(("Без заголовка", text.strip()))
    return chunks


def build_chunks_from_headings(knowledge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Преобразует таблицу статей в таблицу чанков.
    Выходные колонки:
      - doc_id (str)
      - chunk_index (int)
      - chunk_id (str) — формат "{doc_id}#{chunk_index}"
      - chunk_title (str)
      - text (str)
      - annotation (str)
      - tags (str)
    """
    rows: List[Dict[str, str]] = []

    for _, row in knowledge_df.iterrows():
        doc_id = str(row["doc_id"])
        annotation = _normalize_str(row.get("annotation", ""))
        tags = _normalize_str(row.get("tags", ""))
        text = _normalize_str(row.get("text", ""))

        pieces = _split_article_by_headings(text)
        for idx, (title, body) in enumerate(pieces):
            rows.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    "chunk_id": f"{doc_id}#{idx}",
                    "chunk_title": title,
                    "text": body,
                    "annotation": annotation,
                    "tags": tags,
                }
            )

    chunks_df = pd.DataFrame(rows)
    if not chunks_df.empty:
        chunks_df = chunks_df[chunks_df["text"].map(lambda s: bool(_normalize_str(s)))]

    chunks_df = chunks_df.reset_index(drop=True)
    return chunks_df


def save_chunks_csv(chunks_df: pd.DataFrame, out_path: str = DEFAULT_CHUNKS_PATH) -> str:
    """Сохраняет таблицу чанков в CSV с UTF-8 BOM (удобно для Excel/Windows)."""
    _ensure_dir(out_path)
    chunks_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def get_or_build_chunks(
    knowledge_csv_path: str = DEFAULT_TRAIN_PATH,
    chunks_csv_path: str = DEFAULT_CHUNKS_PATH,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """
    Возвращает готовую таблицу чанков.
    Если файла с чанками нет или он старее исходного train_data.csv — пересобирает.
    Если force_rebuild=True — всегда пересобирает.
    """
    need_build = force_rebuild or not os.path.exists(chunks_csv_path)

    if not need_build:
        try:
            src_mtime = os.path.getmtime(knowledge_csv_path)
            dst_mtime = os.path.getmtime(chunks_csv_path)
            if dst_mtime < src_mtime:
                need_build = True
        except OSError:
            need_build = True

    if need_build:
        knowledge_df = load_knowledge_csv(knowledge_csv_path)
        chunks_df = build_chunks_from_headings(knowledge_df)
        save_chunks_csv(chunks_df, chunks_csv_path)
        return chunks_df

    return _read_csv_robust(chunks_csv_path)


def load_questions_csv(path: str = DEFAULT_QUESTIONS_PATH) -> pd.DataFrame:
    """
    Загружает questions.csv и нормализует колонки:
      - "ID вопроса" -> question_id (str)
      - "Вопрос"     -> question (str)
    Допускается вариативность заголовков (с учётом регистра/пробелов).
    """
    df = _read_csv_robust(path)

    id_col = _guess_col(df, "id вопроса", "id", "ид вопроса")
    q_col = _guess_col(df, "вопрос", "question", "текст вопроса")

    if not id_col or not q_col:
        raise ValueError(
            f"Ожидались колонки 'ID вопроса' и 'Вопрос' в {path}. Найдено: {list(df.columns)}"
        )

    out = pd.DataFrame(
        {
            "question_id": df[id_col].astype(str),
            "question": df[q_col].map(_normalize_str),
        }
    )

    out = out[out["question"].str.len() > 0].reset_index(drop=True)
    return out


# ================================================================================================
# МОДУЛЬ: TEXT_PREPROCESS (очистка и предобработка текста)
# ================================================================================================

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")

_POLITE_PREFIXES = [
    r"подскажите(?:,| пожалуйста)?",
    r"скажите(?:,| пожалуйста)?",
    r"пожалуйста",
    r"не подскажете(?:,| пожалуйста)?",
    r"интересует(?:,)?",
    r"хотел[аи]? бы узнать(?:,)?",
    r"можно ли",
    r"верно ли,? что",
]
_POLITE_START_RE = re.compile(rf"^((?:{'|'.join(_POLITE_PREFIXES)})(?:\s+|$))+",
                              flags=re.IGNORECASE)


def normalize_text(text: Optional[str]) -> str:
    """
    Мягкая нормализация:
    - NFC-нормализация Unicode
    - замена неразрывных пробелов/табов
    - снятие HTML-тегов, разворачивание markdown-ссылок [текст](url) -> текст
    - снятие инлайн-кода: `код` -> код
    - схлопывание множественных пробелов и переводов строк
    - подчистка пробелов на концах строк
    """
    if not text:
        return ""
    s = str(text)

    s = unicodedata.normalize("NFC", s)

    s = _HTML_TAG_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _CODE_SPAN_RE.sub(r"\1", s)

    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00A0", " ").replace("\t", " ")

    s = _TRAILING_SPACE_RE.sub("\n", s)

    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _MULTI_NL_RE.sub("\n\n", s)

    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", s)

    return s.strip()


def _canonicalize_punctuation(s: str) -> str:
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = s.replace("«", '"').replace("»", '"').replace(""", '"').replace(""", '"').replace("'", "'")
    s = re.sub(r"\s*%\s*", "%", s)
    s = re.sub(r"\s+([,.:;!?])", r"\1", s)
    s = re.sub(r"([,.:;!?])([^\s])", r"\1 \2", s)
    return s


def _canonicalize_currencies(s: str) -> str:
    s = re.sub(r"\b(руб(?:\.|лей|ль)?|р\.?|RUB|₽)\b", "рублей", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(USD|\$|долл?\.?)\b", "долларов", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(EUR|евро)\b", "евро", s, flags=re.IGNORECASE)
    return s


def _canonicalize_numbers(s: str) -> str:
    s = s.replace("\u202F", " ")
    s = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", s)
    return s


def clean_for_embedding(text: Optional[str]) -> str:
    """
    Дополнительная "аккуратная" нормализация для эмбеддингов:
    - типографика/пунктуация
    - унификация валют и процентов
    - лёгкая нормализация чисел
    """
    s = normalize_text(text)
    if not s:
        return ""
    s = _canonicalize_punctuation(s)
    s = _canonicalize_currencies(s)
    s = _canonicalize_numbers(s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _MULTI_NL_RE.sub("\n\n", s)
    return s.strip()


def _strip_politeness_prefix(q: str) -> str:
    return _POLITE_START_RE.sub("", q).strip(",;: ").strip()


def _trim_chars(s: str, max_chars: Optional[int]) -> str:
    if not max_chars or max_chars <= 0 or len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    cut = re.sub(r"\s+\S*$", "", cut)
    return cut


def compose_chunk_text(
    chunk_title: str,
    body: str,
    annotation: str = "",
    include_title: bool = True,
    include_annotation: bool = False,
) -> str:
    """
    Собирает итоговый текст чанка для эмбеддинга:
    [Заголовок]\n\n[Аннотация]\n\n[Тело]
    """
    parts: List[str] = []
    if include_title and chunk_title:
        parts.append(clean_for_embedding(chunk_title))
    if include_annotation and annotation:
        parts.append(clean_for_embedding(annotation))
    parts.append(clean_for_embedding(body))
    text = "\n\n".join([p for p in parts if p])
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def preprocess_chunks_df(
    chunks_df: pd.DataFrame,
    include_title: bool = True,
    include_annotation: bool = False,
    lowercase: bool = False,
    max_chars: Optional[int] = None,
) -> pd.DataFrame:
    """
    Готовит DF чанков:
      - text_clean: очищенное тело
      - title_clean: очищенный заголовок
      - text_for_embedding: финальный текст для эмбеддинга (заголовок/аннотация/тело)
    """
    if chunks_df.empty:
        return chunks_df.assign(
            title_clean=[],
            text_clean=[],
            text_for_embedding=[],
        )

    df = chunks_df.copy()

    df["title_clean"] = df.get("chunk_title", "").map(clean_for_embedding)
    df["text_clean"] = df["text"].map(clean_for_embedding)
    ann_col = "annotation" if "annotation" in df.columns else None

    def _compose_row(row) -> str:
        title = row.get("title_clean", "")
        body = row.get("text_clean", "")
        ann = clean_for_embedding(row.get(ann_col, "")) if ann_col else ""
        text = compose_chunk_text(
            chunk_title=title,
            body=body,
            annotation=ann,
            include_title=include_title,
            include_annotation=include_annotation,
        )
        if lowercase:
            text = text.lower()
        return _trim_chars(text, max_chars)

    df["text_for_embedding"] = df.apply(_compose_row, axis=1)

    df = df[df["text_for_embedding"].map(bool)].reset_index(drop=True)
    return df


def preprocess_questions_df(
    questions_df: pd.DataFrame,
    lowercase: bool = False,
    max_chars: Optional[int] = 512,
) -> pd.DataFrame:
    """
    Готовит DF вопросов:
      - question_clean: базовая очистка + снятие вежливых вступлений
      - question_for_embedding: Финальный текст для эмбеддинга
    """
    if questions_df.empty:
        return questions_df.assign(
            question_clean=[],
            question_for_embedding=[],
        )

    df = questions_df.copy()

    def _prep_question(q: str) -> str:
        q = normalize_text(q)
        q = _strip_politeness_prefix(q)
        q = clean_for_embedding(q)
        q = q.strip(" -–—·•*;")
        if not re.search(r"[.?!]$", q) and re.search(r"\b(как|что|когда|где|почему|зачем|ли)\b", q, re.IGNORECASE):
            q = q + "?"
        if lowercase:
            q = q.lower()
        return _trim_chars(q, max_chars)

    df["question_clean"] = df["question"].map(_prep_question)
    df["question_for_embedding"] = df["question_clean"]

    df = df[df["question_for_embedding"].map(bool)].reset_index(drop=True)
    return df


# ================================================================================================
# МОДУЛЬ: EMBEDDINGS (эмбеддинги и FAISS-индекс)
# ================================================================================================

def _read_env(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Чтение переменных окружения/ .env.
    """
    val = os.getenv(name)
    return val if (val is not None and str(val).strip() != "") else default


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

    if base_url:
        embedder = OpenAIEmbeddings(model=model, api_key=api_key, base_url=base_url)
    else:
        embedder = OpenAIEmbeddings(model=model, api_key=api_key)

    return embedder


def _docs_from_chunks_df(chunks_df: pd.DataFrame) -> List[Document]:
    """
    Преобразует DataFrame чанков в список LangChain Document.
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


def build_faiss_from_chunks(
    chunks_df: pd.DataFrame,
    embedder: Optional[OpenAIEmbeddings] = None,
    batch_size: int = 32,
    max_chunk_chars: int = 3000,
    sleep: float = 0.5,
) -> FAISS:
    """
    Строит FAISS-индекс по чанкам, отправляя тексты батчами.
    """
    if chunks_df.empty:
        raise ValueError("Пустой DataFrame чанков — нечего индексировать.")

    embedder = embedder or create_embedder_from_env()
    docs = _docs_from_chunks_df(chunks_df)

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

    vectordb = FAISS.from_embeddings(zip(texts, all_embeddings), embedder, metadatas=metas)
    return vectordb


def save_faiss_local(
    vectordb: FAISS,
    index_dir: str = DEFAULT_INDEX_DIR,
    index_name: str = DEFAULT_INDEX_NAME,
    meta: Optional[Dict] = None,
) -> Tuple[str, str]:
    """
    Сохраняет FAISS локально + метаинформацию.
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


def embed_texts_batch(
    texts: List[str],
    embedder: OpenAIEmbeddings,
    batch_size: int = 32,
    max_chunk_chars: int = 3000,
    sleep: float = 0.5,
) -> List[List[float]]:
    all_embeddings: List[List[float]] = []

    for i in tqdm_auto(range(0, len(texts), batch_size), desc="Embedding texts"):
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
    Возвращает DataFrame с добавленной колонкой эмбеддингов.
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
    Сохраняет эмбеддинги вопросов в JSONL.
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


# ================================================================================================
# МОДУЛЬ: RETRIEVER (поиск релевантных чанков в FAISS)
# ================================================================================================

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

    def embed_query(self, query: str) -> List[float]:
        """Эмбеддинг для запроса (одна строка)."""
        q = clean_for_embedding(query)
        return self.embedder.embed_query(q)

    @staticmethod
    def _doc_to_row(doc: Document, score: Optional[float] = None) -> Dict:
        """Преобразовать LangChain Document в словарь."""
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
        """
        qtext = clean_for_embedding(query).strip()
        if not qtext:
            return []

        if use_mmr:
            docs = self.vectordb.max_marginal_relevance_search(
                qtext, k=top_k, fetch_k=max(fetch_k, top_k), lambda_mult=lambda_mult
            )
            return [self._doc_to_row(d, None) for d in docs]

        docs_scores = self.vectordb.similarity_search_with_score(qtext, k=top_k)
        rows: List[Dict] = []
        for d, dist in docs_scores:
            if return_scores and dist is not None:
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
        Поиск релевантных чанков по готовому вектору.
        """
        if hasattr(self.vectordb, "similarity_search_by_vector_with_relevance_scores"):
            pairs = self.vectordb.similarity_search_by_vector_with_relevance_scores(query_vec, k=top_k)
            return [self._doc_to_row(d, float(score)) for d, score in pairs]
        docs = self.vectordb.similarity_search_by_vector(query_vec, k=top_k)
        return [self._doc_to_row(d, None) for d in docs]

    @staticmethod
    def build_context(chunks: List[Dict], max_chars: int = 4000) -> str:
        """
        Формирует компактный контекст для промпта из списка чанков.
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
            ctx = ctx[:max_chars]
            last_space = ctx.rfind(" ")
            if last_space > 0:
                ctx = ctx[:last_space]
        return ctx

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
        Поиск по строке + сборка контекста.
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


def build_retriever_node(
    retriever: Retriever,
    top_k: int = 6,
    mmr: bool = True,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
    context_max_chars: int = 4000,
) -> Callable[[Dict], Dict]:
    """
    Узел для использования в langgraph.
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


# ================================================================================================
# МОДУЛЬ: GENERATOR (генерация ответов LLM)
# ================================================================================================

def _clip_chars(s: str, max_chars: Optional[int]) -> str:
    if not s or not max_chars or len(s) <= max_chars:
        return s or ""
    cut = s[:max_chars]
    last = max(cut.rfind("\n"), cut.rfind(" "))
    return cut[: last if last > 0 else len(cut)]


def _maybe_join_context(
    context: Union[str, Sequence[str], Sequence[Dict]],
    max_chars: Optional[int] = None,
) -> str:
    if isinstance(context, str):
        ctx = context
    else:
        parts: List[str] = []
        for i, item in enumerate(context, 1):
            if isinstance(item, dict):
                title = (item.get("chunk_title") or "").strip()
                body = (item.get("text") or "").strip()
                header = f"{i}) {title}\n" if title else f"{i}) "
                if body:
                    parts.append(header + body)
            else:
                txt = str(item).strip()
                if txt:
                    parts.append(f"{i}) " + txt)
        ctx = "\n\n".join(parts)
    ctx = normalize_text(ctx)
    return _clip_chars(ctx, max_chars)


def _strip_boilerplate(answer: str) -> str:
    s = answer.strip()
    for pref in ("Ответ:", "Решение:", "Итог:", "Вывод:"):
        if s.lower().startswith(pref.lower()):
            s = s[len(pref):].strip()
    return "\n".join([line.rstrip() for line in s.splitlines()]).strip()


class LLMClient:
    """
    Обертка над OpenAI Chat Completions API (sync + async).
    """

    DEFAULT_SYSTEM_PROMPT = textwrap.dedent("""
        Ты — AI-ассистент банка. Отвечай строго на основе переданного контекста из базы знаний.
        Если информации недостаточно для точного ответа, напиши: «Недостаточно данных в базе знаний для точного ответа.»
        Правила:
        1) Не придумывай фактов и не ссылайся на внешние источники.
        2) Пиши по-русски, кратко и ясно (3–6 предложений), без «воды».
        3) Если контекст содержит конкретные условия/сроки/формулы — укажи их.
        4) Не цитируй заголовки и не перечисляй пункты — выдай связный ответ.
    """).strip()

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_context_chars: int = 8000,
    ) -> None:
        self.base_url = base_url or _read_env("BASE_URL")
        self.api_key = api_key or _read_env("LLM_API_KEY")
        self.model = model or _read_env("LLM_MODEL")

        if not self.api_key or not self.model:
            raise RuntimeError("Не заданы LLM_API_KEY / LLM_MODEL в окружении (.env).")

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)
        self.async_client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)
        self.max_context_chars = max_context_chars

    def _build_messages(
        self,
        question: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
        system_prompt: Optional[str] = None,
        extra_instructions: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        sys = (system_prompt or self.DEFAULT_SYSTEM_PROMPT).strip()
        ctx = _maybe_join_context(context, max_chars=self.max_context_chars)
        q = clean_for_embedding(question)

        user = textwrap.dedent(f"""
            Вопрос:
            {q}

            Контекст из базы знаний (используй только эти факты):
            <context>
            {ctx}
            </context>

            Инструкция по формату:
            • Дай один законченный ответ для клиента банка, 3–6 предложений.
            • Если контекст не содержит достаточной информации — напиши фразу про недостаточность данных.
        """).strip()

        if extra_instructions:
            user += "\n\nДополнительные указания:\n" + extra_instructions.strip()

        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    def _call_chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 350, n: int = 1) -> List[str]:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens, n=n
        )
        answers: List[str] = []
        for ch in resp.choices:
            txt = (ch.message.content or "").strip()
            if txt:
                answers.append(_strip_boilerplate(txt))
        return answers

    def generate_candidates(
        self,
        question: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
        n: int = 3,
        temperatures: Sequence[float] = (0.2, 0.3, 0.5),
        max_tokens: int = 350,
    ) -> List[str]:
        if n <= 0:
            return []
        temps = list(temperatures)
        while len(temps) < n:
            temps.append(temps[-1])
        messages = self._build_messages(question, context)
        results: List[str] = []
        for i in range(n):
            answers = self._call_chat(messages, temperature=float(temps[i]), max_tokens=max_tokens, n=1)
            if answers:
                results.append(answers[0])
        if not results:
            results = ["Недостаточно данных в базе знаний для точного ответа."]
        return results

    async def async_generate_candidates(
        self,
        question: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
        n: int = 3,
        temperatures: Sequence[float] = (0.2, 0.3, 0.5),
        max_tokens: int = 350,
    ) -> List[str]:
        """
        Асинхронная версия: все запросы к LLM идут параллельно.
        """
        messages = self._build_messages(question, context)
        temps = list(temperatures)
        while len(temps) < n:
            temps.append(temps[-1])

        async def one_call(temp: float) -> str:
            try:
                resp = await self.async_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=float(temp),
                    max_tokens=max_tokens,
                )
                txt = (resp.choices[0].message.content or "").strip()
                return _strip_boilerplate(txt)
            except Exception as e:
                return f"[Ошибка генерации: {e}]"

        tasks = [one_call(t) for t in temps[:n]]
        results = await asyncio.gather(*tasks)
        answers = [r for r in results if isinstance(r, str) and r.strip()]
        return answers or ["Недостаточно данных в базе знаний для точного ответа."]


async def generate_answers_async_for_questions(
    llm_client: LLMClient,
    questions_contexts: List[tuple[str, str]],
    n: int = 3,
) -> List[List[str]]:
    """
    Принимает список (вопрос, контекст) и возвращает список списков кандидатов.
    """
    async def one(q, ctx):
        return await llm_client.async_generate_candidates(q, ctx, n=n)
    tasks = [one(q, ctx) for q, ctx in questions_contexts]
    return await asyncio.gather(*tasks)


def build_generator_node(
    llm_client: LLMClient,
    n: int = 3,
    temperatures: Sequence[float] = (0.2, 0.3, 0.5),
    context_key: str = "context",
    question_key: str = "question",
    out_key: str = "candidates",
    max_tokens: int = 350,
) -> callable:
    """
    Узел для интеграции LLMClient в LangGraph пайплайн.
    """
    def node(state: Dict) -> Dict:
        question = state.get(question_key, "")
        context = state.get(context_key, "")

        try:
            candidates = llm_client.generate_candidates(
                question=question,
                context=context,
                n=n,
                temperatures=temperatures,
                max_tokens=max_tokens,
            )
        except Exception as e:
            print(f"[WARN] Ошибка в build_generator_node: {e}")
            candidates = ["Недостаточно данных в базе знаний для точного ответа."]

        out = dict(state)
        out[out_key] = candidates
        return out

    return node


# ================================================================================================
# МОДУЛЬ: SELECTOR (выбор лучшего ответа из кандидатов)
# ================================================================================================

_PUNCT_RE = re.compile(r"[^\w%.,:;!?№/+-]+", flags=re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_QUOTE_RE = re.compile(r"[«""\"']")
_NUMBER_RE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?\s*%?)")

_RU_STOPWORDS = {
    "и", "в", "во", "на", "по", "к", "ко", "от", "до", "при", "с", "со", "за", "для",
    "из", "у", "о", "об", "обо", "это", "как", "что", "кто", "где", "когда", "ли",
    "из-за", "над", "под", "между", "или", "а", "но", "же", "бы", "не", "ни", "то",
    "так", "также", "такой", "таким", "такая", "такие", "данный", "данная", "дано",
    "есть", "будет", "может", "можно", "нужно", "следует",
}


def _tokenize(text: str) -> List[str]:
    """Грубая токенизация."""
    t = normalize_text(text)
    t = t.lower().replace("ё", "е")
    t = _PUNCT_RE.sub(" ", t)
    toks = [w for w in t.split() if w and w not in _RU_STOPWORDS]
    return toks


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _count_sentences(text: str) -> int:
    if not text.strip():
        return 0
    return len([s for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()])


def _extract_numbers(text: str) -> List[str]:
    """Возвращает канонические числовые фрагменты."""
    nums = []
    for m in _NUMBER_RE.finditer(text):
        n = m.group(1).strip()
        n = n.replace(" ", "").replace("\u202f", "")
        n = n.replace(",", ".")
        if n.endswith("%"):
            nums.append(n)
        else:
            nums.append(n)
    return nums


def _quoted_fragments(text: str) -> List[str]:
    """Извлекает фразы в кавычках."""
    frags: List[str] = []
    s = text
    idxs = [m.start() for m in _QUOTE_RE.finditer(s)]
    if len(idxs) < 2:
        return frags
    for i in range(0, len(idxs) - 1, 2):
        frag = s[idxs[i] + 1 : idxs[i + 1]].strip()
        if len(frag) >= 3:
            frags.append(frag)
    return frags


def _safe_json_from_text(txt: str) -> Optional[dict]:
    """Робастный парсер JSON из ответа судьи."""
    txt = txt.strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.IGNORECASE | re.MULTILINE)
    try:
        return json.loads(txt)
    except Exception:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(txt[start : end + 1])
        except Exception:
            return None
    return None


def _join_context(
    context: Union[str, Sequence[str], Sequence[Dict]],
    max_chars: Optional[int] = 12000,
) -> str:
    """Объединяем контекст в одну строку."""
    if isinstance(context, str):
        s = context
    else:
        parts: List[str] = []
        for i, item in enumerate(context, 1):
            if isinstance(item, dict):
                title = (item.get("chunk_title") or "").strip()
                body = (item.get("text") or "").strip()
                head = f"{i}) {title}\n" if title else f"{i}) "
                if body:
                    parts.append(head + body)
            else:
                txt = str(item).strip()
                if txt:
                    parts.append(f"{i}) " + txt)
        s = "\n\n".join(parts)
    s = normalize_text(s)
    if max_chars and len(s) > max_chars:
        s = s[:max_chars]
        last = max(s.rfind("\n"), s.rfind(" "))
        s = s[: last if last > 0 else len(s)]
    return s


class _Judge:
    """
    Узкоспециализированный клиент для оценки ответа (LLM-as-a-judge).
    """

    SYSTEM = (
        "Ты — строгий судья качества ответа банковского ассистента. "
        "Оцени ответ ТОЛЬКО по данному контексту. Не добавляй фактов."
    )

    PROMPT = textwrap.dedent(
        """
        Твоя задача — оценить один кандидат ответа на вопрос клиента по предоставленному контексту.
        Дай оценку и верни строго JSON со следующими полями:
        {{
          "groundedness": 0..5,
          "relevance": 0..5,
          "completeness": 0..5,
          "clarity": 0..5,
          "numeric_consistency": 0..5,
          "length_ok": true/false,
          "final_score": 0..10,
          "justification": "кратко, в 1–2 предложениях"
        }}

        Вопрос:
        {question}

        Контекст (используй ТОЛЬКО его):
        <context>
        {context}
        </context>

        Кандидат ответа:
        <answer>
        {answer}
        </answer>

        Требования:
        - Если в ответе есть числа, которых нет в контексте — снижай groundedness и numeric_consistency.
        - Не добавляй ничего, кроме JSON.
        """
    ).strip()

    def __init__(self) -> None:
        base_url = _read_env("BASE_URL")
        api_key = _read_env("LLM_API_KEY")
        model = _read_env("JUDGE_MODEL", _read_env("LLM_MODEL"))
        if not api_key or not model:
            raise RuntimeError("Отсутствуют LLM_API_KEY/LLM_MODEL для судьи.")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def evaluate(self, question: str, context: str, answer: str) -> Optional[dict]:
        messages = [
            {"role": "system", "content": self.SYSTEM},
            {
                "role": "user",
                "content": self.PROMPT.format(question=question, context=context, answer=answer),
            },
        ]
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=300,
                n=1,
            )
            txt = (resp.choices[0].message.content or "").strip()
            data = _safe_json_from_text(txt)
            return data
        except Exception:
            return None


def _heuristic_scores(question: str, context: str, answer: str) -> Dict[str, float]:
    """
    Возвращает набор нормированных метрик в [0..1].
    """
    q_toks = _tokenize(question)
    a_toks = _tokenize(answer)
    c_toks = _tokenize(context)

    relevance = _jaccard(q_toks, a_toks)
    coverage = _jaccard(a_toks, c_toks)

    n_sent = _count_sentences(answer)
    if n_sent == 0:
        length_score = 0.0
    elif 3 <= n_sent <= 6:
        length_score = 1.0
    elif n_sent == 2 or n_sent == 7:
        length_score = 0.7
    elif n_sent == 1 or n_sent == 8:
        length_score = 0.5
    else:
        length_score = 0.3

    nums_a = set(_extract_numbers(answer))
    nums_c = set(_extract_numbers(context))
    if not nums_a:
        numeric = 1.0
    else:
        missing = [x for x in nums_a if x not in nums_c]
        numeric = max(0.0, 1.0 - (len(missing) / max(1, len(nums_a))))

    quotes = _quoted_fragments(answer)
    if not quotes:
        quotes_score = 1.0
    else:
        ok = sum(1 for q in quotes if q in context)
        quotes_score = ok / float(len(quotes)) if quotes else 1.0

    weights = {
        "relevance": 0.30,
        "coverage": 0.30,
        "length": 0.15,
        "numeric": 0.20,
        "quotes": 0.05,
    }
    heuristic = (
        relevance * weights["relevance"]
        + coverage * weights["coverage"]
        + length_score * weights["length"]
        + numeric * weights["numeric"]
        + quotes_score * weights["quotes"]
    )

    return {
        "relevance": round(relevance, 4),
        "coverage": round(coverage, 4),
        "length": round(length_score, 4),
        "numeric": round(numeric, 4),
        "quotes": round(quotes_score, 4),
        "heuristic_score": round(heuristic, 4),
        "sentences": float(n_sent),
        "numbers_in_answer": float(len(nums_a)),
        "numbers_missing": float(len(nums_a - nums_c)),
        "quotes_count": float(len(quotes)),
    }


class AnswerSelector:
    """
    Выбирает лучший ответ из списка кандидатов.
    """

    def __init__(
        self,
        use_llm_judge: bool = True,
        llm_weight: float = 0.6,
        heuristic_weight: float = 0.4,
    ) -> None:
        self.use_llm_judge = use_llm_judge
        self.llm_weight = llm_weight
        self.heuristic_weight = heuristic_weight
        self._judge: Optional[_Judge] = None
        if self.use_llm_judge:
            try:
                self._judge = _Judge()
            except Exception:
                self._judge = None
                self.use_llm_judge = False

    def score(
        self,
        question: str,
        answer: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
    ) -> Dict:
        """
        Оценивает один ответ: эвристика + (по возможности) LLM‑судья.
        """
        ctx = _join_context(context)
        h = _heuristic_scores(question, ctx, answer)

        llm_score_norm: Optional[float] = None
        llm_raw: Optional[Dict] = None
        if self.use_llm_judge and self._judge is not None:
            data = self._judge.evaluate(question=question, context=ctx, answer=answer) or {}
            llm_raw = data or {}
            try:
                fs = float(data.get("final_score", 0.0))
                llm_score_norm = max(0.0, min(1.0, fs / 10.0))
            except Exception:
                llm_score_norm = None

        if llm_score_norm is None:
            final = h["heuristic_score"]
        else:
            final = self.llm_weight * llm_score_norm + self.heuristic_weight * h["heuristic_score"]

        return {
            "answer": answer,
            "heuristics": h,
            "llm_judge": llm_raw,
            "llm_score": llm_score_norm,
            "final_score": round(float(final), 4),
        }

    def pick_best(
        self,
        question: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
        candidates: Sequence[str],
    ) -> Dict:
        """
        Возвращает лучший ответ и диагностику.
        """
        if not candidates:
            return {
                "answer": "Недостаточно данных в базе знаний для точного ответа.",
                "index": -1,
                "final_score": 0.0,
                "scores": [],
                "context_excerpt": _join_context(context, max_chars=1000),
            }

        scores: List[Dict] = []
        for cand in candidates:
            scores.append(self.score(question, cand, context))

        best_idx, best = max(enumerate(scores), key=lambda x: x[1]["final_score"])

        tied = [i for i, s in enumerate(scores) if s["final_score"] == best["final_score"]]
        if len(tied) > 1:
            def tie_key(i: int):
                h = scores[i]["heuristics"]
                return (h["numeric"], h["coverage"], h["length"])
            best_idx = max(tied, key=tie_key)
            best = scores[best_idx]

        return {
            "answer": best["answer"],
            "index": best_idx,
            "final_score": best["final_score"],
            "scores": scores,
            "context_excerpt": _join_context(context, max_chars=1000),
        }


def build_selector_node(
    selector: Optional[AnswerSelector] = None,
    question_key: str = "question",
    candidates_key: str = "candidates",
    context_key: str = "context",
    out_key: str = "selected",
) -> callable:
    """
    Узел для графа.
    """
    sel = selector or AnswerSelector(use_llm_judge=True)

    def node(state: Dict) -> Dict:
        question = state.get(question_key, "")
        candidates = state.get(candidates_key, []) or []
        context = state.get(context_key, "")
        result = sel.pick_best(question=question, context=context, candidates=candidates)
        out = dict(state)
        out[out_key] = result
        out["answer"] = result["answer"]
        return out

    return node


# ================================================================================================
# МОДУЛЬ: PIPELINE (сборный конвейер RAG)
# ================================================================================================

DEFAULTS = {
    "train_csv": DEFAULT_TRAIN_PATH,
    "chunks_csv": DEFAULT_CHUNKS_PATH,
    "questions_csv": DEFAULT_QUESTIONS_PATH,
    "answers_csv": DEFAULT_ANSWERS_PATH,
    "index_dir": DEFAULT_INDEX_DIR,
    "index_name": DEFAULT_INDEX_NAME,
}


def _build_graph(
    retriever: Retriever,
    llm: LLMClient,
    selector: AnswerSelector,
    *,
    retrieval_cfg: Dict,
    generation_cfg: Dict,
) -> StateGraph:
    """
    Собираем граф из трёх узлов: retrieve -> generate -> select.
    """
    n_retrieve = build_retriever_node(
        retriever=retriever,
        top_k=retrieval_cfg.get("top_k", 6),
        mmr=retrieval_cfg.get("mmr", True),
        fetch_k=retrieval_cfg.get("fetch_k", 20),
        lambda_mult=retrieval_cfg.get("lambda_mult", 0.5),
        context_max_chars=retrieval_cfg.get("context_max_chars", 4000),
    )
    n_generate = build_generator_node(
        llm_client=llm,
        n=generation_cfg.get("n", 3),
        temperatures=generation_cfg.get("temperatures", (0.2, 0.3, 0.5)),
        max_tokens=generation_cfg.get("max_tokens", 350),
        context_key="context",
        question_key="question",
        out_key="candidates",
    )
    n_select = build_selector_node(
        selector=selector,
        question_key="question",
        candidates_key="candidates",
        context_key="context",
        out_key="selected",
    )

    graph = StateGraph(dict)
    graph.add_node("retrieve", n_retrieve)
    graph.add_node("generate", n_generate)
    graph.add_node("select", n_select)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "select")
    graph.add_edge("select", END)
    return graph.compile()


def run_pipeline(
    paths: Optional[Dict] = None,
    params: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Выполняет полный конвейер и возвращает DataFrame с ответами.
    """
    paths = {**DEFAULTS, **(paths or {})}
    params = params or {}

    preprocess_cfg = {
        "include_title": True,
        "include_annotation": False,
        "lowercase": False,
        "max_chars": 4000,
        **params.get("preprocess", {}),
    }
    retrieval_cfg = {
        "top_k": 6,
        "mmr": True,
        "fetch_k": 20,
        "lambda_mult": 0.5,
        "context_max_chars": 4000,
        "use_question_embeddings": True,
        **params.get("retrieval", {}),
    }
    generation_cfg = {
        "n": 3,
        "temperatures": (0.2, 0.3, 0.5),
        "max_tokens": 350,
        **params.get("generation", {}),
    }
    selection_cfg = {
        "use_llm_judge": True,
        **params.get("selection", {}),
    }
    force_rebuild_chunks = bool(params.get("force_rebuild_chunks", False))
    force_rebuild_index = bool(params.get("force_rebuild_index", False))
    include_debug = bool(params.get("include_debug", False))

    # --- 1) Загрузка/подготовка базы знаний и чанков ---
    knowledge_df = load_knowledge_csv(paths["train_csv"])
    chunks_df = get_or_build_chunks(
        knowledge_csv_path=paths["train_csv"],
        chunks_csv_path=paths["chunks_csv"],
        force_rebuild=force_rebuild_chunks,
    )
    chunks_df = preprocess_chunks_df(
        chunks_df,
        include_title=preprocess_cfg["include_title"],
        include_annotation=preprocess_cfg["include_annotation"],
        lowercase=preprocess_cfg["lowercase"],
        max_chars=preprocess_cfg["max_chars"],
    )

    # --- 2) Построение/загрузка FAISS индекса ---
    embedder = create_embedder_from_env()
    vectordb = build_or_load_faiss(
        chunks_df=chunks_df,
        index_dir=paths["index_dir"],
        index_name=paths["index_name"],
        force_rebuild=force_rebuild_index,
        embedder=embedder,
    )
    retr = Retriever(vectordb=vectordb, embedder=embedder, auto_load=False)

    # --- 3) LLM для генерации и селектор для выбора ---
    llm = LLMClient()
    selector = AnswerSelector(use_llm_judge=selection_cfg["use_llm_judge"])

    # --- 4) Вопросы ---
    questions_df = load_questions_csv(paths["questions_csv"])
    questions_df = preprocess_questions_df(questions_df)

    if retrieval_cfg.get("use_question_embeddings", True):
        questions_df = embed_questions_df(questions_df, embedder=embedder)

    # --- 5) Прогон по всем вопросам ---
    print("[INFO] Извлечение контекста для вопросов...")
    questions_contexts = []
    for _, row in tqdm(questions_df.iterrows(), total=len(questions_df), desc="Preparing contexts"):
        qtext = str(row["question"])
        chunks, context = retr.retrieve_for_question(
            qtext,
            top_k=retrieval_cfg.get("top_k", 5),
            mmr=retrieval_cfg.get("mmr", True),
        )
        questions_contexts.append((qtext, chunks))

    print("[INFO] Асинхронная генерация ответов LLM...")
    async def generate_all():
        return await generate_answers_async_for_questions(
            llm_client=llm,
            questions_contexts=questions_contexts,
            n=generation_cfg.get("n", 3),
        )

    answers_list = asyncio.run(generate_all())

    print("[INFO] Формирование финальных ответов без селектора...")
    rows = []
    for (qid, row), candidates in zip(questions_df.iterrows(), answers_list):
        if candidates and isinstance(candidates, list):
            answer_text = candidates[0].strip()
        else:
            answer_text = "Недостаточно данных в базе знаний для точного ответа."

        rows.append({
            "ID вопроса": row["question_id"],
            "Ответ": answer_text,
        })

    answers_df = pd.DataFrame(rows)

    # print("[INFO] Выбор лучших ответов с помощью селектора...")
    # rows = []
    # for (qid, row), candidates in zip(questions_df.iterrows(), answers_list):
    #     question_text = row["question"]
    #     chunks, context = retr.retrieve_for_question(
    #         question_text,
    #         top_k=retrieval_cfg.get("top_k", 5),
    #         mmr=retrieval_cfg.get("mmr", True),
    #     )

    #     try:
    #         # Оценка всех кандидатов и выбор лучшего
    #         result = selector.pick_best(
    #             question=question_text,
    #             context=context,
    #             candidates=candidates,
    #         )
    #         answer_text = result["answer"]
    #         final_score = result.get("final_score", 0.0)
    #     except Exception as e:
    #         print(f"[WARN] Ошибка при выборе ответа: {e}")
    #         answer_text = "Недостаточно данных в базе знаний для точного ответа."
    #         final_score = 0.0

    #     rows.append({
    #         "ID вопроса": row["question_id"],
    #         "Ответ": answer_text,
    #         "Оценка": final_score,
    #     })

    # answers_df = pd.DataFrame(rows)
    

    # --- 6) Сохранение результата ---
    _ensure_dir(paths["answers_csv"])
    answers_df.to_csv(paths["answers_csv"], index=False, encoding="utf-8-sig")
    return answers_df




# ================================================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ================================================================================================

def main():
    """
    Главная точка входа программы.
    """
    # ------------------ 1. Загрузка .env ------------------ #
    env_path = Path(".env")
    if env_path.exists():
        load_dotenv(env_path)
        print("[INFO] Переменные окружения загружены из .env")
    else:
        print("[WARN] Файл .env не найден. Используются переменные окружения из системы.")

    # ------------------ 2. Запуск пайплайна ------------------ #
    print("[INFO] Запуск RAG-конвейера: загрузка базы знаний, построение индекса, генерация ответов...")
    answers_df = run_pipeline()

    # ------------------ 3. Вывод результата ------------------ #
    out_path = "data/knowledge/answers.csv"
    if os.path.exists(out_path):
        print(f"\n✅ Готово! Файл с ответами сохранён: {out_path}")
    else:
        print("\n⚠️ Предупреждение: файл ответов не найден, проверьте пайплайн.")

    print(f"Всего обработано вопросов: {len(answers_df)}")
    print(answers_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()