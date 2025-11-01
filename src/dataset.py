# src/dataset.py
# -*- coding: utf-8 -*-
"""
Загрузка датасетов и подготовка чанков из статей.

Функционал:
- load_knowledge_csv: загрузка train_data.csv
- build_chunks_from_headings: разбиение статей по заголовкам формата "## Тема чанка"
- save_chunks_csv: сохранение результата разбиения в отдельный CSV
- get_or_build_chunks: удобный помощник — вернуть готовые чанки, при необходимости пересобрать файл
- load_questions_csv: загрузка questions.csv (колонки "ID вопроса", "Вопрос")

Выходной файл с чанками по умолчанию: data/knowledge/train_chunks.csv
"""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


# Пути по умолчанию (могут быть переопределены вызовом функций)
DEFAULT_TRAIN_PATH = "data/knowledge/train_data.csv"
DEFAULT_CHUNKS_PATH = "data/knowledge/train_chunks.csv"
DEFAULT_QUESTIONS_PATH = "data/knowledge/questions.csv"


# ------------------------ Вспомогательные утилиты ------------------------ #

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _read_csv_robust(path: str) -> pd.DataFrame:
    """Читает CSV в UTF-8 с поддержкой BOM. Бросает FileNotFoundError, если файла нет."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    # pandas сам распознаёт utf-8/utf-8-sig; явно зададим
    return pd.read_csv(path, encoding="utf-8-sig")


def _normalize_str(x: Optional[str]) -> str:
    if x is None:
        return ""
    # Нормализация пробелов и переводов строк
    s = str(x).replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00A0", " ")  # NBSP -> обычный пробел
    # Убираем лишние пустые строки по краям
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
    # Попробуем эвристику: совпадение по префиксу
    for c in df.columns:
        low = c.lower().strip()
        for cand in candidates:
            if low.startswith(cand.lower().strip()):
                return c
    return None


# ------------------------ Загрузка базы знаний ------------------------ #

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

    # Подбор имён колонок (без жёсткой зависимости от регистра)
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

    # Нормализация строк
    out["annotation"] = out["annotation"].map(_normalize_str)
    out["tags"] = out["tags"].map(_normalize_str)
    out["text"] = out["text"].map(_normalize_str)

    # Убираем пустые тексты
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    return out


# ------------------------ Разбиение на чанки по заголовкам ------------------------ #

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

    # Если заголовков нет — один чанк целиком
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
        # Иногда авторы ставят заголовок, но забывают тело — пропустим пустые
        if body:
            chunks.append((title, body))

    # На случай, если все тела оказались пустыми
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
    # На всякий случай отсеиваем пустые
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

    # Если не требуется пересборка — просто читаем
    return _read_csv_robust(chunks_csv_path)


# ------------------------ Загрузка вопросов ------------------------ #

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


# ------------------------ Локальный запуск (опционально) ------------------------ #

if __name__ == "__main__":
    # Удобный ручной прогон: собрать чанки из train_data.csv и сохранить в train_chunks.csv
    chunks = get_or_build_chunks(
        knowledge_csv_path=DEFAULT_TRAIN_PATH,
        chunks_csv_path=DEFAULT_CHUNKS_PATH,
        force_rebuild=True,
    )
    print(f"Сохранено {len(chunks)} чанков в {DEFAULT_CHUNKS_PATH}")
