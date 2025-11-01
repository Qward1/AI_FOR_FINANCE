# src/text_preprocess.py
# -*- coding: utf-8 -*-
"""
Очистка и предобработка текста для качественного построения эмбеддингов.

Функции:
- normalize_text: базовая нормализация (юникод, пробелы, переносы строк, HTML/markdown)
- clean_for_embedding: доменно-ориентированная нормализация (валюты, проценты, дефисы и т.п.)
- compose_chunk_text: сборка текста чанка из заголовка/аннотации/тела
- preprocess_chunks_df: подготовка DataFrame чанков -> добавляет text_clean/text_for_embedding
- preprocess_questions_df: подготовка вопросов -> добавляет question_clean/question_for_embedding

Замечания:
- Мы НЕ удаляем пунктуацию и регистр агрессивно, чтобы не потерять смысл.
- Убираем мусор и приводим к стабильному виду, что повышает устойчивость эмбеддингов.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional

import pandas as pd


__all__ = [
    "normalize_text",
    "clean_for_embedding",
    "compose_chunk_text",
    "preprocess_chunks_df",
    "preprocess_questions_df",
]


# ------------------------ Базовые утилиты ------------------------ #

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")

# Вежливые вступления в вопросах, которые хотим убрать у начала строки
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

    # Unicode: NFC
    s = unicodedata.normalize("NFC", s)

    # HTML/markdown
    s = _HTML_TAG_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)       # оставляем только анкор
    s = _CODE_SPAN_RE.sub(r"\1", s)     # убираем обратные апострофы

    # Техпробелы
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00A0", " ").replace("\t", " ")

    # Удаляем хвостовые пробелы в строках
    s = _TRAILING_SPACE_RE.sub("\n", s)

    # Схлопывание пробелов и переводов
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _MULTI_NL_RE.sub("\n\n", s)

    # Приводим типичные артефакты markdown-заголовков
    # (если вдруг внутри чанка остались)
    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", s)

    return s.strip()


# ------------------------ Доменно-ориентированная нормализация ------------------------ #

def _canonicalize_punctuation(s: str) -> str:
    # Дефисы/тире -> обычный дефис
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    # Кавычки «ёлочки» и типографские -> обычные
    s = s.replace("«", '"').replace("»", '"').replace("“", '"').replace("”", '"').replace("’", "'")
    # Проценты: " %", "% " -> "%"
    s = re.sub(r"\s*%\s*", "%", s)
    # Пробелы вокруг пунктуации
    s = re.sub(r"\s+([,.:;!?])", r"\1", s)   # убрать пробел перед пунктуацией
    s = re.sub(r"([,.:;!?])([^\s])", r"\1 \2", s)  # добавить пробел после пунктуации при его отсутствии
    return s


def _canonicalize_currencies(s: str) -> str:
    # Рубли
    s = re.sub(r"\b(руб(?:\.|лей|ль)?|р\.?|RUB|₽)\b", "рублей", s, flags=re.IGNORECASE)
    # Доллары
    s = re.sub(r"\b(USD|\$|долл?\.?)\b", "долларов", s, flags=re.IGNORECASE)
    # Евро
    s = re.sub(r"\b(EUR|евро)\b", "евро", s, flags=re.IGNORECASE)
    return s


def _canonicalize_numbers(s: str) -> str:
    # Тысячные разделители: "1 000" -> "1000", "1 000" -> "1000"
    s = s.replace("\u202F", " ")  # thin space
    s = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", s)
    # Пробел между числом и символом процента уже убран выше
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
    # Повторно схлопнем возможные двойные пробелы/переводы после замен
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _MULTI_NL_RE.sub("\n\n", s)
    return s.strip()


def _strip_politeness_prefix(q: str) -> str:
    return _POLITE_START_RE.sub("", q).strip(",;: ").strip()


def _trim_chars(s: str, max_chars: Optional[int]) -> str:
    if not max_chars or max_chars <= 0 or len(s) <= max_chars:
        return s
    # Отрезаем аккуратно по границе слова
    cut = s[:max_chars]
    cut = re.sub(r"\s+\S*$", "", cut)
    return cut


# ------------------------ Сборка и предобработка чанков ------------------------ #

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
    # Уберём дубликаты пустых строк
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
    Параметры:
      include_title: включать ли заголовок в эмбеддинг
      include_annotation: включать ли аннотацию статьи
      lowercase: приводить ли к нижнему регистру (обычно False)
      max_chars: обрезка по символам (None — без обрезки)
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

    # На всякий случай фильтруем совсем пустые
    df = df[df["text_for_embedding"].map(bool)].reset_index(drop=True)
    return df


# ------------------------ Предобработка вопросов ------------------------ #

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
        # Слегка подчистим начальные/конечные "мусорные" знаки
        q = q.strip(" -–—·•*;")
        # Гарантируем вопросительный знак, если уже есть "как/что/когда/где/почему/зачем/ли"
        if not re.search(r"[.?!]$", q) and re.search(r"\b(как|что|когда|где|почему|зачем|ли)\b", q, re.IGNORECASE):
            q = q + "?"
        if lowercase:
            q = q.lower()
        return _trim_chars(q, max_chars)

    df["question_clean"] = df["question"].map(_prep_question)
    df["question_for_embedding"] = df["question_clean"]

    # Фильтруем пустые после очистки
    df = df[df["question_for_embedding"].map(bool)].reset_index(drop=True)
    return df


# ------------------------ Локальный тест ------------------------ #

if __name__ == "__main__":
    # Мини-демо без файлового I/O: создадим фейковый DF и посмотрим на результат
    chunks_demo = pd.DataFrame(
        {
            "doc_id": ["1"],
            "chunk_index": [0],
            "chunk_id": ["1#0"],
            "chunk_title": ["## Как часто выплачивается купон?"],
            "text": [
                """
                Купон по облигации выплачивается согласно условиям выпуска.
                • Обычно 1–2 раза в год.
                Подробнее: [ссылка](https://example.com)
                """.strip()
            ],
            "annotation": ["Общие сведения об облигациях"],
            "tags": ["облигации; купон"],
        }
    )

    q_demo = pd.DataFrame({"question_id": ["q1"], "question": ["Подскажите, пожалуйста, как часто выплачивается купон по облигации"]})

    print("=== preprocess_chunks_df ===")
    print(
        preprocess_chunks_df(chunks_demo, include_title=True, include_annotation=True)
        [["chunk_id", "title_clean", "text_clean", "text_for_embedding"]]
    )

    print("\n=== preprocess_questions_df ===")
    print(preprocess_questions_df(q_demo)[["question_id", "question_clean", "question_for_embedding"]])
