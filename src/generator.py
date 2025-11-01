# src/generator.py
# -*- coding: utf-8 -*-
"""
Генерация ответов LLM на основе переданного контекста.

Что делает:
- Инициализирует OpenAI-клиент из .env (base_url, LLM_API_KEY, LLM_MODEL).
- Формирует качественный системный промт для банковского ассистента.
- Собирает сообщения (system + user) с явной разметкой контекста.
- Генерирует n кандидатов ответов (обычно с разными температурамии для разнообразия).
- Возвращает список строк без воды и служебных префиксов.

Интерфейс:
- LLMClient(...).generate_candidates(question, context, n=3, temperatures=(0.2,0.3,0.5))
- build_generator_node(llm_client, ...) — узел для langgraph (опционально)

Зависимости:
- openai==2.6.1  (используем как просили в задании)
- (опционально для пайплайна) langgraph==1.0.1
"""

from __future__ import annotations

import os
import textwrap
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from openai import OpenAI

# Пытаемся подтянуть очистку текста из модуля предобработки (без жёсткой зависимости от пакета)
try:
    from src.text_preprocess import clean_for_embedding, normalize_text
except Exception:  # pragma: no cover
    from text_preprocess import clean_for_embedding, normalize_text


__all__ = [
    "LLMClient",
    "build_generator_node",
]


# ===================== Вспомогательные утилиты ===================== #

def _read_env(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    return val if (val is not None and str(val).strip() != "") else default


def _clip_chars(s: str, max_chars: Optional[int]) -> str:
    if not s or not max_chars or len(s) <= max_chars:
        return s or ""
    cut = s[:max_chars]
    # аккуратно обрежем по границе слова/абзаца
    last = max(cut.rfind("\n"), cut.rfind(" "))
    return cut[: last if last > 0 else len(cut)]


def _maybe_join_context(
    context: Union[str, Sequence[str], Sequence[Dict]],
    max_chars: Optional[int] = None,
) -> str:
    """
    Принимает контекст:
      - готовая строка
      - список строк
      - список чанков-словарей (поддержка retriever.py)
    Возвращает единую строку с нумерацией фрагментов.
    """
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
    """
    Чистим частые шаблоны, которые не нужны в финальном ответе.
    """
    s = answer.strip()
    # уберём возможные префиксы, если модель их добавит
    for pref in ("Ответ:", "Решение:", "Итог:", "Вывод:"):
        if s.lower().startswith(pref.lower()):
            s = s[len(pref):].strip()
    # схлопнём лишние пустые строки
    s = "\n".join([line.rstrip() for line in s.splitlines()]).strip()
    return s


# ===================== Класс клиента LLM ===================== #

class LLMClient:
    """
    Простая обёртка над OpenAI Chat Completions API.
    """

    DEFAULT_SYSTEM_PROMPT = textwrap.dedent(
        """
        Ты — AI‑ассистент банка. Отвечай строго на основе переданного контекста из базы знаний.
        Если информации недостаточно для точного ответа, напиши: «Недостаточно данных в базе знаний для точного ответа.»
        Правила:
        1) Не придумывай фактов и не ссылайся на внешние источники.
        2) Пиши по‑русски, кратко и ясно (3–6 предложений), без «воды» и без служебных оговорок вроде «согласно контексту».
        3) Если контекст содержит конкретные условия/сроки/формулы — укажи их.
        4) Не цитируй заголовки с «##» и не перечисляй фрагменты контекста — выдай единый связный ответ.
        """
    ).strip()

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_context_chars: int = 8000,
    ) -> None:
        """
        Если параметры не переданы — читаем из окружения:
          BASE_URL, LLM_API_KEY, LLM_MODEL
        """
        self.base_url = base_url or _read_env("BASE_URL")
        self.api_key = api_key or _read_env("LLM_API_KEY")
        self.model = model or _read_env("LLM_MODEL")

        if not self.api_key or not self.model:
            raise RuntimeError("Не заданы LLM_API_KEY / LLM_MODEL в окружении (.env).")

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)
        self.max_context_chars = max_context_chars

    # --------- Сборка сообщений --------- #

    def _build_messages(
        self,
        question: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
        system_prompt: Optional[str] = None,
        extra_instructions: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Формирует список сообщений для chat.completions.create.
        """
        sys = (system_prompt or self.DEFAULT_SYSTEM_PROMPT).strip()

        ctx = _maybe_join_context(context, max_chars=self.max_context_chars)
        q = clean_for_embedding(question)
        # Лёгкая страховка: если контекст пуст — модель должна честно признать недостаточность данных
        user = textwrap.dedent(
            f"""
            Вопрос:
            {q}

            Контекст из базы знаний (используй только эти факты):
            <context>
            {ctx}
            </context>

            Инструкция по формату:
            • Дай один законченный ответ для клиента банка, 3–6 предложений.
            • Если контекст не содержит достаточной информации — напиши фразу про недостаточность данных и коротко уточни, какие сведения нужны.
            """
        ).strip()

        if extra_instructions:
            user += "\n\nДополнительные указания:\n" + extra_instructions.strip()

        return [
            {"role": "system", "content": sys},
            {"role": "user", "content": user},
        ]

    # --------- Вызов модели --------- #

    def _call_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 350,
        n: int = 1,
    ) -> List[str]:
        """
        Один вызов Chat Completions. Возвращает список текстов (n штук).
        """
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            n=int(n),
        )
        answers: List[str] = []
        for ch in resp.choices:
            txt = (ch.message.content or "").strip()
            if txt:
                answers.append(_strip_boilerplate(txt))
        return answers

    # --------- Публичный метод генерации кандидатов --------- #

    def generate_candidates(
        self,
        question: str,
        context: Union[str, Sequence[str], Sequence[Dict]],
        n: int = 3,
        temperatures: Sequence[float] = (0.2, 0.3, 0.5),
        max_tokens: int = 350,
        system_prompt: Optional[str] = None,
        extra_instructions: Optional[str] = None,
    ) -> List[str]:
        """
        Генерирует n кандидатов ответа. Для разнообразия используем разные температуры.
        Если длина temperatures меньше n — последнюю температуру повторяем.
        """
        if n <= 0:
            return []

        temps: List[float] = list(temperatures) if temperatures else [0.2]
        while len(temps) < n:
            temps.append(temps[-1])

        messages = self._build_messages(
            question=question,
            context=context,
            system_prompt=system_prompt,
            extra_instructions=extra_instructions,
        )

        # Вариант 1: можно было бы вызвать n за один раз (n=n),
        # но для управляемого разнообразия делаем последовательные вызовы с разными температурами.
        results: List[str] = []
        for i in range(n):
            t = float(temps[i])
            answers = self._call_chat(messages, temperature=t, max_tokens=max_tokens, n=1)
            if not answers:
                continue
            results.append(answers[0])

        # На случай, если API вернул пусто — дадим безопасный ответ
        if not results:
            results = ["Недостаточно данных в базе знаний для точного ответа."]
        return results


# ===================== Узел для LangGraph (опционально) ===================== #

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
    Узел для включения в граф пайплайна (langgraph):
    Ожидает в состоянии:
      - state[question_key]: str
      - state[context_key]: str | list[str] | list[dict]
    Возвращает:
      - state[out_key]: list[str] — кандидаты ответов
    """
    def node(state: Dict) -> Dict:
        question = state.get(question_key, "")
        context = state.get(context_key, "")
        candidates = llm_client.generate_candidates(
            question=question,
            context=context,
            n=n,
            temperatures=temperatures,
            max_tokens=max_tokens,
        )
        out = dict(state)
        out[out_key] = candidates
        return out

    return node


# ===================== Локальный тест ===================== #

if __name__ == "__main__":
    # Пример локального прогона. Ожидается, что .env уже экспортирован в окружение:
    # BASE_URL, LLM_API_KEY, LLM_MODEL
    client = LLMClient()
    demo_ctx = [
        {
            "chunk_title": "Купон по облигации — периодичность",
            "text": "Купон — процентные выплаты держателю облигации. Может выплачиваться 1 или несколько раз в год. "
                    "День выплаты и периодичность определяются условиями эмиссии; деньги поступают на брокерский счёт.",
        }
    ]
    question = "Как часто выплачивается купон по облигации?"
    cands = client.generate_candidates(question, demo_ctx, n=3)
    print("\n".join(f"[{i+1}] {c}" for i, c in enumerate(cands)))
