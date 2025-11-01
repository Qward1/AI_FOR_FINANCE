# src/generator.py
# -*- coding: utf-8 -*-
"""
Генерация ответов LLM (синхронно и асинхронно) на основе переданного контекста.

Функционал:
- Сбор сообщений system + user с контекстом.
- Поддержка параллельной генерации через asyncio (AsyncOpenAI).
- Разнообразие ответов с разными температурами.
- Автоматическая очистка и обработка текста.
"""

from __future__ import annotations
import os
import textwrap
import asyncio
from typing import Dict, List, Optional, Sequence, Union

from openai import OpenAI, AsyncOpenAI

try:
    from src.text_preprocess import clean_for_embedding, normalize_text
except Exception:
    from text_preprocess import clean_for_embedding, normalize_text


# ===================== Вспомогательные утилиты ===================== #

def _read_env(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    return val if (val is not None and str(val).strip() != "") else default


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


# ===================== Класс клиента LLM ===================== #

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

    # --------- Сборка сообщений --------- #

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

    # --------- Синхронная генерация --------- #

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

    # --------- Асинхронная генерация --------- #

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


# ===================== Асинхронная пакетная генерация ===================== #

async def generate_answers_async_for_questions(
    llm_client: LLMClient,
    questions_contexts: List[tuple[str, str]],
    n: int = 3,
) -> List[List[str]]:
    """
    Принимает список (вопрос, контекст) и возвращает список списков кандидатов.
    Все запросы выполняются параллельно.
    """
    async def one(q, ctx):
        return await llm_client.async_generate_candidates(q, ctx, n=n)
    tasks = [one(q, ctx) for q, ctx in questions_contexts]
    return await asyncio.gather(*tasks)


# ===================== Узел для LangGraph ===================== #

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
    Ожидает в state:
        - state[question_key]: str
        - state[context_key]: str | list[str] | list[dict]
    Возвращает:
        - state[out_key]: list[str] (кандидаты ответов)
    """

    def node(state: Dict) -> Dict:
        question = state.get(question_key, "")
        context = state.get(context_key, "")

        # Можно переключать между sync и async реализацией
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


# ===================== Локальный тест ===================== #

if __name__ == "__main__":
    import asyncio

    client = LLMClient()
    demo_ctx = [{
        "chunk_title": "Купон по облигации — периодичность",
        "text": "Купон — процентные выплаты держателю облигации. "
                "Может выплачиваться 1 или несколько раз в год. "
                "День выплаты и периодичность определяются условиями эмиссии; "
                "деньги поступают на брокерский счёт."
    }]
    question = "Как часто выплачивается купон по облигации?"

    async def demo():
        answers = await client.async_generate_candidates(question, demo_ctx, n=3)
        for i, a in enumerate(answers, 1):
            print(f"[{i}] {a}\n")

    asyncio.run(demo())
