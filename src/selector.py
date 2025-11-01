# src/selector.py
# -*- coding: utf-8 -*-
"""
Выбор лучшего ответа из кандидатов.

Критерии:
- Покрытие вопроса (relevance вопроса к ответу)
- Опора на контекст (coverage ответа контекстом)
- Длина (целимся в 3–6 предложений)
- Цитаты (если есть в ответе — должны дословно встречаться в контексте)
- Числа (все числовые значения в ответе должны встречаться в контексте)

Смешиваем эвристику (0..1) и LLM-as-a-judge:
final_score = 0.6 * llm_score + 0.4 * heuristic_score
(если судья недоступен — берём только эвристику)

Публичный интерфейс:
- AnswerSelector
  - score(question, answer, context) -> dict
  - pick_best(question, context, candidates) -> dict {answer, index, final_score, diagnostics}
- build_selector_node(...) -> callable (узел для langgraph)

Зависимости:
- openai==2.6.1 (LLM‑судья)
- (опционально) langgraph для удобной интеграции
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple, Union

from openai import OpenAI

# Лёгкие импорты из наших модулей (опциональны — без жёсткой зависимости)
try:
    from src.text_preprocess import normalize_text
except Exception:  # pragma: no cover
    from text_preprocess import normalize_text  # type: ignore


__all__ = [
    "AnswerSelector",
    "build_selector_node",
]


# ------------------------------ Вспомогательные утилиты ------------------------------ #

def _read_env(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    return val if (val is not None and str(val).strip() != "") else default


def _join_context(
    context: Union[str, Sequence[str], Sequence[Dict]],
    max_chars: Optional[int] = 12000,
) -> str:
    """Объединяем контекст (строка | список строк | список чанков) в одну строку."""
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


_PUNCT_RE = re.compile(r"[^\w%.,:;!?№/+-]+", flags=re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_QUOTE_RE = re.compile(r"[«“”\"']")
_NUMBER_RE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?\s*%?)")


_RU_STOPWORDS = {
    # мини‑набор: достаточно для грубой оценки покрытия
    "и", "в", "во", "на", "по", "к", "ко", "от", "до", "при", "с", "со", "за", "для",
    "из", "у", "о", "об", "обо", "это", "как", "что", "кто", "где", "когда", "ли",
    "из-за", "над", "под", "между", "или", "а", "но", "же", "бы", "не", "ни", "то",
    "так", "также", "такой", "таким", "такая", "такие", "данный", "данная", "дано",
    "есть", "будет", "может", "можно", "нужно", "следует",
}


def _tokenize(text: str) -> List[str]:
    """Грубая токенизация: нижний регистр, нормализация ё/е, удаление лишней пунктуации."""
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
    """Возвращает канонические числовые фрагменты (с сохранением процентов)."""
    nums = []
    for m in _NUMBER_RE.finditer(text):
        n = m.group(1).strip()
        n = n.replace(" ", "").replace("\u202f", "")
        # 1,5 -> 1.5
        n = n.replace(",", ".")
        # нормализуем проценты: '5%' -> '5%'
        if n.endswith("%"):
            nums.append(n)
        else:
            nums.append(n)
    return nums


def _quoted_fragments(text: str) -> List[str]:
    """Извлекает фразы в кавычках (рус/англ), ≥ 3 символов."""
    frags: List[str] = []
    # Простая эвристика: разбираем по кавычкам, собираем пары
    s = text
    idxs = [m.start() for m in _QUOTE_RE.finditer(s)]
    if len(idxs) < 2:
        return frags
    # Попарно
    for i in range(0, len(idxs) - 1, 2):
        frag = s[idxs[i] + 1 : idxs[i + 1]].strip()
        if len(frag) >= 3:
            frags.append(frag)
    return frags


def _safe_json_from_text(txt: str) -> Optional[dict]:
    """Робастный парсер JSON из ответа судьи."""
    txt = txt.strip()
    # уберём markdown‑ограждения
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.IGNORECASE | re.MULTILINE)
    # прямая попытка
    try:
        return json.loads(txt)
    except Exception:
        pass
    # по первому/последнему фигурному
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(txt[start : end + 1])
        except Exception:
            return None
    return None


# ------------------------------ Судья LLM ------------------------------ #

class _Judge:
    """
    Узкоспециализированный клиент для оценки ответа (LLM-as-a-judge).
    Использует тот же LLM, что и генерация, если не указан JUDGE_MODEL.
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
          "groundedness": 0..5,             // опора на факты контекста
          "relevance": 0..5,                // релевантность вопросу
          "completeness": 0..5,             // полнота ответа
          "clarity": 0..5,                  // ясность формулировок
          "numeric_consistency": 0..5,      // все числа из ответа встречаются в контексте
          "length_ok": true/false,          // 3–6 предложений
          "final_score": 0..10,             // финальная интегральная оценка
          "justification": "кратко, в 1–2 предложениях, почему такая оценка"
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
            raise RuntimeError("Отсутствуют LLM_API_KEY/LLM_MODEL (или JUDGE_MODEL) в окружении для судьи.")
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


# ------------------------------ Эвристическая оценка ------------------------------ #

def _heuristic_scores(question: str, context: str, answer: str) -> Dict[str, float]:
    """
    Возвращает набор нормированных метрик в [0..1].
    """
    q_toks = _tokenize(question)
    a_toks = _tokenize(answer)
    c_toks = _tokenize(context)

    # Покрытие вопроса: насколько ответ "перекрывает" ключевые термины вопроса
    relevance = _jaccard(q_toks, a_toks)

    # Опора на контекст: доля пересечения лексики ответа с контекстом
    coverage = _jaccard(a_toks, c_toks)

    # Длина: целимся в 3–6 предложений, плавное штрафование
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

    # Числа: все числовые значения ответа должны встречаться в контексте (в канонической форме)
    nums_a = set(_extract_numbers(answer))
    nums_c = set(_extract_numbers(context))
    if not nums_a:
        numeric = 1.0
    else:
        missing = [x for x in nums_a if x not in nums_c]
        numeric = max(0.0, 1.0 - (len(missing) / max(1, len(nums_a))))

    # Цитаты: если ответ содержит кавычные фразы — они должны встречаться в контексте
    quotes = _quoted_fragments(answer)
    if not quotes:
        quotes_score = 1.0  # не цитируем — ок
    else:
        ok = sum(1 for q in quotes if q in context)
        quotes_score = ok / float(len(quotes)) if quotes else 1.0

    # Взвешенная агрегация
    # (веса подобраны консервативно; можно настроить в будущем)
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


# ------------------------------ Основной класс селектора ------------------------------ #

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
                # если судью инициализировать не удалось — тихо отключим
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
        Возвращает словарь с подробными метриками и итоговым final_score (0..1).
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
        Возвращает лучший ответ и диагностику:
        {
          "answer": str,
          "index": int,
          "final_score": float,
          "scores": [ per-candidate dicts ... ],
          "context_excerpt": "...",
        }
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

        # Выбор победителя
        best_idx, best = max(enumerate(scores), key=lambda x: x[1]["final_score"])

        # В случае ничьей — предпочитаем:
        # 1) Лучшую числовую согласованность,
        # 2) Большее покрытие контекста,
        # 3) Меньшую длину (ближе к 3–6 предложений)
        tied = [i for i, s in enumerate(scores) if s["final_score"] == best["final_score"]]
        if len(tied) > 1:
            def tie_key(i: int):
                h = scores[i]["heuristics"]
                # numeric, coverage (как proxy groundedness), длина ближе к 1.0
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


# ------------------------------ Узел для langgraph (опционально) ------------------------------ #

def build_selector_node(
    selector: Optional[AnswerSelector] = None,
    question_key: str = "question",
    candidates_key: str = "candidates",
    context_key: str = "context",
    out_key: str = "selected",
) -> callable:
    """
    Узел для графа:
    вход:  state[question_key], state[candidates_key], state[context_key]
    выход: state[out_key] = {"answer": ..., "index": ..., "final_score": ..., "scores": [...]}
    """
    sel = selector or AnswerSelector(use_llm_judge=True)

    def node(state: Dict) -> Dict:
        question = state.get(question_key, "")
        candidates = state.get(candidates_key, []) or []
        context = state.get(context_key, "")
        result = sel.pick_best(question=question, context=context, candidates=candidates)
        out = dict(state)
        out[out_key] = result
        out["answer"] = result["answer"]  # дублируем для удобства пайплайна
        return out

    return node


# ------------------------------ Локальный тест ------------------------------ #

if __name__ == "__main__":
    question = "Как действовать при оспаривании незаконной продажи долга с учетом установленных сроков ответа на претензии?"
    context = [
        {
            "chunk_title": "По судебному приказу",
            "text": (
                "По судебному приказу Сначала тот, кому задолжали, например банк или управляющая компания вашего дома, обращается в суд. Если требования истца обоснованы, судья вынесет решение в его пользу. Причем на слушание дела вас могут и не пригласить. Обращения по долгам до 500000 рублей суд рассматривает заочно, без вызова сторон. А решение - судебный приказ - присылает должнику по почте заказным письмом. После того как вы получите постановление суда, у вас есть 10 дней, чтобы подать возражение. Если это сделать, то суд назначит слушание. На нем вы сможете попросить об отсрочке или рассрочке. А если вы вообще не признаете задолженность - например, когда мошенники получили заем на ваше имя, будет шанс ее оспорить. Если вы не подадите возражение в течение 10 дней, суд выдаст экземпляр своего решения истцу. И он может обратиться к приставам, чтобы те приступили к взысканию долга."
            ),
        }
    ]
    candidates = [
        "При оспаривании незаконной продажи долга у вас есть 10 дней с момента получения судебного приказа, чтобы подать возражение. В этом случае суд назначит слушание, где вы сможете оспорить задолженность или запросить отсрочку. Если возражение не подано, кредитор может обратиться к приставам для взыскания долга. На каждом этапе, вплоть до продажи имущества, вы можете погасить долг полностью, чтобы сохранить жилье. Для консультации по дальнейшим действиям обратитесь в Банк России через приложение 'ЦБ Онлайн' или по телефону горячей линии.",

        "После получения судебного приказа у вас есть 10 дней, чтобы направить возражение в суд. Если вы не согласны с суммой долга или самим фактом задолженности, обязательно подайте заявление в этот срок — тогда приказ будет отменён, и дело рассмотрят в обычном порядке. Важно помнить, что пока решение не вступило в силу, взыскание не производится. При необходимости вы можете обратиться за разъяснением своих прав и возможных действий в Банк России через приложение «ЦБ Онлайн» или по телефону горячей линии.",

        "Если вы получили судебный приказ о взыскании долга, в течение 10 дней вы вправе подать письменное возражение в суд. После этого приказ утратит силу, и судья назначит заседание, где вы сможете доказать неправомерность требований. Если этого не сделать, приказ вступит в силу, и взыскание перейдёт к судебным приставам. На любом этапе до реализации имущества вы можете погасить долг, чтобы сохранить жильё. Для получения юридической консультации обратитесь в Банк России через приложение «ЦБ Онлайн» или по телефону горячей линии.",
    ]

    selector = AnswerSelector(use_llm_judge=False)  # без LLM для локальной проверки
    result = selector.pick_best(question, context, candidates)
    print("WINNER:", result["index"], "\n", result["answer"])
    print("\nSCORES:")
    for i, s in enumerate(result["scores"]):
        print(i, s)
