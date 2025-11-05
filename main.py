# main.py
# -*- coding: utf-8 -*-
"""
AI FOR FINANCE — быстрый конвейер без потери качества.
Единый пайплайн для КАЖДОГО вопроса: MQE+HyDE -> MMR/RRF -> Qwen3-Reranker -> мульти-LLM (Mistral+Llama) -> покрытие терминов.
Ускорение за счёт:
  • асинхронной обработки вопросов пачками (ограниченная конкуррентность),
  • общих семафоров для LLM и реранкера, чтобы не упираться в лимиты,
  • асинхронного реранкера (httpx),
  • раннего возврата: если Mistral покрывает термины и длину — Llama не запускаем.

ENV: LLM_API_KEY, EMBEDDER_API_KEY
Вход (рядом со скриптом): train_data.csv, questions.csv
Выход: submission.csv (+ дубликат data/knowledge/answers.csv)
Индекс: ./faiss_index
"""

from __future__ import annotations

import os
import re
import json
import time
import math
import textwrap
import unicodedata
import asyncio
from typing import Dict, List, Optional, Tuple, Sequence

import httpx
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from openai import OpenAI, AsyncOpenAI

# ============================== КОНФИГ ==============================

BASE_URL = "https://ai-for-finance-hack.up.railway.app/"

# Файлы (рядом со скриптом)
TRAIN_PATH = "train_data.csv"
QUESTIONS_PATH = "questions.csv"
SUBMISSION_PATH = "submission.csv"
LEGACY_PATH = "data/knowledge/answers.csv"

# Индекс
INDEX_DIR = "faiss_index"
INDEX_NAME = "knowledge"
MAX_CHUNK_CHARS = 1600
EMB_BATCH = 24
EMBEDDING_MODEL = "text-embedding-3-small"

# Реранкер Qwen3 (async httpx)
RERANK_URL = f"{BASE_URL}rerank"
RERANK_MODEL = "deepinfra/Qwen/Qwen3-Reranker-4B"

# Генераторы
GEN_MODELS = [
    "openrouter/mistralai/mistral-small-3.2-24b-instruct",   # часто лучший у тебя
    "openrouter/meta-llama/llama-3-70b-instruct",
]
TEMPS_MISTRAL = (0.2, 0.35)  # сначала пробуем их; если «полное покрытие» — ранний возврат
TEMPS_LLAMA = (0.2, )        # догораем только при нехватке покрытия

# Ретрив (всегда полный режим)
TOPK_SEARCH = 28
TOPK_FINAL = 10
CONTEXT_MAX_CHARS = 4800
RRF_K = 60
N_PARAPHRASES = 2
USE_HYDE = True

# Ответ: емко, но без воды
MIN_SENTENCES = 2
MAX_SENTENCES = 4

# «Экспертность» — влияет только на стиль
EXPERT_TRIGGERS = ["ПСК", "LTV", "DTI", "эскроу", "аннуитет", "овердрафт", "эффективная", "оферта", "дериватив"]

# Параллелизм
MAX_QUEST_CONCURRENCY = 10   # одновременно обрабатываем вопросов
MAX_LLM_CONCURRENCY = 10     # одновременно запросов к LLM (всех вместе)
MAX_RERANK_CONCURRENCY = 16  # одновременно запросов к реранкеру
CHECKPOINT_EVERY = 50
SPEED_WINDOW = 50

# ============================== УТИЛИТЫ ==============================

def ensure_dir(path_or_file: str) -> None:
    d = path_or_file if os.path.isdir(path_or_file) else os.path.dirname(path_or_file)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def read_csv_robust(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")

def normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    s = str(text)
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\u00A0", " ").replace("\t", " ")
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-zА-Яа-яЁё0-9%]+", text.lower())

def clip_chars(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last = max(cut.rfind("\n"), cut.rfind(" "))
    return cut[: last if last > 0 else len(cut)]

def fmt_eta(seconds: float) -> str:
    seconds = max(0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---- СОРТИРОВКА ОТВЕТОВ ПО ID (добавлено) ----
def _sort_answers_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Стабильная сортировка по 'ID вопроса':
    - числовые ID идут по возрастанию;
    - прочие — лексикографически (без учёта регистра);
    - сортировка stable, индексы сбрасываются.
    """
    def key_fn(val):
        s = str(val).strip()
        if s.isdigit():
            try:
                return (0, int(s))
            except Exception:
                return (0, s)
        m = re.search(r"(\D*)(\d+)(.*)", s)
        if m:
            prefix = m.group(1).lower()
            number = int(m.group(2))
            suffix = m.group(3).lower()
            return (1, prefix, number, suffix)
        return (2, s.lower())

    return df.sort_values(
        by="ID вопроса",
        key=lambda col: col.map(key_fn),
        kind="stable"
    ).reset_index(drop=True)

# ============================== ДАННЫЕ / ЧАНКИ ==============================

def load_knowledge_csv(path: str = TRAIN_PATH) -> pd.DataFrame:
    df = read_csv_robust(path)
    col_id = next((c for c in df.columns if c.strip().lower() == "id"), None)
    col_txt = next((c for c in df.columns if c.strip().lower() == "text"), None)
    if not col_id or not col_txt:
        raise ValueError("Ожидались колонки 'id' и 'text' в train_data.csv")
    def pick(name: str) -> str:
        for c in df.columns:
            if c.strip().lower() == name:
                return c
        return ""
    out = pd.DataFrame({
        "doc_id": df[col_id].astype(str),
        "text": df[col_txt].map(normalize_text),
        "annotation": df[pick("annotation")] if pick("annotation") else "",
        "tags": df[pick("tags")] if pick("tags") else "",
    })
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    return out

def split_by_headings(text: str) -> List[Tuple[str, str]]:
    text = normalize_text(text)
    matches = list(re.finditer(r"(?m)^##\s*(.+?)\s*$", text))
    res: List[Tuple[str, str]] = []
    if not matches:
        if text.strip():
            res.append(("Без заголовка", text.strip()))
        return res
    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            res.append((title, body))
    if not res:
        res.append(("Без заголовка", text.strip()))
    return res

def build_chunks(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        doc_id = str(r["doc_id"])
        text = normalize_text(r["text"])
        ann = normalize_text(r.get("annotation", ""))
        tags = normalize_text(r.get("tags", ""))
        pieces = split_by_headings(text)
        for idx, (title, body) in enumerate(pieces):
            body = normalize_text(body)
            for start in range(0, len(body), MAX_CHUNK_CHARS):
                sub = body[start:start+MAX_CHUNK_CHARS].strip()
                if sub:
                    rows.append({
                        "doc_id": doc_id,
                        "chunk_index": idx,
                        "chunk_title": title,
                        "text": sub,
                        "annotation": ann,
                        "tags": tags,
                    })
    return pd.DataFrame(rows)

# ============================== ЭМБЕДДИНГ / FAISS ==============================

def create_embedder() -> OpenAIEmbeddings:
    load_dotenv()
    EMBEDDER_API_KEY = os.getenv("EMBEDDER_API_KEY")
    if not EMBEDDER_API_KEY:
        raise RuntimeError("EMBEDDER_API_KEY не задан")
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=EMBEDDER_API_KEY, base_url=BASE_URL)

def docs_from_chunks(chunks_df: pd.DataFrame) -> List[Document]:
    docs = []
    for _, r in chunks_df.iterrows():
        content = normalize_text(r["text"])
        if not content:
            continue
        meta = {
            "doc_id": r.get("doc_id"),
            "chunk_index": int(r.get("chunk_index", 0)),
            "chunk_title": r.get("chunk_title") or "",
            "tags": r.get("tags") or "",
            "annotation": r.get("annotation") or "",
        }
        docs.append(Document(page_content=content, metadata=meta))
    return docs

def build_or_load_faiss(chunks_df: pd.DataFrame) -> FAISS:
    embedder = create_embedder()
    if os.path.exists(INDEX_DIR) and any(fn.startswith(INDEX_NAME) for fn in os.listdir(INDEX_DIR)):
        return FAISS.load_local(INDEX_DIR, embeddings=embedder, index_name=INDEX_NAME, allow_dangerous_deserialization=True)
    print("[INFO] Строим FAISS (батч-эмбеддинг)…")
    docs = docs_from_chunks(chunks_df)
    texts = [d.page_content for d in docs]
    metas = [d.metadata for d in docs]
    embs: List[List[float]] = []
    for i in tqdm(range(0, len(texts), EMB_BATCH), desc="Embedding chunks", leave=False):
        batch = texts[i:i+EMB_BATCH]
        embs.extend(embedder.embed_documents(batch))
        time.sleep(0.03)
    db = FAISS.from_embeddings(zip(texts, embs), embedder, metadatas=metas)
    os.makedirs(INDEX_DIR, exist_ok=True)
    db.save_local(INDEX_DIR, index_name=INDEX_NAME)
    return db

# ============================== ГЛОБАЛЬНЫЕ СЕМАФОРЫ ==============================

_llm_sema: asyncio.Semaphore
_rerank_sema: asyncio.Semaphore

# ============================== РЕРАНКЕР (ASYNC) ==============================

class AsyncReranker:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def rerank(self, query: str, items: List[Dict]) -> List[Dict]:
        if not items:
            return items
        load_dotenv()
        EMBEDDER_API_KEY = os.getenv("EMBEDDER_API_KEY")
        if not EMBEDDER_API_KEY:
            return items
        payload = {"model": RERANK_MODEL, "query": query, "documents": [x["text"] for x in items]}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {EMBEDDER_API_KEY}"}
        async with _rerank_sema:
            try:
                r = await self.client.post(RERANK_URL, headers=headers, json=payload, timeout=120)
                r.raise_for_status()
                data = r.json()
                scores = [d.get("relevance_score", 0.0) for d in data.get("results", [])]
                out = []
                for it, sc in zip(items, scores):
                    t = dict(it)
                    t["rerank_score"] = float(sc)
                    out.append(t)
                out.sort(key=lambda z: z.get("rerank_score", 0.0), reverse=True)
                return out
            except Exception:
                return items

# ============================== РЕТРИВЕР ==============================

class Retriever:
    def __init__(self, db: FAISS, reranker: AsyncReranker):
        self.db = db
        self.reranker = reranker

    def _faiss_mmr(self, text: str, k: int, fetch_k: int) -> List[Document]:
        return self.db.max_marginal_relevance_search(text, k=k, fetch_k=fetch_k, lambda_mult=0.5)

    @staticmethod
    def rrf_fuse(lists: List[List[Document]], k: int) -> List[Document]:
        scores: Dict[str, float] = {}
        uniq: Dict[str, Document] = {}
        for L in lists:
            for rank, d in enumerate(L, start=1):
                key = d.page_content + "||" + str(d.metadata)
                uniq[key] = d
                scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        ranked = sorted(uniq.keys(), key=lambda kk: scores[kk], reverse=True)
        return [uniq[kk] for kk in ranked[:k]]

    @staticmethod
    def compress(chunks: List[Dict], max_chars: int = CONTEXT_MAX_CHARS) -> str:
        sents: List[Tuple[float, str]] = []
        for i, ch in enumerate(chunks, 1):
            title = (ch["meta"].get("chunk_title") or "").strip()
            body = ch["text"].strip()
            if title:
                sents.append((1.4, f"{title}."))
            for sent in re.split(r"(?<=[.!?])\s+", body):
                sent = sent.strip()
                if not sent:
                    continue
                sc = 1.0 + (0.4 if re.search(r"\d", sent) else 0.0)
                sents.append((sc, sent))
        sents.sort(key=lambda x: x[0], reverse=True)
        buf, total = [], 0
        for _, st in sents:
            if total + len(st) + 1 > max_chars:
                break
            buf.append(st)
            total += len(st) + 1
        ctx = "\n".join(buf).strip()
        if not ctx:
            parts = []
            for i, ch in enumerate(chunks, 1):
                title = (ch["meta"].get("chunk_title") or "").strip()
                head = f"{i}) {title}\n" if title else f"{i}) "
                body = (ch["text"] or "").strip()
                if body:
                    parts.append(head + body)
            ctx = clip_chars("\n\n".join(parts).strip(), max_chars)
        return ctx

    async def mqe_hyde_async(self, mistral_client: AsyncOpenAI, question: str) -> Dict:
        prompt = textwrap.dedent(f"""
        Сгенерируй {N_PARAPHRASES} коротких перефразов вопроса (<= 20 слов каждый) и 1 нейтральный HyDE-абзац.
        Верни JSON: {{"paraphrases":["...","..."], "hyde":"..."}}
        Вопрос: {question}
        """).strip()
        async with _llm_sema:
            try:
                resp = await mistral_client.chat(completions={"model": GEN_MODELS[0]})  # placeholder to satisfy type, replaced below
            except Exception:
                pass
        # нормальный вызов:
        async with _llm_sema:
            try:
                resp = await mistral_client.chat.completions.create(
                    model=GEN_MODELS[0],
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=320,
                )
                txt = (resp.choices[0].message.content or "").strip()
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I|re.M)
                data = json.loads(txt)
                ph = [normalize_text(x) for x in data.get("paraphrases", [])][:N_PARAPHRASES]
                hy = normalize_text(data.get("hyde", ""))
                return {"paraphrases": ph, "hyde": hy}
            except Exception:
                return {"paraphrases": [], "hyde": ""}

    async def retrieve_full(self, mistral_client: AsyncOpenAI, q: str) -> List[Dict]:
        mqe = await self.mqe_hyde_async(mistral_client, q)
        batches: List[List[Document]] = []
        batches.append(self._faiss_mmr(q, k=TOPK_FINAL, fetch_k=TOPK_SEARCH))
        for ph in mqe.get("paraphrases", []):
            if ph:
                batches.append(self._faiss_mmr(ph, k=TOPK_FINAL, fetch_k=TOPK_SEARCH))
        hy = mqe.get("hyde", "")
        if USE_HYDE and hy:
            batches.append(self._faiss_mmr(hy, k=TOPK_FINAL, fetch_k=TOPK_SEARCH))
        fused = self.rrf_fuse(batches, k=max(TOPK_SEARCH, TOPK_FINAL))
        cand = [{"text": d.page_content, "meta": d.metadata} for d in fused]
        cand = await self.reranker.rerank(q, cand)
        return cand[:TOPK_FINAL]

# ============================== ГЕНЕРАЦИЯ ==============================

class Generator:
    SYS = textwrap.dedent(f"""
    Ты — банковский ассистент. Отвечай строго по данному контексту.
    Требования:
    • {MIN_SENTENCES}–{MAX_SENTENCES} предложения, без воды.
    • Упомяни все структуры/термины из вопроса, если они подтверждаются контекстом (напр.: займ, переплата, ПСК).
    • Приводи только релевантные числа/лимиты/сроки. Без ссылок и внешних источников.
    • Если данных не хватает — напиши: «Недостаточно данных в базе знаний для точного ответа.»
    """).strip()

    def __init__(self, sync_client: OpenAI, async_client: AsyncOpenAI):
        self.cl = sync_client
        self.al = async_client

    def _audience_hint(self, question: str) -> str:
        is_expert = any(t.lower() in question.lower() for t in EXPERT_TRIGGERS) or len(re.findall(r"[A-ZА-Я]{2,}", question)) >= 2
        return "Отвечай профессионально, допускается терминология." if is_expert else "Отвечай простыми словами; аббревиатуры расшифровывай один раз."

    def _messages(self, question: str, context: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.SYS},
            {"role": "user", "content": f"Вопрос:\n{normalize_text(question)}\n\n<context>\n{normalize_text(context)}\n</context>\n\n{self._audience_hint(question)}"},
        ]

    def _coverage(self, question: str, answer: str) -> float:
        q_terms = {t for t in tokenize_words(question) if len(t) >= 3}
        a_terms = set(tokenize_words(answer))
        cover = len(q_terms & a_terms) / max(1, len(q_terms))
        need_nums = bool(re.search(r"\d", question))
        has_nums = bool(re.search(r"\d", answer))
        num_bonus = 1.0 if (not need_nums or has_nums) else 0.0
        n_sent = max(1, len([s for s in re.split(r"[.!?]+", answer) if s.strip()]))
        length_ok = 1.0 if MIN_SENTENCES <= n_sent <= MAX_SENTENCES else 0.7
        return 0.65*cover + 0.2*num_bonus + 0.15*length_ok

    async def _gen_async(self, model: str, messages: List[Dict], temp: float) -> str:
        async with _llm_sema:
            try:
                r = await self.al.chat.completions.create(model=model, messages=messages, temperature=float(temp), max_tokens=380)
                return (r.choices[0].message.content or "").strip()
            except Exception:
                return ""

    async def generate_best_fast(self, question: str, context: str) -> str:
        """
        Сначала Mistral (2 температуры, параллельно). Если покрытие >= 0.9 — ранний возврат (ускорение без потери качества).
        Иначе — догораем Llama (1 прогон) и выбираем по эвристике покрытия.
        """
        msgs = self._messages(question, context)
        # Mistral параллельно
        mistral_tasks = [self._gen_async(GEN_MODELS[0], msgs, t) for t in TEMPS_MISTRAL]
        mistral_outs = await asyncio.gather(*mistral_tasks)
        mistral_outs = [o for o in mistral_outs if o]

        if mistral_outs:
            mistral_outs.sort(key=lambda a: self._coverage(question, a), reverse=True)
            best_m = mistral_outs[0]
            if self._coverage(question, best_m) >= 0.90:
                return best_m  # качественно «полный» → без Llama

        # добавляем Llama
        llama_tasks = [self._gen_async(GEN_MODELS[1], msgs, t) for t in TEMPS_LLAMA]
        llama_outs = await asyncio.gather(*llama_tasks)
        outs = mistral_outs + [o for o in llama_outs if o]
        if not outs:
            return "Недостаточно данных в базе знаний для точного ответа."
        outs.sort(key=lambda a: self._coverage(question, a), reverse=True)
        return outs[0]

    async def refine_to_cover(self, question: str, context: str, answer: str) -> str:
        q_terms = [t for t in tokenize_words(question) if len(t) >= 3]
        missing = [t for t in q_terms if t not in tokenize_words(answer)]
        must_explicit = []
        for kw in ["пск", "переплат", "займ", "займа", "займу", "займом"]:
            if kw in question.lower() and kw not in answer.lower():
                must_explicit.append(kw)
        if not missing and not must_explicit:
            return answer

        instr = (
            "Дополни ответ так, чтобы явно охватить термины из вопроса "
            "(включая ПСК/переплату/займ, если они есть в контексте). "
            f"Сохрани объём {MIN_SENTENCES}–{MAX_SENTENCES} предложений. "
            "Не добавляй фактов вне <context>. Верни цельный ответ."
        )
        messages = [
            {"role": "system", "content": self.SYS},
            {"role": "user",
             "content": f"Вопрос:\n{normalize_text(question)}\n\n<context>\n{normalize_text(context)}\n</context>\n\nЧерновик ответа:\n{answer}\n\n{instr}"},
        ]
        async with _llm_sema:
            try:
                r = await self.al.chat.completions.create(
                    model=GEN_MODELS[0],
                    messages=messages,
                    temperature=0.2,
                    max_tokens=420,
                )
                out = (r.choices[0].message.content or "").strip()
                return out if out else answer
            except Exception:
                return answer

# ============================== ПАЙПЛАЙН ОДНОГО ВОПРОСА ==============================

async def process_one(qid: str, qtext: str, retr: Retriever, mistral_client: AsyncOpenAI, gen: Generator) -> Tuple[str, str]:
    items = await retr.retrieve_full(mistral_client, qtext)
    ctx = Retriever.compress(items, max_chars=CONTEXT_MAX_CHARS)
    ans = await gen.generate_best_fast(qtext, ctx)
    ans = await gen.refine_to_cover(qtext, ctx, ans)
    return qid, ans

# ============================== ЗАПУСК ПАРАЛЛЕЛЬНО ВСЕХ ВОПРОСОВ ==============================

async def run_pipeline_async() -> pd.DataFrame:
    # ENV: строго две переменные
    load_dotenv()
    if not os.getenv("LLM_API_KEY"):       raise RuntimeError("LLM_API_KEY отсутствует")
    if not os.getenv("EMBEDDER_API_KEY"):  raise RuntimeError("EMBEDDER_API_KEY отсутствует")

    # ДАННЫЕ
    knowledge = load_knowledge_csv(TRAIN_PATH)
    chunks = build_chunks(knowledge)

    # ИНДЕКС
    _ = create_embedder()  # проверка ключа
    db = build_or_load_faiss(chunks)

    # КЛИЕНТЫ
    LLM_API_KEY = os.getenv("LLM_API_KEY")
    llm_sync = OpenAI(api_key=LLM_API_KEY, base_url=BASE_URL)
    llm_async = AsyncOpenAI(api_key=LLM_API_KEY, base_url=BASE_URL)
    gen = Generator(sync_client=llm_sync, async_client=llm_async)

    # HTTPX клиент для реранкера
    async with httpx.AsyncClient(timeout=120) as http_client:
        reranker = AsyncReranker(http_client)
        retr = Retriever(db=db, reranker=reranker)

        # ВОПРОСЫ
        qdf_raw = read_csv_robust(QUESTIONS_PATH)
        col_id = next((c for c in qdf_raw.columns if c.strip().lower() in ("id вопроса", "id", "question_id")), None)
        col_q  = next((c for c in qdf_raw.columns if c.strip().lower() in ("вопрос", "question", "текст вопроса")), None)
        if not col_id or not col_q:
            raise ValueError("Ожидались 'ID вопроса' и 'Вопрос' в questions.csv")
        qdf = pd.DataFrame({"question_id": qdf_raw[col_id].astype(str),
                            "question": qdf_raw[col_q].map(normalize_text)})

        total = len(qdf)
        print(f"[START] Быстрый конвейер. Модели: {', '.join(GEN_MODELS)} | эмбеддер: {EMBEDDING_MODEL} | реранкер: {RERANK_MODEL}")
        pbar = tqdm(total=total, desc="Answering", ncols=100)
        t0_all = time.time()
        times: List[float] = []
        rows: List[Dict[str, str]] = []

        # Семфор на вопросы
        quest_sema = asyncio.Semaphore(MAX_QUEST_CONCURRENCY)

        async def one_job(qid: str, qtext: str):
            async with quest_sema:
                t0 = time.time()
                try:
                    ans_qid, ans = await process_one(qid, qtext, retr, llm_async, gen)
                except Exception:
                    ans_qid, ans = qid, "Недостаточно данных в базе знаний для точного ответа."
                dur = time.time() - t0
                return ans_qid, ans, dur

        # Планируем все задачи и обрабатываем по мере готовности (as_completed)
        tasks = [asyncio.create_task(one_job(r.question_id, r.question)) for r in qdf.itertuples(index=False)]
        done_count = 0
        for coro in asyncio.as_completed(tasks):
            qid, ans, dur = await coro
            rows.append({"ID вопроса": qid, "Ответ": ans})
            times.append(dur)
            done_count += 1
            pbar.update(1)

            # Каждые 50 — ETA + чекпоинт (СОРТИРОВАННЫЙ partial)
            if (done_count % CHECKPOINT_EVERY == 0) or (done_count == total):
                avg = sum(times[-SPEED_WINDOW:]) / max(1, min(SPEED_WINDOW, len(times)))
                rem = total - done_count
                eta = avg * rem
                elapsed = time.time() - t0_all
                tqdm.write(f"[PROGRESS] {done_count}/{total} | avg(last {min(len(times), SPEED_WINDOW)}): {avg:.2f}s | elapsed {fmt_eta(elapsed)} | ETA {fmt_eta(eta)}")
                ensure_dir(SUBMISSION_PATH)
                partial_df = pd.DataFrame(rows)
                partial_df = _sort_answers_df(partial_df)  # <-- добавлено
                partial_df.to_csv(SUBMISSION_PATH.replace(".csv", ".partial.csv"), index=False, encoding="utf-8-sig")

        pbar.close()
        out = pd.DataFrame(rows)
        # ---- финальный сейв (строгий формат колонок + сортировка + имя файла)
        ensure_dir(LEGACY_PATH)
        out = _sort_answers_df(out)  # <-- добавлено
        out.to_csv(SUBMISSION_PATH, index=False, encoding="utf-8-sig")
        out.to_csv(LEGACY_PATH, index=False, encoding="utf-8-sig")

        elapsed = time.time() - t0_all
        print(f"\n✅ Готово: {SUBMISSION_PATH} ({len(out)} строк). Время: {fmt_eta(elapsed)}")
        return out

def run_pipeline() -> pd.DataFrame:
    return asyncio.run(run_pipeline_async())

# ============================== MAIN ==============================

def main():
    load_dotenv()
    # строго две переменные
    if not os.getenv("LLM_API_KEY") or not os.getenv("EMBEDDER_API_KEY"):
        raise RuntimeError("Нужны LLM_API_KEY и EMBEDDER_API_KEY в окружении")
    # глобальные семафоры
    global _llm_sema, _rerank_sema
    _llm_sema = asyncio.Semaphore(MAX_LLM_CONCURRENCY)
    _rerank_sema = asyncio.Semaphore(MAX_RERANK_CONCURRENCY)
    _ = run_pipeline()

if __name__ == "__main__":
    main()
