# src/pipeline.py
# -*- coding: utf-8 -*-


"""
Сборный конвейер RAG:
- читает базу знаний и вопросы,
- готовит чанки и их эмбеддинги, строит/грузит FAISS,
- для каждого вопроса извлекает контекст, генерирует n ответов и выбирает лучший,
- сохраняет ответы в CSV.

Зависимости из разрешённого стекa:
- pandas, tqdm
- langchain (FAISS + embeddings уже используются внутри src/embeddings.py)
- langgraph (для оркестровки шагов как графа)

Финальный CSV: data/knowledge/answers.csv  с колонками:
- "ID вопроса"
- "Ответ"
(при желании можно добавить диагностику — см. параметр include_debug)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple


import asyncio
from src.generator import generate_answers_async_for_questions


import pandas as pd
from tqdm import tqdm

# --- Импорты модулей из src (с мягким фолбэком на прямой импорт) --- #
try:
    from src import dataset as ds
    from src import text_preprocess as tp
    from src import embeddings as emb
    from src import retriever as rt
    from src import generator as gn
    from src import selector as sl
except Exception:  # pragma: no cover
    import dataset as ds
    import text_preprocess as tp
    import embeddings as emb
    import retriever as rt
    import generator as gn
    import selector as sl

# LangGraph
from langgraph.graph import StateGraph, END
from src.selector import AnswerSelector

# selector = AnswerSelector(use_llm_judge=False)


# ------------------------------ Пути по умолчанию ------------------------------ #

DEFAULTS = {
    "train_csv": "data/knowledge/train_data.csv",
    "chunks_csv": "data/knowledge/train_chunks.csv",
    "questions_csv": "data/knowledge/questions.csv",
    "answers_csv": "data/knowledge/answers.csv",
    "index_dir": "data/index/faiss",
    "index_name": "knowledge",
}


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


# ------------------------------ Граф пайплайна ------------------------------ #

def _build_graph(
    retriever: rt.Retriever,
    llm: gn.LLMClient,
    selector: sl.AnswerSelector,
    *,
    retrieval_cfg: Dict,
    generation_cfg: Dict,
) -> StateGraph:
    """
    Собираем граф из трёх узлов: retrieve -> generate -> select.
    """
    # Узлы
    n_retrieve = rt.build_retriever_node(
        retriever=retriever,
        top_k=retrieval_cfg.get("top_k", 6),
        mmr=retrieval_cfg.get("mmr", True),
        fetch_k=retrieval_cfg.get("fetch_k", 20),
        lambda_mult=retrieval_cfg.get("lambda_mult", 0.5),
        context_max_chars=retrieval_cfg.get("context_max_chars", 4000),
    )
    n_generate = gn.build_generator_node(
        llm_client=llm,
        n=generation_cfg.get("n", 3),
        temperatures=generation_cfg.get("temperatures", (0.2, 0.3, 0.5)),
        max_tokens=generation_cfg.get("max_tokens", 350),
        context_key="context",
        question_key="question",
        out_key="candidates",
    )
    n_select = sl.build_selector_node(
        selector=selector,
        question_key="question",
        candidates_key="candidates",
        context_key="context",
        out_key="selected",
    )

    # Строим граф
    graph = StateGraph(dict)
    graph.add_node("retrieve", n_retrieve)
    graph.add_node("generate", n_generate)
    graph.add_node("select", n_select)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "select")
    graph.add_edge("select", END)
    return graph.compile()


# ------------------------------ Основной раннер ------------------------------ #

def run_pipeline(
    paths: Optional[Dict] = None,
    params: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Выполняет полный конвейер и возвращает DataFrame с ответами.
    Также сохраняет CSV по пути paths["answers_csv"].

    :param paths: словарь путей (если None — берём DEFAULTS)
    :param params: словарь настроек, поля (все опциональны):
        {
          "force_rebuild_chunks": False,
          "force_rebuild_index": False,
          "preprocess": {
              "include_title": True,
              "include_annotation": False,
              "lowercase": False,
              "max_chars": None,
          },
          "retrieval": {
              "top_k": 6, "mmr": True, "fetch_k": 20, "lambda_mult": 0.5,
              "context_max_chars": 4000, "use_question_embeddings": True,
          },
          "generation": {
              "n": 3, "temperatures": (0.2, 0.3, 0.5), "max_tokens": 350
          },
          "selection": {"use_llm_judge": True},
          "include_debug": False
        }
    """
    paths = {**DEFAULTS, **(paths or {})}
    params = params or {}

    # --- Параметры ---
    preprocess_cfg = {
        "include_title": True,
        "include_annotation": False,
        "lowercase": False,
        # Ограничиваем длину текста для эмбеддинга, чтобы не превышать лимиты OpenAI.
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
    knowledge_df = ds.load_knowledge_csv(paths["train_csv"])
    # Собрать/обновить файл с чанками (на основе ##-заголовков)
    chunks_df = ds.get_or_build_chunks(
        knowledge_csv_path=paths["train_csv"],
        chunks_csv_path=paths["chunks_csv"],
        force_rebuild=force_rebuild_chunks,
    )
    # Очистка для эмбеддингов
    chunks_df = tp.preprocess_chunks_df(
        chunks_df,
        include_title=preprocess_cfg["include_title"],
        include_annotation=preprocess_cfg["include_annotation"],
        lowercase=preprocess_cfg["lowercase"],
        max_chars=preprocess_cfg["max_chars"],
    )

    # --- 2) Построение/загрузка FAISS индекса ---
    embedder = emb.create_embedder_from_env()
    vectordb = emb.build_or_load_faiss(
        chunks_df=chunks_df,
        index_dir=paths["index_dir"],
        index_name=paths["index_name"],
        force_rebuild=force_rebuild_index,
        embedder=embedder,
    )
    retr = rt.Retriever(vectordb=vectordb, embedder=embedder, auto_load=False)

    # --- 3) LLM для генерации и селектор для выбора ---
    llm = gn.LLMClient()  # читает BASE_URL / LLM_API_KEY / LLM_MODEL из окружения
    selector = sl.AnswerSelector(use_llm_judge=selection_cfg["use_llm_judge"])

    # Скомпилируем граф один раз
    app = _build_graph(
        retriever=retr,
        llm=llm,
        selector=selector,
        retrieval_cfg=retrieval_cfg,
        generation_cfg=generation_cfg,
    )

    # --- 4) Вопросы ---
    questions_df = ds.load_questions_csv(paths["questions_csv"])
    questions_df = tp.preprocess_questions_df(questions_df)

    # (опц.) эмбеддинги вопросов
    if retrieval_cfg.get("use_question_embeddings", True):
        questions_df = emb.embed_questions_df(questions_df, embedder=embedder)

    # --- 5) Прогон по всем вопросам ---
    
    print("[INFO] Извлечение контекста для вопросов...")
    questions_contexts = []
    for _, row in tqdm(questions_df.iterrows(), total=len(questions_df), desc="Preparing contexts"):
        qtext = str(row["question"])
        # Получаем релевантные чанки для вопроса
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
        # Просто берём первый ответ (или объединяем все, если хочешь)
        if candidates and isinstance(candidates, list):
            answer_text = candidates[0].strip()
        else:
            answer_text = "Недостаточно данных в базе знаний для точного ответа."

        rows.append({
            "ID вопроса": row["question_id"],
            "Ответ": answer_text,
        })

    answers_df = pd.DataFrame(rows)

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


# ------------------------------ Локальный запуск ------------------------------ #

if __name__ == "__main__":
    df = run_pipeline()
    print(f"Готово. Сохранено {len(df)} ответов в {DEFAULTS['answers_csv']}")
