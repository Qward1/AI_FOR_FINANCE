# main.py
# -*- coding: utf-8 -*-
"""
Главный исполняемый файл проекта AI FOR FINANCE.

Запуск:
    python main.py

Назначение:
- Загрузить переменные окружения (.env)
- Запустить пайплайн RAG (из src/pipeline.py)
- Считать статьи и вопросы, выполнить обработку и сохранить CSV с ответами.

Результат:
  Файл data/knowledge/answers.csv
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd

from src.pipeline import run_pipeline


def main():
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
